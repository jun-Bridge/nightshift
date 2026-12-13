"""Convolution and max pooling plans: lower convolution and max_pool2d_with_indices to GEMM, window and eltwise kernels.

Input, weight and output are contiguous NCHW fp32 (the caller copies non-contiguous tensors first). Only dilation 1.
- Padding: a padded temporary input [N, C, Hp, Wp] is built with fill + copy (0 for conv, -inf for max pool).
- groups = 1, 1x1, stride 1, pad 0: the input [Cin, H·W] is used directly as the GEMM B (row-major).
- groups = 1, otherwise: one copy per tap (ky, kx) builds im2col B [K16, Ho·Wo] (K = Cin·kh·kw, spare rows 0), GEMM.
  The weight [Cout, K] is A as is; if K is not a multiple of 16 it is copied into a zero-filled [Cout, K16].
- depthwise (groups = Cin = Cout, 3x3/5x5/7x7, stride 1/2, is_depthwise): window kernels (kernels/window.py). 3x3 and
  5x5 emulate zero padding in the kernel; 7x7 reads each tap from a padded input. Quantized output (dwq) is 3x3 only.
- Other groups: run the groups = 1 path on each group's channel slice.
- bias is broadcast per output channel (row) and added in the GEMM epilogue or by an eltwise add.
- fp16 variant (half=True): input, weight, bias and output are fp16 (Nchw.es = 2). The GEMM path does the same lowering
  with the fp16 eltwise variants and plan_mm_half; depthwise and max pool use fp16 window kernels
  (window.plan_dw_half, plan_max_half) on a padded even-width input (rows word-aligned).
- clamp(lo, hi) clips the result to [lo, hi] (ReLU/ReLU6 folded in by G). Depthwise does it in the window kernel
  epilogue together with the bias; the rest use an in-place hardtanh after the GEMM.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from . import eltwise as ew
from . import window
from .matmul import Alloc, Mat, Step, plan_mm, plan_mm_half

NEG_INF = ew.f32bits(float("-inf"))


@dataclass(frozen=True)
class Nchw:
    addr: int
    n: int
    c: int
    h: int
    w: int
    es: int = 4               # element bytes (fp32 4, fp16 2)

    @property
    def plane(self) -> int:
        return self.h * self.w * self.es


def _ew(half: bool, name: str, shape: tuple[int, ...], out: ew.Operand, ins: list[ew.Operand],
        consts: tuple[int, ...] = ()) -> list[Step]:
    """One eltwise step (fp32) or the fp16 variant's steps."""
    if half:
        return ew.plan_half(name, shape, out, ins, consts)
    return [(ew.source(name), ew.plan(name, shape, out, ins, consts))]


def out_size(size: int, k: int, stride: int, pad: int, ceil: bool = False) -> int:
    """torch pooling/conv output size (dilation 1). With ceil, round up, but the last window must start inside the
    input or the left padding."""
    if not ceil:
        return (size + 2 * pad - k) // stride + 1
    n = (size + 2 * pad - k + stride - 1) // stride + 1
    return n - 1 if (n - 1) * stride >= size + pad else n


def plan_pad(x: Nchw, pad: int, value: float, alloc: Alloc, extra: tuple[int, int] = (0, 0)
             ) -> tuple[Nchw, list[Step]]:
    """[N, C, H+2p+eh, W+2p+ew] padded with value (extra = (eh, ew) is added at bottom/right only). Returns x as is if
    there is nothing to pad. For fp16 (x.es = 2) the width is rounded up to even (rows word-aligned), and the input is
    also padded when its address is not word-aligned."""
    es = x.es
    if es == 2:
        extra = (extra[0], extra[1] + (x.w + 2 * pad + extra[1]) % 2)
    if pad == 0 and extra == (0, 0) and x.addr % 4 == 0:
        return x, []
    hp, wp = x.h + 2 * pad + extra[0], x.w + 2 * pad + extra[1]
    nc = x.n * x.c
    addr = alloc(max(nc * hp * wp * es, 4), None)
    steps = _ew(es == 2, "fill", (nc, hp, wp), ew.Operand(addr, ew.contiguous_strides((nc, hp, wp), es)), [],
                (ew.f32bits(value),))
    inner = ew.Operand(addr + (pad * wp + pad) * es, (hp * wp * es, wp * es, es))
    steps += _ew(es == 2, "copy", (nc, x.h, x.w), inner, [ew.Operand(x.addr, ew.contiguous_strides((nc, x.h, x.w), es))])
    return Nchw(addr, x.n, x.c, hp, wp, es), steps


def _conv_group1(xp: Nchw, n: int, c0: int, cin: int, weight: int, cout: int, kh: int, kw: int, stride: int,
                 out: int, ho: int, wo: int, bias: Mat | None, alloc: Alloc) -> list[Step]:
    """One groups = 1 conv: sample n, channels c0..c0+cin of padded input xp → contiguous [cout, ho, wo] at out."""
    hw = ho * wo
    es = xp.es
    half = es == 2
    mm = plan_mm_half if half else plan_mm
    x_img = xp.addr + (n * xp.c + c0) * xp.plane
    c_mat = Mat(out, cout, hw, hw * es, es)
    if kh == kw == 1 and stride == 1 and (xp.h, xp.w) == (ho, wo):
        return mm(Mat(weight, cout, cin, cin * es, es), Mat(x_img, cin, hw, hw * es, es), c_mat, alloc, bias)
    k = cin * kh * kw
    k16 = -(-k // 16) * 16
    steps: list[Step] = []
    bcol = alloc(k16 * hw * es, None)
    if k16 > k:
        steps += _ew(half, "fill", (k16 - k, hw), ew.Operand(bcol + k * hw * es, (hw * es, es)), [], (0,))
    for ky in range(kh):
        for kx in range(kw):
            src = ew.Operand(x_img + (ky * xp.w + kx) * es, (xp.plane, stride * xp.w * es, stride * es))
            dst = ew.Operand(bcol + (ky * kw + kx) * hw * es, (kh * kw * hw * es, wo * es, es))
            steps += _ew(half, "copy", (cin, ho, wo), dst, [src])
    a = Mat(weight, cout, k, k * es, es)
    if k16 > k:
        wpad = alloc(cout * k16 * es, None)
        steps += _ew(half, "fill", (cout, k16), ew.Operand(wpad, (k16 * es, es)), [], (0,))
        steps += _ew(half, "copy", (cout, k), ew.Operand(wpad, (k16 * es, es)), [a.operand()])
        a = Mat(wpad, cout, k16, k16 * es, es)
    return steps + mm(a, Mat(bcol, k16, hw, hw * es, es), c_mat, alloc, bias)


NO_CLAMP = (-math.inf, math.inf)


def is_depthwise(cin: int, cout: int, groups: int, kh: int, kw: int, stride: int) -> bool:
    """Is this a depthwise conv handled by the window kernels (otherwise the grouped GEMM path)?"""
    return groups == cin == cout and kh == kw and kh in window.DW_SIZES and stride in window.DW_STRIDES


def fuses_quant(k: int) -> bool:
    """Can the window kernel quantize a depthwise k×k result straight to int8 (dwq, G's fuse_quant)?"""
    return k in window.SIZES


def plan_conv2d(x: Nchw, weight: int, cout: int, kh: int, kw: int, out: int, alloc: Alloc, bias: int = 0,
                stride: int = 1, pad: int = 0, groups: int = 1, clamp: tuple[float, float] = NO_CLAMP,
                quant: tuple[float, int, int, int] | None = None) -> list[Step]:
    """convolution(input, weight[cout, cin/groups, kh, kw], bias[cout] or 0) → contiguous out [N, cout, Ho, Wo],
    clipped to [lo, hi] if clamp is given. quant = (1/s_x, zero point, channel stride, sample stride) (strides in bytes)
    is depthwise only: the result is quantized to int8 and written at
    out + n·sample stride + c·channel stride + y·Wo + x (the input B of a 1x1 int8 conv)."""
    if x.c % groups or cout % groups:
        raise ValueError("channel count is not divisible by groups")
    ho, wo = out_size(x.h, kh, stride, pad), out_size(x.w, kw, stride, pad)
    if ho <= 0 or wo <= 0 or x.n == 0 or cout == 0:
        return []
    ohw = ho * wo
    half = x.es == 2
    if half and quant:
        raise ValueError("fp16 conv does not support quantized output")
    if half and is_depthwise(x.c, cout, groups, kh, kw, stride):
        return _dw_half(x, weight, kh, out, alloc, bias, stride, pad, clamp, ho, wo)
    if is_depthwise(x.c, cout, groups, kh, kw, stride):
        # depthwise: the window kernel does zero padding, bias, clamp (and quantization)
        bias, bstep = (bias, 4) if bias else (alloc(4, bytes(4)), 0)
        if quant and not fuses_quant(kh):
            raise ValueError(f"quantized-output depthwise supports only {window.SIZES}")
        if kh in window.TAP_SIZES:                          # 7x7: read each tap from a zero-padded input
            xp, steps = plan_pad(x, pad, 0.0, alloc)
            for n in range(x.n):
                img = window.Planes(xp.addr + n * x.c * xp.h * xp.w * 4, x.c, xp.h, xp.w)
                steps.append((window.source("dw", kh, stride),
                              window.plan_dw_tap(kh, img, stride, out + n * cout * ohw * 4, ho, wo, weight, bias, bstep,
                                                 clamp)))
            return steps
        steps = []
        for n in range(x.n):
            img = window.Planes(x.addr + n * x.c * x.h * x.w * 4, x.c, x.h, x.w)
            o = out + n * (quant[3] if quant else cout * ohw * 4)
            steps.append((window.source("dwq" if quant else "dw", kh, stride),
                          window.plan_dw(kh, img, stride, pad, o, ho, wo, weight, bias, bstep, clamp,
                                         quant=quant[:3] if quant else None)))
        return steps
    if quant:
        raise ValueError("quantized output is supported only for depthwise conv")
    xp, steps = plan_pad(x, pad, 0.0, alloc)
    es = x.es
    cin_g, cout_g = x.c // groups, cout // groups
    for n in range(x.n):
        for g in range(groups):
            bm = Mat(bias + g * cout_g * es, cout_g, ohw, es, 0) if bias else None
            steps += _conv_group1(xp, n, g * cin_g, cin_g, weight + g * cout_g * cin_g * kh * kw * es, cout_g, kh, kw,
                                  stride, out + (n * cout + g * cout_g) * ohw * es, ho, wo, bm, alloc)
    if clamp != NO_CLAMP:
        whole = ew.Operand(out, (ohw * es, es))             # [N·cout, Ho·Wo]
        steps += _ew(half, "hardtanh", (x.n * cout, ohw), whole, [whole],
                     (ew.f32bits(clamp[0]), ew.f32bits(clamp[1])))
    return steps


def _dw_half(x: Nchw, weight: int, k: int, out: int, alloc: Alloc, bias: int, stride: int, pad: int,
             clamp: tuple[float, float], ho: int, wo: int) -> list[Step]:
    """fp16 depthwise: build a [C, k·k+1] fp16 pack, k·k weights then one bias per channel (word-aligned, streamed in
    with ldunifa), and emit the window kernel. The window kernel does zero padding. If the input width is odd or the
    address is not word-aligned, build a padded even-width input and emit with pad 0."""
    c = x.c
    steps: list[Step] = []
    xp, kpad = x, pad
    if x.w % 2 or x.addr % 4:
        xp, steps = plan_pad(x, pad, 0.0, alloc)
        kpad = 0
    kk = k * k
    wpack = alloc((c * (kk + 1) * 2 + 3) // 4 * 4, None)
    steps += ew.plan_half("copy", (c, kk), ew.Operand(wpack, ((kk + 1) * 2, 2)), [ew.Operand(weight, (kk * 2, 2))])
    bcol = ew.Operand(wpack + kk * 2, ((kk + 1) * 2,))
    steps += (ew.plan_half("copy", (c,), bcol, [ew.Operand(bias, (2,))]) if bias else
              ew.plan_half("fill", (c,), bcol, [], (0,)))
    for n in range(x.n):
        img = window.Planes(xp.addr + n * c * xp.plane, c, xp.h, xp.w)
        steps.append((window.source_half("dw", k, stride),
                      window.plan_dw_half(k, img, stride, kpad, out + n * c * ho * wo * 2, ho, wo, wpack, clamp)))
    return steps


def plan_maxpool(x: Nchw, k: int, stride: int, pad: int, out: int, out_idx: int, alloc: Alloc,
                 ceil: bool = False) -> list[Step]:
    """max_pool2d_with_indices (dilation 1) → out [N, C, Ho, Wo] (same dtype as x), out_idx int64 of the same shape.
    With ceil_mode, pad bottom/right with extra -inf by the last window's overhang (indices use the unpadded W, so the
    kernel is the same)."""
    ho, wo = out_size(x.h, k, stride, pad, ceil), out_size(x.w, k, stride, pad, ceil)
    if ho <= 0 or wo <= 0 or x.n * x.c == 0:
        return []
    extra = (max(0, (ho - 1) * stride + k - x.h - 2 * pad), max(0, (wo - 1) * stride + k - x.w - 2 * pad))
    xp, steps = plan_pad(x, pad, float("-inf"), alloc, extra)
    planes = window.Planes(xp.addr, x.n * x.c, xp.h, xp.w)
    if x.es == 2:                                           # fp16: even-width padded input, values written as fp16
        steps.append((window.source_half("max", k), window.plan_max_half(k, planes, stride, out, ho, wo, out_idx,
                                                                         pad, x.w)))
        return steps
    steps.append((window.source("max", k), window.plan("max", k, planes, stride, out, ho, wo, out_idx=out_idx,
                                                       pad=pad, orig_w=x.w)))
    return steps
