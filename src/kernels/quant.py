"""int8 compute plans (quantize): lower convolution (groups = 1) and linear to int8 GEMM (kernels/igemm.py).

Static quantization: weights use a per-output-channel scale s_w[o] (symmetric, ±127), activations a per-tensor scale
s_x and zero point zp (asymmetric, -128 to 127, x ≈ s_x·(q - zp)). The zero-point term -scale[o]·zp·Σ_k w[o, k] is
folded into the bias ahead of time by quantize().
- quantize() builds the weights on the host as [M16, K16] int8 (spare rows/columns 0). K order is the im2col row order
  (input channel, ky, kx). pack_a16_i8 packs them into int32 panels (once, as a prepare step, on the compile path).
- Input B: fp32 activations are written to int8 [K16, N32] by quant_i8 (multiply by 1/s_x, add zp, clamp to
  [-128, 127], round to nearest). Zero padding is filled in fp32 before quantization, so it becomes the zero point.
  Convolution uses one per tap (same placement as conv.py's im2col), linear one transposed view of the input. Spare
  rows/columns are not filled: the spare K columns of the weights are 0 so their products are 0, and results in spare
  N columns are discarded (int8 has no NaN either).
- igemm_dq: the int32 accumulators (exact, |sum| < 2^31 for K ≤ 8192) are finished in registers and written as fp32:
  out = min(max(itof(C)·scale[o] + bias[o], lo), hi). quantize() premultiplies scale = s_x·s_w[o].
  scale and bias are packed once into the epilogue table [M16, 2] (interleaved) (plan_sb); lo, hi are the following
  ReLU/ReLU6 folded in by G (∓inf if none). Only valid output rows/columns are written. If G folds a residual add
  after the conv (fuse_add), the residual R with the same layout is added before clamping:
  min(max(itof(C)·scale[o] + bias[o] + R, lo), hi) (igemm_dqr).
The CPU reference (qpu_engine._quant) computes in the same order (fp32 multiply → fp32 add → clamp → round half to even
→ integer accumulate → itof → multiply → add → clamp), so results match bit for bit.
"""

from __future__ import annotations

from . import eltwise as ew
from . import igemm, tuning
from .conv import NO_CLAMP, Nchw, out_size, plan_pad
from .matmul import Alloc, Step

Q_LO, Q_HI = -128.0, 127.0
K_MAX = 8192                 # K per igemm tile
MAX_TILES = 65535


def up(x: int, m: int) -> int:
    return -(-x // m) * m


def quant_consts(inv_scale: float, zp: int) -> tuple[int, ...]:
    return (ew.f32bits(inv_scale), ew.f32bits(float(zp)), ew.f32bits(Q_LO), ew.f32bits(Q_HI))


def plan_pack(w: int, m16: int, k16: int, ap: int) -> list[Step]:
    """int8 weights [m16, k16] (row-major contiguous) → int32 panels (sgemm.packed_bytes(m16, k16) bytes)."""
    return [(igemm.pack_source(), [igemm.pack_dispatch(m16, k16, w, ap)])]


def sb_bytes(m: int) -> int:
    return up(m, 16) * 8


def plan_sb(scale: int, bias: int, m: int, sb: int) -> list[Step]:
    """Epilogue table [M16, 2] = (scale[o], bias[o]). Spare rows are not written (the kernel does not output them)."""
    return [(ew.source("copy"), ew.plan("copy", (m,), ew.Operand(sb + 4 * j, (8,)), [ew.Operand(a, (4,))]))
            for j, a in enumerate((scale, bias))]


Clamp = tuple[float, float]
Residual = tuple[int, int] | None   # (residual start address, residual buffer last element address)


def _gemm_dequant(ap: int, m: int, k16: int, b: int, n: int, out: int, ldc: int, ldl: int, sb: int, clamp: Clamp,
                  alloc: Alloc, res: Residual = None) -> list[Step]:
    """Ap · B(int8 [k16, N32]) → out + o·ldc + j·ldl = min(max(itof(C[o, j])·scale[o] + bias[o] (+ R), lo), hi)
    (o < m, j < n). res = (this GEMM's residual start address, residual buffer last element address): same layout as
    the output."""
    m16, n32 = up(m, 16), up(n, 32)
    if k16 > K_MAX or (m16 // 16) * (n32 // 32) > MAX_TILES:
        raise ValueError(f"int8 GEMM {m}x{n}x{k16}: K ≤ {K_MAX}, tiles ≤ {MAX_TILES}")
    r0, last = res if res is not None else (0, None)
    table = alloc((m16 // 16) * (n32 // 32) * igemm.DQ_DESC_BYTES,
                  igemm.dq_table(m, n, k16, ap, b, out, ldc, ldl, sb, r0, tuning.group("igemm", (m, k16, n))))
    refs = (ap, b, out, sb) + ((r0,) if res is not None else ())
    return [(igemm.igemm_dq_source(res=res is not None),
             [igemm.igemm_dq_dispatch(m16, n32, k16, table, ldc, ldl, *clamp, refs=refs, res_last=last)])]


def plan_qconv2d(x: Nchw, ap: int, cout: int, kh: int, kw: int, out: int, alloc: Alloc, sb: int, inv_sx: float, zp: int,
                 stride: int = 1, pad: int = 0, clamp: Clamp = NO_CLAMP, res: int = 0) -> list[Step]:
    """groups = 1 int8 conv. x is contiguous NCHW fp32, ap the packed weight panels, sb the epilogue table, out a
    contiguous fp32 [N, cout, Ho, Wo]. res (if nonzero) is a residual with out's shape and layout, added in the
    epilogue before clamping (fuse_add)."""
    ho, wo = out_size(x.h, kh, stride, pad), out_size(x.w, kw, stride, pad)
    if ho <= 0 or wo <= 0 or x.n == 0 or cout == 0:
        return []
    k16 = up(x.c * kh * kw, 16)
    n = ho * wo
    n32 = up(n, 32)
    xp, steps = plan_pad(x, pad, 0.0, alloc)
    b = alloc(k16 * n32, None)
    qc = quant_consts(inv_sx, zp)
    for img in range(x.n):
        base = xp.addr + img * x.c * xp.plane
        for ky in range(kh):
            for kx in range(kw):
                src = ew.Operand(base + (ky * xp.w + kx) * 4, (xp.plane, stride * xp.w * 4, stride * 4))
                dst = ew.Operand(b + (ky * kw + kx) * n32, (kh * kw * n32, wo, 1))
                steps.append((ew.source("quant_i8"), ew.plan("quant_i8", (x.c, ho, wo), dst, [src], qc)))
        steps += _gemm_dequant(ap, cout, k16, b, n, out + img * cout * n * 4, n * 4, 4, sb, clamp, alloc,
                               _res(res, img, cout * n * 4, x.n))
    return steps


def plan_qconv1x1_pre(b: int, n_img: int, k16: int, hw: int, ap: int, cout: int, out: int, alloc: Alloc, sb: int,
                      clamp: Clamp = NO_CLAMP, res: int = 0) -> list[Step]:
    """1x1 stride 1 int8 conv on an input already quantized by the previous node (dwq): b is a contiguous int8
    [K16, N32] per sample (N32 = up(H·W, 32)). out is contiguous fp32 [N, cout, H, W]; res as in plan_qconv2d."""
    img = k16 * up(hw, 32)
    steps: list[Step] = []
    for i in range(n_img):
        steps += _gemm_dequant(ap, cout, k16, b + i * img, hw, out + i * cout * hw * 4, hw * 4, 4, sb, clamp, alloc,
                               _res(res, i, cout * hw * 4, n_img))
    return steps


def _res(res: int, img: int, img_bytes: int, n_img: int) -> Residual:
    """Residual (start, buffer last element) addresses for sample img. None if res is 0."""
    return (res + img * img_bytes, res + n_img * img_bytes - 4) if res else None


def plan_qlinear(x: ew.Operand, rows: int, k: int, ap: int, m: int, out: ew.Operand, alloc: Alloc, sb: int,
                 inv_sx: float, zp: int, clamp: Clamp = NO_CLAMP) -> list[Step]:
    """y[r, o] = Σ_i x[r, i]·W[o, i] (int8). x is a rows × k fp32 view (byte strides (row, col)), out a rows × m
    view."""
    if rows == 0 or m == 0:
        return []
    k16 = up(k, 16)
    n32 = up(rows, 32)
    b = alloc(k16 * n32, None)
    rs, cs = x.strides
    steps: list[Step] = [(ew.source("quant_i8"), ew.plan("quant_i8", (k, rows), ew.Operand(b, (n32, 1)),
                                                         [ew.Operand(x.addr, (cs, rs))], quant_consts(inv_sx, zp)))]
    ors, ocs = out.strides
    return steps + _gemm_dequant(ap, m, k16, b, rows, out.addr, ocs, ors, sb, clamp, alloc)


def plan_dequant_weight(w: int, rows: int, cols: int, scale: int, out: int) -> list[Step]:
    """fp32 [rows, cols] = itof(int8 w[rows, cols])·scale[row] (weight-only int8, depthwise)."""
    return [(ew.source("dequant8"), ew.plan("dequant8", (rows, cols), ew.Operand(out, (cols * 4, 4)),
                                            [ew.Operand(w, (cols, 1)), ew.Operand(scale, (4, 0))]))]
