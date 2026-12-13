"""int8 precision (`quantize`).

`quantize(model, calib=None, weight_only=False) -> (model, report)`. Changes a copy; the original is left alone.

CNN (weight_only=False, calib required):
1. Fold a batch norm that directly follows a convolution into it (pairs found by fx tracing, or Sequential
   neighbours when tracing fails).
2. First calibration pass: collect value samples and the exact min/max of each target layer's input, and pick the
   activation scale s_x and zero point zp from the clip range with the lowest mean squared quantization error (per
   tensor, asymmetric, -128..127, x ≈ s_x·(q - zp)). Weights are per output channel absmax/127 (symmetric). The
   zero point term -scale[o]·zp·Σ_k w[o, k] is folded into the bias.
3. Second calibration pass (first sqnr_samples samples): measure per layer the SQNR between fp32 and int8 outputs on
   the same input. Below 20 dB the layer is not converted to int8 and keeps fp16-rounded weights (computed in fp32
   until an fp16 kernel exists).
4. Convert. groups = 1 convolution → QConv2d (int8 compute), Linear → QLinear (int8 compute), other groups
   (depthwise, etc.) → WQConv2d (int8 weights unpacked to fp32). Unsupported forms (dilation, padding_mode, etc.)
   are skipped and listed in the report.
LLM (weight_only=True): Linear → WOLinear (per output channel int8 weights, fp32 activations). With no calibration
data, SQNR is measured on the weights themselves. Weights are converted once to the packed layout the GEMV kernel
(kernels/gemv.py) reads directly: Wp[N16/16, K/4, 16, 4] + tail padding. The op is `qpu_engine::wo_linear`; the CPU
implementation unpacks and computes in fp32 (summation order differs from the kernel, so not bit-exact).

The int8 ops are the custom ops `qpu_engine::qconv2d`, `qlinear` and `dequant_weight`. The CPU implementation uses
the kernel's order (fp32 multiply → fp32 zero point add → clamp → round half to even → integer accumulate →
fp32 → multiply → add), so it matches qpu results bit for bit. Arguments the qpu implementation does not accept go
to the device path CPU fallback (warning, stats, QPU_FALLBACK). The compile path converts them to G qconv2d, qlinear
and dequant_weight nodes (_compile).
"""

from __future__ import annotations

import copy
import importlib
import math
from collections.abc import Iterable
from types import ModuleType
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

LIMIT = 127.0
SQNR_MIN_DB = 20.0
CLIP_RATIOS = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5, 0.45, 0.4, 0.35, 0.3)
SAMPLE_CAP = 1 << 16         # max activation samples collected per layer
Q_LO, Q_HI = -128.0, 127.0   # activation int8 range

_ext: ModuleType | None = None
_lib = torch.library.Library("qpu_engine", "DEF")
_lib.define("qconv2d(Tensor x, Tensor wq, Tensor scale, Tensor bias, float inv_sx, int zp, int cout, int kh, "
            "int kw, int stride, int pad) -> Tensor")
_lib.define("qlinear(Tensor x, Tensor wq, Tensor scale, Tensor bias, float inv_sx, int zp, int out_features) "
            "-> Tensor")
_lib.define("dequant_weight(Tensor wq, Tensor scale) -> Tensor")
_lib.define("wo_linear(Tensor x, Tensor wp, Tensor scale, Tensor? bias, int out_features) -> Tensor")
def _gemv() -> ModuleType:
    try:                                        # inside the driver: qpu_engine/kernels
        from .kernels import gemv               # type: ignore[import-not-found]
    except ImportError:                         # repository
        from kernels import gemv                # type: ignore[no-redef]
    return gemv


def pack_wo(q: torch.Tensor) -> torch.Tensor:
    """int8 [N, K] → GEMV packed layout (1-D): [N16/16, K/4, 16, 4] + zero tail padding (kernels/gemv.TAIL). K is a
    multiple of 4."""
    n, k = q.shape
    w = torch.zeros((_up16(n), k), dtype=torch.int8)
    w[:n] = q
    body = w.view(-1, 16, k // 4, 4).permute(0, 2, 1, 3).reshape(-1)
    return torch.cat([body, torch.zeros(_gemv().TAIL, dtype=torch.int8)])


def unpack_wo(wp: torch.Tensor, n: int, k: int) -> torch.Tensor:
    """Inverse of pack_wo (view ops only)."""
    n16 = _up16(n)
    return wp[:n16 * k].view(n16 // 16, k // 4, 16, 4).permute(0, 2, 1, 3).reshape(n16, k)[:n]


def _up16(x: int) -> int:
    return -(-x // 16) * 16


def _out_size(size: int, k: int, stride: int, pad: int) -> int:
    return (size + 2 * pad - k) // stride + 1


# ---- CPU reference (bit-exact with the kernels) -----------------------------------------------------------------

def _quant(x: torch.Tensor, inv_sx: float, zp: int) -> torch.Tensor:
    y = x.float() * torch.tensor(inv_sx, dtype=torch.float32) + torch.tensor(float(zp), dtype=torch.float32)
    return torch.clamp(y, Q_LO, Q_HI).round()              # round: half to even (same as ftoin)


def _dequant(acc: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    return acc.float() * scale + bias                       # separate multiply and add (same as the dequant kernel)


def _qconv2d_cpu(x: torch.Tensor, wq: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor, inv_sx: float, zp: int,
                 cout: int, kh: int, kw: int, stride: int, pad: int) -> torch.Tensor:
    n, c, h, w = x.shape
    k = c * kh * kw
    ho, wo = _out_size(h, kh, stride, pad), _out_size(w, kw, stride, pad)
    cols = F.unfold(_quant(F.pad(x, (pad, pad, pad, pad)), inv_sx, zp), (kh, kw), stride=stride)   # [n, k, ho·wo]
    acc = torch.matmul(wq[:cout, :k].double(), cols.double())                                  # exact for integers
    return _dequant(acc, scale.view(1, -1, 1), bias.view(1, -1, 1)).view(n, cout, ho, wo)


def _qlinear_cpu(x: torch.Tensor, wq: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor, inv_sx: float,
                 zp: int, out_features: int) -> torch.Tensor:
    k = x.shape[-1]
    acc = _quant(x.reshape(-1, k), inv_sx, zp).double() @ wq[:out_features, :k].double().t()
    return _dequant(acc, scale, bias).view(*x.shape[:-1], out_features)


def _wo_linear_cpu(x: torch.Tensor, wp: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor | None,
                   out_features: int) -> torch.Tensor:
    k = x.shape[-1]
    w = unpack_wo(wp, out_features, k).float()
    y = (x.reshape(-1, k).float() @ w.t()) * scale
    if bias is not None:
        y = y + bias
    return y.view(*x.shape[:-1], out_features)


def _wo_linear_fake(x: torch.Tensor, wp: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor | None,
                    out_features: int) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], out_features), dtype=torch.float32)


def _dequant_weight_cpu(wq: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return wq.float() * scale.view((-1,) + (1,) * (wq.dim() - 1))


def _qconv2d_fake(x: torch.Tensor, wq: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor, inv_sx: float, zp: int,
                  cout: int, kh: int, kw: int, stride: int, pad: int) -> torch.Tensor:
    n, _, h, w = x.shape
    return x.new_empty((n, cout, _out_size(h, kh, stride, pad), _out_size(w, kw, stride, pad)))


def _qlinear_fake(x: torch.Tensor, wq: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor, inv_sx: float,
                  zp: int, out_features: int) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], out_features))


def _dequant_weight_fake(wq: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return wq.new_empty(wq.shape, dtype=torch.float32)


_lib.impl("qconv2d", _qconv2d_cpu, "CPU")
_lib.impl("qlinear", _qlinear_cpu, "CPU")
_lib.impl("dequant_weight", _dequant_weight_cpu, "CPU")
_lib.impl("wo_linear", _wo_linear_cpu, "CPU")
torch.library.register_fake("qpu_engine::qconv2d", _qconv2d_fake, lib=_lib)
torch.library.register_fake("qpu_engine::qlinear", _qlinear_fake, lib=_lib)
torch.library.register_fake("qpu_engine::dequant_weight", _dequant_weight_fake, lib=_lib)
torch.library.register_fake("qpu_engine::wo_linear", _wo_linear_fake, lib=_lib)


# ---- qpu implementation -----------------------------------------------------------------------------------------

def _kernels() -> tuple[Any, Any, Any]:
    from . import _ops
    return _ops, importlib.import_module(f"{_ops.K.__name__}.quant"), importlib.import_module(f"{_ops.K.__name__}.sgemm")


def _fallback(name: str, *args: Any) -> torch.Tensor:
    assert _ext is not None
    return _ext._call_fallback(f"qpu_engine::{name}", "", *args)


def _qconv2d_qpu(x: torch.Tensor, wq: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor, inv_sx: float, zp: int,
                 cout: int, kh: int, kw: int, stride: int, pad: int) -> torch.Tensor:
    ops, qk, sg = _kernels()
    args = (x, wq, scale, bias, inv_sx, zp, cout, kh, kw, stride, pad)
    try:
        ops._qpu(x, (torch.float32,))
        ops._qpu(wq, (torch.int8,))
        ops._qpu(scale, (torch.float32,))
        ops._qpu(bias, (torch.float32,))
        ops._need(x.dim() == 4 and wq.dim() == 2, "shape")
        n, c, h, w = x.shape
        m16, k16 = wq.shape
        ops._need((m16, k16) == (_up16(cout), _up16(c * kh * kw)) and scale.shape == bias.shape == (cout,), "weight shape")
        ho, wo = _out_size(h, kh, stride, pad), _out_size(w, kw, stride, pad)
        ops._need(ho > 0 and wo > 0, "output size")
        xc, wc, sc, bc = x.contiguous(), wq.contiguous(), scale.contiguous(), bias.contiguous()
        out = ops._new((n, cout, ho, wo), torch.float32)
        addr = ops._ext._addr
        with ops.Launch() as L:
            L.keep += [xc, wc, sc, bc]
            ap, sb = L.alloc(sg.packed_bytes(m16, k16)), L.alloc(qk.sb_bytes(cout))
            steps = qk.plan_pack(addr(wc), m16, k16, ap) + qk.plan_sb(addr(sc), addr(bc), cout, sb) + qk.plan_qconv2d(
                qk.Nchw(addr(xc), n, c, h, w), ap, cout, kh, kw, addr(out), L.alloc, sb, inv_sx, zp, stride, pad)
            L.run(steps)
        return out
    except (ops.Unsupported, ValueError):
        return _fallback("qconv2d", *args)


def _qlinear_qpu(x: torch.Tensor, wq: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor, inv_sx: float,
                 zp: int, out_features: int) -> torch.Tensor:
    ops, qk, sg = _kernels()
    args = (x, wq, scale, bias, inv_sx, zp, out_features)
    try:
        ops._qpu(x, (torch.float32,))
        ops._qpu(wq, (torch.int8,))
        ops._qpu(scale, (torch.float32,))
        ops._qpu(bias, (torch.float32,))
        k = x.shape[-1]
        m16, k16 = wq.shape
        ops._need((m16, k16) == (_up16(out_features), _up16(k)) and scale.shape == bias.shape == (out_features,),
                  "weight shape")
        x2 = x.reshape(-1, k)
        rows = x2.shape[0]
        wc, sc, bc = wq.contiguous(), scale.contiguous(), bias.contiguous()
        out = ops._new((rows, out_features), torch.float32)
        addr = ops._ext._addr
        with ops.Launch() as L:
            L.keep += [x2, wc, sc, bc]
            ap, sb = L.alloc(sg.packed_bytes(m16, k16)), L.alloc(qk.sb_bytes(out_features))
            xop = ops.ew.Operand(addr(x2), tuple(s * 4 for s in x2.stride()))
            steps = qk.plan_pack(addr(wc), m16, k16, ap) + qk.plan_sb(addr(sc), addr(bc), out_features, sb) + \
                qk.plan_qlinear(xop, rows, k, ap, out_features, ops.ew.Operand(addr(out), (out_features * 4, 4)),
                                L.alloc, sb, inv_sx, zp)
            L.run(steps)
        return out.view(*x.shape[:-1], out_features)
    except (ops.Unsupported, ValueError):
        return _fallback("qlinear", *args)


def _dequant_weight_qpu(wq: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    ops, qk, _ = _kernels()
    try:
        ops._qpu(wq, (torch.int8,))
        ops._qpu(scale, (torch.float32,))
        ops._need(wq.dim() >= 1 and scale.shape == (wq.shape[0],), "shape")
        wc, sc = wq.contiguous(), scale.contiguous()
        out = ops._new(tuple(wq.shape), torch.float32)
        rows = wq.shape[0]
        if out.numel():
            addr = ops._ext._addr
            with ops.Launch() as L:
                L.keep += [wc, sc]
                L.run(qk.plan_dequant_weight(addr(wc), rows, wq.numel() // rows, addr(sc), addr(out)))
        return out
    except (ops.Unsupported, ValueError):
        return _fallback("dequant_weight", wq, scale)


def _wo_linear_qpu(x: torch.Tensor, wp: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor | None,
                   out_features: int) -> torch.Tensor:
    ops, _, _ = _kernels()
    gv = _gemv()
    try:
        ops._qpu(x, (torch.float32,))
        ops._qpu(wp, (torch.int8,))
        ops._qpu(scale, (torch.float32,))
        if bias is not None:
            ops._qpu(bias, (torch.float32,))
        k = x.shape[-1]
        ops._need(wp.dim() == 1 and wp.numel() == gv.packed_bytes(out_features, k) and scale.shape == (out_features,)
                  and (bias is None or bias.shape == (out_features,)), "weight shape")
        x2 = x.reshape(-1, k).contiguous()
        rows = x2.shape[0]
        sc = scale.contiguous()
        bc = bias.contiguous() if bias is not None else None
        out = ops._new((rows, out_features), torch.float32)
        addr = ops._ext._addr
        with ops.Launch() as L:
            L.keep += [x2, wp, sc] + ([bc] if bc is not None else [])
            b, bstep = (addr(bc), 4) if bc is not None else (L.alloc(4, bytes(4)), 0)
            L.run(gv.plan_wo_linear(addr(x2), rows, k, k * 4, addr(wp), out_features, addr(sc), b, bstep, addr(out),
                                    out_features * 4, L.alloc))
        return out.view(*x.shape[:-1], out_features)
    except (ops.Unsupported, ValueError):
        return _fallback("wo_linear", x, wp, scale, bias, out_features)


def register(ext: ModuleType) -> None:
    """Called once when the plugin loads. Registers the qpu implementations on PrivateUse1."""
    global _ext
    if _ext is not None:
        return
    _ext = ext
    _lib.impl("qconv2d", _qconv2d_qpu, "PrivateUse1")
    _lib.impl("qlinear", _qlinear_qpu, "PrivateUse1")
    _lib.impl("dequant_weight", _dequant_weight_qpu, "PrivateUse1")
    _lib.impl("wo_linear", _wo_linear_qpu, "PrivateUse1")


# ---- modules ----------------------------------------------------------------------------------------------------

class QConv2d(nn.Module):
    """int8 convolution (groups = 1). weight_q [M16, K16] int8 (K = cin·kh·kw, padding rows/cols 0),
    scale = s_x·s_w[o], bias has the zero point term folded in."""

    def __init__(self, weight_q: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor, inv_sx: float, zp: int,
                 cout: int, kh: int, kw: int, stride: int, pad: int) -> None:
        super().__init__()
        self.register_buffer("weight_q", weight_q)
        self.register_buffer("scale", scale)
        self.register_buffer("bias", bias)
        self.inv_sx, self.zp, self.cout, self.kh, self.kw = inv_sx, zp, cout, kh, kw
        self.stride, self.pad = stride, pad

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.ops.qpu_engine.qconv2d(x, self.weight_q, self.scale, self.bias, self.inv_sx, self.zp, self.cout,
                                            self.kh, self.kw, self.stride, self.pad)

    def extra_repr(self) -> str:
        return f"cout={self.cout}, k={self.kh}x{self.kw}, stride={self.stride}, pad={self.pad}, int8"


class QLinear(nn.Module):
    """int8 linear. weight_q [M16, K16] int8, scale = s_x·s_w[o], bias has the zero point term folded in."""

    def __init__(self, weight_q: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor, inv_sx: float, zp: int,
                 out_features: int) -> None:
        super().__init__()
        self.register_buffer("weight_q", weight_q)
        self.register_buffer("scale", scale)
        self.register_buffer("bias", bias)
        self.inv_sx, self.zp, self.out_features = inv_sx, zp, out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.ops.qpu_engine.qlinear(x, self.weight_q, self.scale, self.bias, self.inv_sx, self.zp,
                                            self.out_features)

    def extra_repr(self) -> str:
        return f"out_features={self.out_features}, int8"


class WQConv2d(nn.Module):
    """Convolution that unpacks int8 weights (per output channel scale) to fp32 (depthwise etc., groups > 1)."""

    def __init__(self, conv: nn.Conv2d, weight_q: torch.Tensor, wscale: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("weight_q", weight_q)
        self.register_buffer("wscale", wscale)
        self.bias = None if conv.bias is None else nn.Parameter(conv.bias.detach().clone(), requires_grad=False)
        self.stride, self.padding, self.groups = conv.stride, conv.padding, conv.groups

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.ops.qpu_engine.dequant_weight(self.weight_q, self.wscale)
        return F.conv2d(x, w, self.bias, self.stride, self.padding, 1, self.groups)


class WOLinear(nn.Module):
    """Weight-only int8 linear (LLM). Weights use the GEMV packed layout (pack_wo); compute is fp32."""

    def __init__(self, in_features: int, out_features: int, weight_p: torch.Tensor, wscale: torch.Tensor,
                 bias: torch.Tensor | None) -> None:
        """weight_p is already packed (pack_wo). Used to build directly from a pre-converted file (large LLM loads)."""
        super().__init__()
        self.register_buffer("weight_p", weight_p)
        self.register_buffer("wscale", wscale)
        self.bias = None if bias is None else nn.Parameter(bias, requires_grad=False)
        self.in_features, self.out_features = in_features, out_features

    @classmethod
    def from_linear(cls, lin: nn.Linear, weight_q: torch.Tensor, wscale: torch.Tensor) -> "WOLinear":
        bias = None if lin.bias is None else lin.bias.detach().float().clone()
        return cls(lin.in_features, lin.out_features, pack_wo(weight_q), wscale, bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.ops.qpu_engine.wo_linear(x.float(), self.weight_p, self.wscale, self.bias, self.out_features)
        return y if y.dtype == x.dtype else y.to(x.dtype)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, int8 weights"


# ---- quantize ---------------------------------------------------------------------------------------------------

def _get(root: nn.Module, name: str) -> nn.Module:
    return root.get_submodule(name)


def _set(root: nn.Module, name: str, mod: nn.Module) -> None:
    parent, _, leaf = name.rpartition(".")
    setattr(root.get_submodule(parent) if parent else root, leaf, mod)


def _bn_pairs(model: nn.Module) -> list[tuple[str, str]]:
    """(conv name, name of the batch norm right after it). Only when that norm is the conv output's sole user."""
    try:
        gm = torch.fx.symbolic_trace(model)
    except Exception:                       # model cannot be traced: only neighbours inside a Sequential
        pairs = []
        for pname, mod in model.named_modules():
            if isinstance(mod, nn.Sequential):
                kids = list(mod.named_children())
                for (a, ma), (b, mb) in zip(kids, kids[1:]):
                    if isinstance(ma, nn.Conv2d) and isinstance(mb, nn.BatchNorm2d):
                        pre = f"{pname}." if pname else ""
                        pairs.append((pre + a, pre + b))
        return pairs
    calls: dict[str, int] = {}
    for node in gm.graph.nodes:
        if node.op == "call_module":
            calls[node.target] = calls.get(node.target, 0) + 1
    pairs = []
    for node in gm.graph.nodes:
        if node.op != "call_module" or not isinstance(_get(gm, node.target), nn.BatchNorm2d):
            continue
        src = node.args[0]
        if (isinstance(src, torch.fx.Node) and src.op == "call_module" and isinstance(_get(gm, src.target), nn.Conv2d)
                and len(src.users) == 1 and calls[src.target] == 1 and calls[node.target] == 1):
            pairs.append((src.target, node.target))
    return pairs


@torch.no_grad()
def _fold(model: nn.Module) -> list[str]:
    folded = []
    for cname, bname in _bn_pairs(model):
        conv, bn = _get(model, cname), _get(model, bname)
        assert isinstance(conv, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d)
        if bn.running_mean is None or bn.running_var is None:
            continue
        s = (bn.weight.double() if bn.weight is not None else 1.0) / torch.sqrt(bn.running_var.double() + bn.eps)
        b = conv.bias.double() if conv.bias is not None else torch.zeros_like(bn.running_mean, dtype=torch.float64)
        beta = bn.bias.double() if bn.bias is not None else 0.0
        conv.weight.copy_((conv.weight.double() * s.view(-1, 1, 1, 1)).to(conv.weight.dtype))
        new_b = ((b - bn.running_mean.double()) * s + beta).to(conv.weight.dtype)
        if conv.bias is None:
            conv.bias = nn.Parameter(new_b, requires_grad=False)
        else:
            conv.bias.copy_(new_b)
        _set(model, bname, nn.Identity())
        folded.append(cname)
    return folded


def _kind(mod: nn.Module) -> str | None:
    """Conversion kind: "conv" (int8 compute), "wconv" (int8 weights), "linear", None (skip)."""
    if isinstance(mod, nn.Linear):
        return "linear"
    if isinstance(mod, nn.Conv2d):
        p, s, k = mod.padding, mod.stride, mod.kernel_size
        if (isinstance(p, str) or mod.padding_mode != "zeros" or tuple(mod.dilation) != (1, 1) or p[0] != p[1]
                or s[0] != s[1]):
            return None
        return "conv" if mod.groups == 1 else "wconv"
    return None


def _weight_q(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric int8 per output channel (dim 0). Returns (int8 weights, fp32 scale)."""
    w2 = w.detach().float().cpu().reshape(w.shape[0], -1)
    s = w2.abs().amax(dim=1) / LIMIT
    s = torch.where(s > 0, s, torch.ones_like(s))
    q = torch.clamp(torch.round(w2 / s[:, None]), -LIMIT, LIMIT).to(torch.int8)
    return q.reshape(w.shape), s


def act_qparams(lo: float, hi: float) -> tuple[float, int]:
    """Range [lo, hi] (widened to include 0) → (s_x, zp). lo maps near -128, hi near 127 (zp rounded to int)."""
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    if not hi > lo:
        return 1.0, 0
    s = (hi - lo) / (Q_HI - Q_LO)
    return s, int(min(max(round(Q_LO - lo / s), Q_LO), Q_HI))


def _act_err(samples: torch.Tensor, lo: float, hi: float) -> float:
    s, zp = act_qparams(lo, hi)
    q = torch.clamp(torch.round(samples / s) + zp, Q_LO, Q_HI)
    return float(((q - zp) * s - samples).double().pow(2).mean())


def _act_qparams(samples: torch.Tensor, lo: float, hi: float) -> tuple[float, int]:
    """Value samples and exact min/max → (s_x, zp) of the clip range with the lowest mean squared quantization error.
    Picks from CLIP_RATIOS the upper ratio, then the lower, then the upper again (the other end keeps its pick)."""
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    if not hi > lo:
        return 1.0, 0
    r_lo, r_hi = 1.0, 1.0
    for side in ("hi", "lo", "hi"):
        if (lo if side == "lo" else hi) == 0:
            continue
        errs = {r: _act_err(samples, lo * (r if side == "lo" else r_lo), hi * (r if side == "hi" else r_hi))
                for r in CLIP_RATIOS}
        best = min(errs, key=lambda r: (errs[r], -r))
        r_lo, r_hi = (best, r_hi) if side == "lo" else (r_lo, best)
    return act_qparams(lo * r_lo, hi * r_hi)


def _batches(calib: Any) -> Iterable[tuple[Any, ...]]:
    if isinstance(calib, torch.Tensor):
        yield (calib,)
        return
    for b in calib:
        yield b if isinstance(b, (tuple, list)) else (b,)


def _sqnr(signal: float, noise: float) -> float:
    if noise == 0:
        return math.inf
    return 10 * math.log10(signal / noise) if signal > 0 else -math.inf


def _make(kind: str, mod: nn.Module, qp: tuple[float, int] | None) -> nn.Module:
    if kind == "wconv":
        assert isinstance(mod, nn.Conv2d)
        q, s = _weight_q(mod.weight)
        return WQConv2d(mod, q, s)
    if kind == "wlinear":
        assert isinstance(mod, nn.Linear)
        q, s = _weight_q(mod.weight)
        return WOLinear.from_linear(mod, q, s)
    assert qp is not None
    s_x, zp = qp
    q, s_w = _weight_q(mod.weight)
    m = q.shape[0]
    k = q[0].numel()
    wq = torch.zeros((_up16(m), _up16(k)), dtype=torch.int8)
    wq[:m, :k] = q.reshape(m, k)
    scale = (s_w * s_x).float()
    bias = mod.bias.detach().float().cpu() if mod.bias is not None else torch.zeros(m)
    bias = fold_zero_point(bias, scale, q.reshape(m, k), zp)
    inv = float(torch.tensor(1.0 / s_x, dtype=torch.float32))
    if kind == "conv":
        assert isinstance(mod, nn.Conv2d)
        return QConv2d(wq, scale, bias, inv, zp, m, mod.kernel_size[0], mod.kernel_size[1], mod.stride[0],
                       mod.padding[0])
    return QLinear(wq, scale, bias, inv, zp, m)


def fold_zero_point(bias: torch.Tensor, scale: torch.Tensor, q: torch.Tensor, zp: int) -> torch.Tensor:
    """bias[o] - scale[o]·zp·Σ_k q[o, k] (computed in float64, returned as fp32). Same formula as onnx2g."""
    return (bias.double() - scale.double() * zp * q.long().sum(1).double()).float()


def _fp16_copy(mod: nn.Module) -> nn.Module:
    out = copy.deepcopy(mod)
    with torch.no_grad():
        out.weight.copy_(out.weight.half().float())
    return out


@torch.no_grad()
def _replaced_weights(model: nn.Module) -> dict[int, Any]:
    """deepcopy memo: in weight-only mode, Linear weights about to become WOLinear are not copied; the copy briefly
    points at the original tensor (the reference goes away on conversion, so LLM fp32 weights are not held twice).
    Tensors other modules also use (an embedding tied to the output layer, etc.) are copied, keeping the copy apart."""
    lin = {id(m.weight) for m in model.modules() if isinstance(m, nn.Linear) and m.in_features % 16 == 0}
    other = {id(p) for m in model.modules() if not isinstance(m, nn.Linear) for p in m.parameters(recurse=False)}
    other |= {id(p) for m in model.modules() if isinstance(m, nn.Linear) and m.in_features % 16
              for p in m.parameters(recurse=False)}
    return {id(m.weight): m.weight for m in model.modules()
            if isinstance(m, nn.Linear) and id(m.weight) in lin and id(m.weight) not in other}


def quantize(model: nn.Module, calib: Any = None, weight_only: bool = False,
             sqnr_samples: int = 64) -> tuple[nn.Module, dict[str, Any]]:
    """Converts a copy of model to int8 (see module doc). calib is one input tensor (a batch) or an iterable of batches
    (a tensor or a tuple of model args). Report: layers (name → kind, sqnr_db), quantized, promoted (layers kept in
    fp16, with SQNR), skipped, folded."""
    qm = copy.deepcopy(model, _replaced_weights(model) if weight_only else None).eval()
    device = next((p.device for p in qm.parameters()), torch.device("cpu"))
    report: dict[str, Any] = {"mode": "weight_only" if weight_only else "int8", "layers": {}, "quantized": [],
                              "promoted": [], "skipped": [], "folded": []}
    if weight_only:
        for name, mod in list(qm.named_modules()):
            if not isinstance(mod, nn.Linear):
                continue
            q, s = _weight_q(mod.weight)
            w = mod.weight.detach().float().cpu()
            deq = q.float() * s.view(-1, 1)
            db = _sqnr(float((w.double() ** 2).sum()), float(((w - deq).double() ** 2).sum()))
            report["layers"][name] = {"kind": "int8_weight", "sqnr_db": db}
            if mod.in_features % 16:                    # the GEMV kernel unrolls K by 16
                report["skipped"].append({"name": name, "reason": f"in_features {mod.in_features} % 16 != 0"})
            elif db < SQNR_MIN_DB:
                _set(qm, name, _fp16_copy(mod))
                report["promoted"].append({"name": name, "sqnr_db": db})
            else:
                _set(qm, name, WOLinear.from_linear(mod, q, s).to(device))
                report["quantized"].append(name)
        return qm, report

    if calib is None:
        raise ValueError("quantize: CNN int8 needs calibration data (calib). For weights only, use weight_only=True")
    report["folded"] = _fold(qm)
    targets = {}
    for name, mod in qm.named_modules():
        kind = _kind(mod)
        if kind is not None:
            targets[name] = (kind, mod)
        elif isinstance(mod, nn.Conv2d):
            report["skipped"].append(name)

    # pass 1: input value samples and exact min/max
    samples: dict[str, list[torch.Tensor]] = {n: [] for n, (k, _) in targets.items() if k != "wconv"}
    counts = dict.fromkeys(samples, 0)
    ranges = {n: [math.inf, -math.inf] for n in samples}
    gen = torch.Generator().manual_seed(0)

    def grab(name: str) -> Any:
        def hook(_m: nn.Module, args: tuple[Any, ...]) -> None:
            x = args[0].detach().float().cpu().reshape(-1)
            if x.numel():
                ranges[name][0] = min(ranges[name][0], float(x.min()))
                ranges[name][1] = max(ranges[name][1], float(x.max()))
            room = SAMPLE_CAP - counts[name]     # 1024 per batch even past the cap, so later batches count too
            want = max(room, 1024)
            take = x if x.numel() <= want else x[torch.randint(0, x.numel(), (want,), generator=gen)]
            samples[name].append(take)
            counts[name] += take.numel()
        return hook

    handles = [targets[n][1].register_forward_pre_hook(grab(n)) for n in samples]
    try:
        for b in _batches(calib):
            qm(*[t.to(device) if isinstance(t, torch.Tensor) else t for t in b])
    finally:
        for h in handles:
            h.remove()
    scales = {n: _act_qparams(torch.cat(v), *ranges[n]) if v else (1.0, 0) for n, v in samples.items()}

    # pass 2: per-layer SQNR (fp32 vs int8 on the same input)
    built = {n: _make(kind, mod, scales.get(n)).to(device) for n, (kind, mod) in targets.items()}
    sums = {n: [0.0, 0.0] for n in targets}

    def measure(name: str) -> Any:
        def hook(_m: nn.Module, args: tuple[Any, ...], out: torch.Tensor) -> None:
            yq = built[name](args[0]).detach().double().cpu()
            y = out.detach().double().cpu()
            sums[name][0] += float((y ** 2).sum())
            sums[name][1] += float(((y - yq) ** 2).sum())
        return hook

    handles = [mod.register_forward_hook(measure(n)) for n, (_, mod) in targets.items()]
    seen = 0
    try:
        for b in _batches(calib):
            if seen >= sqnr_samples:
                break
            qm(*[t.to(device) if isinstance(t, torch.Tensor) else t for t in b])
            first = b[0]
            seen += first.shape[0] if isinstance(first, torch.Tensor) and first.dim() else 1
    finally:
        for h in handles:
            h.remove()

    for name, (kind, mod) in targets.items():
        db = _sqnr(*sums[name])
        report["layers"][name] = {"kind": {"conv": "int8", "linear": "int8", "wconv": "int8_weight"}[kind],
                                  "sqnr_db": db}
        if name in scales:
            report["layers"][name]["s_x"], report["layers"][name]["zp"] = scales[name]
        if db < SQNR_MIN_DB:
            _set(qm, name, _fp16_copy(mod))
            report["promoted"].append({"name": name, "sqnr_db": db})
            report["layers"][name]["kind"] = "fp16"
        else:
            _set(qm, name, built[name])
            report["quantized"].append(name)
    return qm, report
