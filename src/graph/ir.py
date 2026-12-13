"""Graph IR. Does not import PyTorch: the compile backend (FX) and the HTTP secondary path (ONNX) both
translate into the same IR.

- Storage: one chunk of bytes. Kinds are input (external buffer), slot (input slot G owns in the arena; the caller
  copies data in on every call), param (external buffer such as weights), const (small constant whose data G owns),
  temp (value produced by a node; the memory plan decides where it goes).
- Value: a view on a storage (shape, strides in elements, start offset in elements). View ops (reshape, transpose,
  slice, expand, ...) create no node, just a new Value on the same storage. A copy node is added only where
  contiguity is required.
- Node: one op (op, input Values, output Values, attrs). Outputs are always contiguous Values on new temp storages.

Ops: conv2d, batchnorm, unary, binary, matmul, maxpool2d, mean, argmax, cat, copy, plus the LLM ops fill,
cast, embedding, index_copy, sdpa, assign, rope, rmsnorm, softmax, bmm, upsample.
dtype: f32 (compute), i64 (argmax output, small integers such as positions and cache lengths, add/sub only),
i8 (quantized weights), b8 (attention bool mask). int8 compute happens inside qconv2d and qlinear nodes.
assign writes to an input storage outside the graph (in-place input update left by aot, e.g. a static KV cache). Its
output Value is that input, not a new temp. All other nodes write to new temps (passes.inplace_index_copy rewrites
index_copy to write straight into its input).
"""

from __future__ import annotations

import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

ITEMSIZE = {"f32": 4, "i64": 8, "i8": 1, "b8": 1}
QPACK_PAD = 1024        # slack words after a packed int8 panel (kernels/sgemm.PACK_PAD 4096 B, lower checks the size)
KINDS = ("input", "slot", "param", "const", "temp")
NO_CLAMP = {"lo": -math.inf, "hi": math.inf}   # no epilogue clamp (default lo/hi of conv2d, qconv2d, qlinear)
UNARY = ("relu", "hardtanh", "silu", "sigmoid", "neg", "rsqrt", "sin", "cos", "square")
BINARY = ("add", "sub", "mul")


class GraphError(ValueError):
    """Input that cannot be turned into IR (shape or dtype mismatch, etc.)."""


def _pool_size(size: int, k: int, stride: int, pad: int, ceil: bool) -> int:
    """torch pooling output size (dilation 1, same as kernels/conv.out_size). With ceil, the last window starts inside
    the input or left padding."""
    if not ceil:
        return (size + 2 * pad - k) // stride + 1
    n = (size + 2 * pad - k + stride - 1) // stride + 1
    return n - 1 if (n - 1) * stride >= size + pad else n

@dataclass(eq=False)
class Storage:
    kind: str
    nbytes: int
    name: str
    data: bytes | None = None       # const only

    def __repr__(self) -> str:
        return f"Storage({self.kind} {self.name} {self.nbytes}B)"


@dataclass(eq=False)
class Value:
    storage: Storage
    shape: tuple[int, ...]
    dtype: str
    strides: tuple[int, ...]        # in elements
    offset: int = 0                 # in elements
    name: str = ""

    @property
    def itemsize(self) -> int:
        return ITEMSIZE[self.dtype]

    @property
    def numel(self) -> int:
        return math.prod(self.shape)

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def is_contiguous(self) -> bool:
        """Strides of size-1 dims are ignored (any value points at the same element)."""
        want = contiguous_strides(self.shape)
        return self.numel <= 1 or all(s == w for n, s, w in zip(self.shape, self.strides, want) if n != 1)

    def byte_strides(self) -> tuple[int, ...]:
        return tuple(s * self.itemsize for s in self.strides)

    def __repr__(self) -> str:
        return f"Value({self.name} {self.dtype}{list(self.shape)} on {self.storage.name})"


@dataclass(eq=False)
class Node:
    op: str
    inputs: list[Value | None]
    outputs: list[Value]
    attrs: dict[str, Any] = field(default_factory=dict)
    prepare: bool = False           # inputs all from consts/weights: runs once at record time (passes.mark_prepare)

    def __repr__(self) -> str:
        return f"Node({self.op} {self.attrs.get('fn', '')} -> {[o.name for o in self.outputs]})"


def contiguous_strides(shape: Sequence[int]) -> tuple[int, ...]:
    out, acc = [], 1
    for s in reversed(shape):
        out.append(acc)
        acc *= max(s, 1)
    return tuple(reversed(out))


def broadcast_shapes(*shapes: tuple[int, ...]) -> tuple[int, ...]:
    nd = max(len(s) for s in shapes)
    out = []
    for i in range(nd):
        dims = {s[i - nd + len(s)] for s in shapes if i - nd + len(s) >= 0} - {1}
        if len(dims) > 1:
            raise GraphError(f"shapes cannot be broadcast: {shapes}")
        out.append(dims.pop() if dims else 1)
    return tuple(out)


def _dim(d: int, nd: int) -> int:
    if not -nd <= d < max(nd, 1):
        raise GraphError(f"dim {d} out of range (ndim {nd})")
    return d % max(nd, 1)


class Graph:
    def __init__(self) -> None:
        self.nodes: list[Node] = []
        self.inputs: list[Value] = []
        self.params: list[Value] = []
        self.outputs: list[Value] = []
        self._n = 0

    # ---- build ------------------------------------------------------------------------------------------------

    def _name(self, base: str) -> str:
        self._n += 1
        return f"{base}{self._n}"

    def _new(self, kind: str, shape: Sequence[int], dtype: str, name: str, data: bytes | None = None) -> Value:
        if dtype not in ITEMSIZE:
            raise GraphError(f"dtype {dtype}")
        shape = tuple(int(s) for s in shape)
        if any(s < 0 for s in shape):
            raise GraphError(f"negative size {shape}")
        st = Storage(kind, math.prod(shape) * ITEMSIZE[dtype], name, data)
        return Value(st, shape, dtype, contiguous_strides(shape), 0, name)

    def input(self, name: str, shape: Sequence[int], dtype: str = "f32", slot: bool = False) -> Value:
        """With slot, G reserves space in the arena and the caller fills it on every call (inputs whose address changes
        per call)."""
        v = self._new("slot" if slot else "input", shape, dtype, name)
        self.inputs.append(v)
        return v

    def param(self, name: str, shape: Sequence[int], dtype: str = "f32") -> Value:
        """External buffer (weights, etc.). The address is supplied at record time."""
        v = self._new("param", shape, dtype, name)
        self.params.append(v)
        return v

    def const(self, values: Sequence[float], shape: Sequence[int] | None = None) -> Value:
        """f32 constant whose data G owns (small ones only: written to the constant region at record time)."""
        shape = tuple(shape) if shape is not None else (len(values),)
        if math.prod(shape) != len(values):
            raise GraphError("constant value count does not match shape")
        return self._new("const", shape, "f32", self._name("c"), struct.pack(f"<{len(values)}f", *values))

    def const_i64(self, values: Sequence[int], shape: Sequence[int] | None = None) -> Value:
        """int64 constant whose data G owns (small ones such as arange)."""
        shape = tuple(shape) if shape is not None else (len(values),)
        if math.prod(shape) != len(values):
            raise GraphError("constant value count does not match shape")
        return self._new("const", shape, "i64", self._name("c"), struct.pack(f"<{len(values)}q", *values))

    def scalar(self, value: float, shape: Sequence[int] = ()) -> Value:
        """A single value expanded to shape (stride 0)."""
        return self.expand(self.const([value], ()), tuple(shape))

    def _node(self, op: str, inputs: list[Value | None], out_shapes: list[tuple[int, ...]], dtypes: list[str],
              **attrs: Any) -> list[Value]:
        outs = [self._new("temp", s, d, self._name(op[:4])) for s, d in zip(out_shapes, dtypes)]
        self.nodes.append(Node(op, inputs, outs, attrs))
        return outs

    def output(self, *values: Value) -> None:
        self.outputs.extend(values)

    # ---- views (no nodes) ---------------------------------------------------------------------------------------

    def _view(self, x: Value, shape: Sequence[int], strides: Sequence[int], offset: int) -> Value:
        return Value(x.storage, tuple(shape), x.dtype, tuple(strides), offset, self._name("v"))

    def reshape(self, x: Value, shape: Sequence[int]) -> Value:
        shape = list(shape)
        if shape.count(-1) > 1:
            raise GraphError("only one -1 allowed")
        if -1 in shape:
            rest = math.prod(s for s in shape if s != -1)
            shape[shape.index(-1)] = x.numel // rest if rest else 0
        if math.prod(shape) != x.numel:
            raise GraphError(f"reshape {list(x.shape)} -> {shape}: element count differs")
        src = x if x.is_contiguous() else self.copy(x)
        return self._view(src, shape, contiguous_strides(shape), src.offset)

    def flatten(self, x: Value, start: int = 0, end: int = -1) -> Value:
        s, e = _dim(start, x.ndim), _dim(end, x.ndim)
        return self.reshape(x, list(x.shape[:s]) + [math.prod(x.shape[s:e + 1])] + list(x.shape[e + 1:]))

    def permute(self, x: Value, dims: Sequence[int]) -> Value:
        ds = [_dim(d, x.ndim) for d in dims]
        if sorted(ds) != list(range(x.ndim)):
            raise GraphError(f"permute {list(dims)}")
        return self._view(x, [x.shape[d] for d in ds], [x.strides[d] for d in ds], x.offset)

    def transpose(self, x: Value, d0: int, d1: int) -> Value:
        ds = list(range(x.ndim))
        a, b = _dim(d0, x.ndim), _dim(d1, x.ndim)
        ds[a], ds[b] = ds[b], ds[a]
        return self.permute(x, ds)

    def slice(self, x: Value, dim: int, start: int, end: int, step: int = 1) -> Value:
        d = _dim(dim, x.ndim)
        n = x.shape[d]
        start, end = max(0, min(n, start + n if start < 0 else start)), max(0, min(n, end + n if end < 0 else end))
        if step < 1:
            raise GraphError("step ≥ 1")
        size = max(0, -(-(end - start) // step))
        shape, strides = list(x.shape), list(x.strides)
        shape[d], strides[d] = size, x.strides[d] * step
        return self._view(x, shape, strides, x.offset + start * x.strides[d])

    def unsqueeze(self, x: Value, dim: int) -> Value:
        d = dim % (x.ndim + 1)
        return self._view(x, x.shape[:d] + (1,) + x.shape[d:], x.strides[:d] + (0,) + x.strides[d:], x.offset)

    def squeeze(self, x: Value, dim: int) -> Value:
        d = _dim(dim, x.ndim)
        if x.shape[d] != 1:
            return x
        return self._view(x, x.shape[:d] + x.shape[d + 1:], x.strides[:d] + x.strides[d + 1:], x.offset)

    def expand(self, x: Value, shape: Sequence[int]) -> Value:
        shape = tuple(shape)
        if len(shape) < x.ndim:
            raise GraphError("expand cannot reduce the number of dims")
        lead = len(shape) - x.ndim
        strides = [0] * lead
        for i, (s, xs) in enumerate(zip(shape[lead:], x.shape)):
            if xs == s:
                strides.append(x.strides[i])
            elif xs == 1:
                strides.append(0)
            else:
                raise GraphError(f"expand {list(x.shape)} -> {list(shape)}")
        return self._view(x, shape, strides, x.offset)

    # ---- ops ----------------------------------------------------------------------------------------------------

    def contiguous(self, x: Value) -> Value:
        return x if x.is_contiguous() else self.copy(x)

    def copy(self, x: Value) -> Value:
        """Contiguous copy. Accepts f32 and i64 (two 32-bit words)."""
        if x.dtype not in ("f32", "i64"):
            raise GraphError(f"{x.name}: copy supports f32 and i64 only")
        return self._node("copy", [x], [x.shape], [x.dtype])[0]

    def unary(self, fn: str, x: Value, **attrs: float) -> Value:
        if fn not in UNARY:
            raise GraphError(f"unary {fn}")
        _f32(x)
        return self._node("unary", [x], [x.shape], ["f32"], fn=fn, **attrs)[0]

    def relu(self, x: Value) -> Value:
        return self.unary("relu", x)

    def hardtanh(self, x: Value, lo: float = -1.0, hi: float = 1.0) -> Value:
        return self.unary("hardtanh", x, lo=float(lo), hi=float(hi))

    def binary(self, fn: str, a: Value, b: Value, alpha: float = 1.0) -> Value:
        if fn not in BINARY:
            raise GraphError(f"binary {fn}")
        if a.dtype == b.dtype == "i64" and fn in ("add", "sub") and alpha == 1.0:      # positions, cache lengths
            return self._node("binary", [a, b], [broadcast_shapes(a.shape, b.shape)], ["i64"], fn=fn, alpha=1.0)[0]
        _f32(a, b)
        return self._node("binary", [a, b], [broadcast_shapes(a.shape, b.shape)], ["f32"], fn=fn,
                          alpha=float(alpha))[0]

    def add(self, a: Value, b: Value, alpha: float = 1.0) -> Value:
        return self.binary("add", a, b, alpha)

    def mul(self, a: Value, b: Value) -> Value:
        return self.binary("mul", a, b)

    def conv2d(self, x: Value, w: Value, b: Value | None = None, stride: int = 1, pad: int = 0,
               groups: int = 1) -> Value:
        _f32(x, w, *([b] if b is not None else []))
        if x.ndim != 4 or w.ndim != 4:
            raise GraphError("conv2d: expects NCHW input and [cout, cin/groups, kh, kw] weight")
        n, c, h, wd = x.shape
        cout, cin_g, kh, kw = w.shape
        if c % groups or cout % groups or cin_g != c // groups:
            raise GraphError(f"conv2d: channels {c}, weight {list(w.shape)}, groups {groups}")
        if b is not None and b.shape != (cout,):
            raise GraphError("conv2d: bias [cout]")
        ho, wo = (h + 2 * pad - kh) // stride + 1, (wd + 2 * pad - kw) // stride + 1
        if ho <= 0 or wo <= 0:
            raise GraphError("conv2d: output size 0")
        x, w = self.contiguous(x), self.contiguous(w)
        b = self.contiguous(b) if b is not None else None
        return self._node("conv2d", [x, w, b], [(n, cout, ho, wo)], ["f32"], stride=stride, pad=pad,
                          groups=groups, quant=None, **NO_CLAMP)[0]

    def batchnorm(self, x: Value, gamma: Value, beta: Value, mean: Value, var: Value, eps: float) -> Value:
        """Inference batch norm (channels = dim 1)."""
        _f32(x, gamma, beta, mean, var)
        if x.ndim < 2 or any(t.shape != (x.shape[1],) for t in (gamma, beta, mean, var)):
            raise GraphError("batchnorm: expects channel dim 1 and [C] parameters")
        return self._node("batchnorm", [x, gamma, beta, mean, var], [x.shape], ["f32"], eps=float(eps))[0]

    def matmul(self, a: Value, b: Value, bias: Value | None = None, alpha: float = 1.0, beta: float = 1.0) -> Value:
        """2-D C = alpha·(A @ B) + beta·bias. bias is broadcast to [M, N]."""
        _f32(a, b, *([bias] if bias is not None else []))
        if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
            raise GraphError(f"matmul {list(a.shape)} @ {list(b.shape)}")
        m, n = a.shape[0], b.shape[1]
        if bias is not None:
            bias = self.expand(bias, (m, n))
        return self._node("matmul", [a, b, bias], [(m, n)], ["f32"], alpha=float(alpha), beta=float(beta))[0]

    def linear(self, x: Value, w: Value, b: Value | None = None) -> Value:
        """x [..., in] @ w[out, in]ᵀ + b. Leading dims are flattened into rows."""
        lead = x.shape[:-1]
        y = self.matmul(self.reshape(x, (-1, x.shape[-1])), self.transpose(w, 0, 1), b)
        return self.reshape(y, lead + (w.shape[0],))

    # ---- int8 (quantize). Weights [M16, K16] int8 (padding rows/cols 0), per-channel scale = s_x·s_w, bias [cout] ----
    # Activations are asymmetric: q = clamp(round(x·inv_sx) + zp, -128, 127). The caller folds the zero point into bias.

    def qpack(self, w: Value) -> Value:
        """int8 weight [M16, K16] → int32 panel (prepare node: weight-only input, so it runs once at record time)."""
        if w.dtype != "i8" or w.ndim != 2 or w.shape[0] % 16 or w.shape[1] % 16:
            raise GraphError("qpack: int8 [M16, K16]")
        w = self.contiguous(w)
        return self._node("qpack", [w], [(w.shape[0] * w.shape[1] + QPACK_PAD,)], ["f32"], m16=w.shape[0],
                          k16=w.shape[1])[0]

    def qsb(self, scale: Value, bias: Value, m: int) -> Value:
        """Epilogue table [M16, 2] = interleaved (scale[o], bias[o]) (prepare node: weight-only input, runs once at
        record time)."""
        _f32(scale, bias)
        if scale.shape != (m,) or bias.shape != (m,):
            raise GraphError(f"int8 epilogue: scale, bias [{m}]")
        return self._node("qsb", [self.contiguous(scale), self.contiguous(bias)], [(-(-m // 16) * 16, 2)], ["f32"],
                          m=m)[0]

    def qconv2d(self, x: Value, w: Value, scale: Value, bias: Value, inv_sx: float, zp: int, cout: int, kh: int,
                kw: int, stride: int = 1, pad: int = 0) -> Value:
        """groups = 1 int8 convolution. w is int8 [M16, K16] (K = cin·kh·kw), result fp32 = itof(acc)·scale + bias.
        lo/hi in attrs (default ∓inf) are where fuse_clamp folds in a following ReLU/ReLU6. pre is set by fuse_quant:
        the input is then the int8 [N, K16, N32] already quantized by the preceding depthwise. When fuse_add attaches a
        contiguous fp32 residual of the output's shape as a fourth input, the result is itof(acc)·scale + bias +
        residual (clamped after that)."""
        _f32(x)
        _zp(zp)
        if x.ndim != 4 or w.shape != (-(-cout // 16) * 16, -(-x.shape[1] * kh * kw // 16) * 16):
            raise GraphError(f"qconv2d: input {list(x.shape)}, weight {list(w.shape)}, cout {cout}, {kh}x{kw}")
        n, _, h, wd = x.shape
        ho, wo = (h + 2 * pad - kh) // stride + 1, (wd + 2 * pad - kw) // stride + 1
        if ho <= 0 or wo <= 0:
            raise GraphError("qconv2d: output size 0")
        return self._node("qconv2d", [self.contiguous(x), self.qpack(w), self.qsb(scale, bias, cout)],
                          [(n, cout, ho, wo)], ["f32"], inv_sx=float(inv_sx), zp=int(zp), cout=cout, kh=kh, kw=kw, stride=stride,
                          pad=pad, pre=False, **NO_CLAMP)[0]

    def qlinear(self, x: Value, w: Value, scale: Value, bias: Value, inv_sx: float, zp: int,
                out_features: int) -> Value:
        """x [..., k] → [..., out] int8 linear. w is int8 [M16, K16]."""
        _f32(x)
        _zp(zp)
        k = x.shape[-1]
        if w.shape != (-(-out_features // 16) * 16, -(-k // 16) * 16):
            raise GraphError(f"qlinear: input {list(x.shape)}, weight {list(w.shape)}, out {out_features}")
        sb = self.qsb(scale, bias, out_features)
        lead = x.shape[:-1]
        y = self._node("qlinear", [self.reshape(x, (-1, k)), self.qpack(w), sb], [(math.prod(lead), out_features)],
                       ["f32"], inv_sx=float(inv_sx), zp=int(zp), m=out_features, **NO_CLAMP)[0]
        return self.reshape(y, lead + (out_features,))

    def dequant_weight(self, w: Value, scale: Value) -> Value:
        """int8 weight [rows, ...] → fp32 = w·scale[row] (weight-only int8, depthwise; prepare node: weights only)."""
        if w.dtype != "i8" or w.ndim < 1:
            raise GraphError("dequant_weight: expects int8 weight")
        _f32(scale)
        if scale.shape != (w.shape[0],):
            raise GraphError("dequant_weight: scale [rows]")
        return self._node("dequant_weight", [self.contiguous(w), self.contiguous(scale)], [w.shape], ["f32"])[0]

    def wo_linear(self, x: Value, wp: Value, scale: Value, bias: Value | None, n: int) -> Value:
        """Weight-only int8 linear: x [..., K] f32, wp is the GEMV-packed int8 weight (kernels/gemv.pack_wo), scale and
        bias [n]."""
        _f32(x, scale, *([bias] if bias is not None else []))
        k = x.shape[-1]
        if wp.dtype != "i8" or wp.ndim != 1 or scale.shape != (n,) or (bias is not None and bias.shape != (n,)):
            raise GraphError(f"wo_linear: wp {wp.dtype}{list(wp.shape)}, scale {list(scale.shape)}, n {n}")
        x2 = self.contiguous(self.reshape(x, (-1, k)))
        y = self._node("wo_linear", [x2, wp, scale, bias], [(x2.shape[0], n)], ["f32"], n=n)[0]
        return self.reshape(y, x.shape[:-1] + (n,))

    def maxpool2d(self, x: Value, k: int, stride: int | None = None, pad: int = 0, ceil: bool = False) -> Value:
        _f32(x)
        if x.ndim != 4:
            raise GraphError("maxpool2d: NCHW")
        s = stride or k
        n, c, h, w = x.shape
        ho, wo = _pool_size(h, k, s, pad, ceil), _pool_size(w, k, s, pad, ceil)
        if ho <= 0 or wo <= 0:
            raise GraphError("maxpool2d: output size 0")
        return self._node("maxpool2d", [self.contiguous(x)], [(n, c, ho, wo)], ["f32"], k=k, stride=s, pad=pad,
                          ceil=ceil)[0]

    def mean(self, x: Value, dims: Sequence[int], keepdim: bool = False) -> Value:
        _f32(x)
        ds = sorted({_dim(d, x.ndim) for d in dims})
        if ds != list(range(x.ndim - len(ds), x.ndim)):
            raise GraphError("mean: reduces trailing dims only")
        shape = [1 if i in ds else s for i, s in enumerate(x.shape)] if keepdim else \
            [s for i, s in enumerate(x.shape) if i not in ds]
        return self._node("mean", [self.contiguous(x)], [tuple(shape)], ["f32"], dims=tuple(ds))[0]

    def argmax(self, x: Value, dim: int, keepdim: bool = False) -> Value:
        _f32(x)
        d = _dim(dim, x.ndim)
        if d != x.ndim - 1:
            raise GraphError("argmax: last dim only")
        shape = list(x.shape[:-1]) + ([1] if keepdim else [])
        return self._node("argmax", [self.contiguous(x)], [tuple(shape)], ["i64"], dim=d)[0]

    def upsample(self, x: Value, sh: int, sw: int) -> Value:
        """Nearest integer-factor upsample [N, C, H, W] → [N, C, H·sh, W·sw]. The input is taken as a view."""
        _f32(x)
        if x.ndim != 4 or sh < 1 or sw < 1:
            raise GraphError("upsample: NCHW, integer factors")
        n, c, h, w = x.shape
        return self._node("upsample", [x], [(n, c, h * sh, w * sw)], ["f32"], sh=sh, sw=sw)[0]

    def bmm(self, a: Value, b: Value) -> Value:
        """Batched matmul [B, M, K] @ [B, K, N]. Inputs are taken as views (transposed, etc.)."""
        _f32(a, b)
        if a.ndim != 3 or b.ndim != 3 or a.shape[0] != b.shape[0] or a.shape[2] != b.shape[1]:
            raise GraphError(f"bmm {list(a.shape)} @ {list(b.shape)}")
        return self._node("bmm", [a, b], [(a.shape[0], a.shape[1], b.shape[2])], ["f32"])[0]

    def softmax(self, x: Value, dim: int) -> Value:
        """Softmax over the last dim. The input is taken as a view (the kernel plan copies it into the contiguous output
        first)."""
        _f32(x)
        if x.ndim == 0 or _dim(dim, x.ndim) != x.ndim - 1:
            raise GraphError("softmax: last dim only")
        return self._node("softmax", [x], [x.shape], ["f32"])[0]

    def cat(self, xs: Sequence[Value], dim: int) -> Value:
        xs = [x for x in xs if x.numel]
        if not xs:
            raise GraphError("empty cat")
        _f32(*xs)
        d = _dim(dim, xs[0].ndim)
        for x in xs:
            if x.ndim != xs[0].ndim or any(a != b for i, (a, b) in enumerate(zip(x.shape, xs[0].shape)) if i != d):
                raise GraphError("cat: shape mismatch")
        shape = list(xs[0].shape)
        shape[d] = sum(x.shape[d] for x in xs)
        return self._node("cat", list(xs), [tuple(shape)], ["f32"], dim=d)[0]

    # ---- LLM ----------------------------------------------------------------------------------------------------

    def fill(self, shape: Sequence[int], value: float) -> Value:
        """New f32 tensor filled with one value (zeros, etc.)."""
        return self._node("fill", [], [tuple(shape)], ["f32"], value=float(value))[0]

    def cast(self, x: Value, dtype: str) -> Value:
        """int64 → f32 (position ids used for rotary position encoding). No other conversions are accepted."""
        if (x.dtype, dtype) != ("i64", "f32"):
            raise GraphError(f"cast {x.dtype} -> {dtype}")
        return self._node("cast", [x], [x.shape], ["f32"])[0]

    def embedding(self, w: Value, idx: Value) -> Value:
        """out[..., :] = w[idx[...], :]. w is contiguous f32 [V, D], idx is int64."""
        _f32(w)
        if w.ndim != 2 or idx.dtype != "i64":
            raise GraphError("embedding: expects an f32 [V, D] table and int64 indices")
        return self._node("embedding", [self.contiguous(w), self._contiguous_any(idx)], [idx.shape + (w.shape[1],)],
                          ["f32"])[0]

    def index_copy(self, x: Value, dim: int, idx: Value, src: Value) -> Value:
        """New tensor: a copy of x with row i of src written to row idx[i] along dim (KV cache update)."""
        _f32(x, src)
        d = _dim(dim, x.ndim)
        if idx.dtype != "i64" or idx.ndim != 1 or src.ndim != x.ndim or src.shape[d] != idx.shape[0] or \
                any(a != b for i, (a, b) in enumerate(zip(src.shape, x.shape)) if i != d):
            raise GraphError(f"index_copy: x {list(x.shape)}, dim {dim}, idx {list(idx.shape)}, src {list(src.shape)}")
        return self._node("index_copy", [self.contiguous(x), self._contiguous_any(idx), src], [x.shape], ["f32"],
                          dim=d)[0]

    def sdpa(self, q: Value, k: Value, v: Value, mask: Value | None, scale: float | None, causal: bool) -> Value:
        """scaled_dot_product_attention [B, Hq, S, D] (GQA included). mask is an f32 additive mask broadcast to
        [B, Hq, S, T], or b8 (True means visible)."""
        _f32(q, k, v)
        if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
            raise GraphError("sdpa: expects 4-D inputs")
        if mask is not None:
            if mask.dtype not in ("f32", "b8"):
                raise GraphError(f"sdpa mask {mask.dtype}")
            mask = self.expand(mask, q.shape[:3] + (k.shape[2],))
        return self._node("sdpa", [q, k, v, mask], [q.shape[:3] + (v.shape[3],)], ["f32"],
                          scale=None if scale is None else float(scale), causal=bool(causal))[0]

    def rmsnorm(self, x: Value, w: Value, eps: float) -> Value:
        """w · x · rsqrt(mean(x², last dim) + eps). passes.fuse_rmsnorm replaces the torch pattern
        (square, mean, add, rsqrt, mul, mul) with this single node."""
        _f32(x, w)
        if x.ndim == 0 or w.shape != (x.shape[-1],):
            raise GraphError(f"rmsnorm: x {list(x.shape)}, w {list(w.shape)}")
        return self._node("rmsnorm", [x, self.contiguous(w)], [x.shape], ["f32"], eps=float(eps))[0]

    def rope(self, x: Value, cos: Value, sin: Value) -> Value:
        """Rotary position encoding x·cos + rotate_half(x)·sin (rotate_half = last dim [-second half, first half]).
        cos and sin broadcast to x. passes.fuse_rope replaces the torch pattern (mul, neg, cat, mul, add) with this
        single node."""
        _f32(x, cos, sin)
        if x.ndim == 0 or x.shape[-1] % 2 or broadcast_shapes(x.shape, cos.shape, sin.shape) != x.shape:
            raise GraphError(f"rope: x {list(x.shape)}, cos {list(cos.shape)}, sin {list(sin.shape)}")
        return self._node("rope", [x, cos, sin], [x.shape], ["f32"])[0]

    def assign(self, dst: Value, src: Value) -> Value:
        """Writes src into graph input dst (whole and contiguous) (aot's in-place input update copy_)."""
        if dst.storage.kind != "input" or not dst.is_contiguous() or dst.offset or \
                dst.numel * dst.itemsize != dst.storage.nbytes:
            raise GraphError(f"assign: {dst.name} must be a whole contiguous graph input (not a slot, param or view)")
        if src.shape != dst.shape or src.dtype != dst.dtype or dst.dtype not in ("f32", "i64"):
            raise GraphError(f"assign: {src.dtype}{list(src.shape)} -> {dst.dtype}{list(dst.shape)}")
        self.nodes.append(Node("assign", [src], [dst]))
        return dst

    def _contiguous_any(self, x: Value) -> Value:
        if x.is_contiguous():
            return x
        if x.dtype != "f32":
            raise GraphError(f"{x.name}: non-contiguous {x.dtype}")
        return self.copy(x)

    # ---- queries ------------------------------------------------------------------------------------------------

    def producers(self) -> dict[Storage, Node]:
        return {o.storage: n for n in self.nodes for o in n.outputs}

    def users(self) -> dict[Storage, list[Node]]:
        out: dict[Storage, list[Node]] = {}
        for n in self.nodes:
            for v in n.inputs:
                if v is not None and n not in out.setdefault(v.storage, []):
                    out[v.storage].append(n)
        return out


def _f32(*xs: Value) -> None:
    for x in xs:
        if x.dtype != "f32":
            raise GraphError(f"{x.name}: f32 only")


def _zp(zp: int) -> None:
    if isinstance(zp, bool) or not isinstance(zp, int) or not -128 <= zp <= 127:
        raise GraphError(f"int8 activation zero point {zp!r}: must be an integer in -128..127")
