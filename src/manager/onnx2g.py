"""ONNX → G graph (HTTP side path). ONNX operators are translated to the same kernels.

The translation table (TABLE) is the 11 opset 20 operators used by the 3 validation CNNs. Operators not in the table,
operators outside the default domain, and unsupported attribute combinations (asymmetric padding, dilation, etc.) are
collected by unsupported() as `op` or `op(reason)` (registration 422).

build(G, model, arrays, precision, quant, mode):
- precision fp32: as is. fp16: conv and Gemm weights rounded to fp16, computed in fp32.
  int8: per quant (per-layer kind, s_x, zp, set by calib.py), groups=1 conv → qconv2d, Gemm → qlinear, other convs →
  int8 weights (dequant_weight) + fp32 conv, layers promoted to fp16 → fp16-rounded weights.
- mode "run": model outputs only. "taps": fp32 graph + inputs of target layers (int8 compute forms) as extra outputs
  (calibration pass 1). "sqnr": fp32 graph + both the fp32 and the int8 output of each target layer from the same
  input as extra outputs (calibration pass 2).
Weights are G params; their values live in Built.params (name → numpy array). A layer is named after its node's first
output.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any

import numpy as np

from .onnxpb import FLOAT, Model, Node, OnnxError

TABLE = ("Conv", "Clip", "Relu", "Add", "MaxPool", "ReduceMean", "Reshape", "Gemm", "Concat", "Transpose", "Split")
LIMIT = 127.0


class ConvertError(ValueError):
    """Operator is in the translation table but the graph cannot be built (conversion_error)."""


@dataclass
class Spec:
    name: str
    shape: tuple[int, ...]
    dtype: str = "float32"

    def view(self) -> dict[str, Any]:
        return {"name": self.name, "shape": list(self.shape), "dtype": self.dtype}


@dataclass
class Layer:
    name: str
    kind: str                       # "conv" (int8 compute), "wconv" (int8 weights), "linear" (int8 compute)


@dataclass
class Built:
    graph: Any
    params: dict[str, np.ndarray]
    inputs: list[Spec]
    outputs: list[Spec]
    in_values: list[Any]
    out_values: list[Any]           # model outputs
    layers: list[Layer] = field(default_factory=list)
    taps: dict[str, list[Any]] = field(default_factory=dict)   # layer → [input] or [fp32 output, int8 output]


# ---- support checks ----------------------------------------------------------------------------------------------

def _ints(a: Any, n: int | None = None) -> list[int]:
    if not isinstance(a, list) or not all(isinstance(v, int) for v in a) or (n is not None and len(a) != n):
        raise ValueError
    return a


def _conv_like(n: Node, pool: bool) -> str | None:
    a = n.attrs
    if a.get("auto_pad", "NOTSET") not in ("NOTSET", ""):
        return "auto_pad"
    try:
        k = _ints(a["kernel_shape"], 2) if "kernel_shape" in a else None
        if pool and k is None:
            return "kernel_shape"
        if k is not None and pool and k[0] != k[1]:
            return "kernel_shape"
        s = _ints(a.get("strides", [1, 1]), 2)
        p = _ints(a.get("pads", [0, 0, 0, 0]), 4)
        d = _ints(a.get("dilations", [1, 1]), 2)
    except (ValueError, KeyError):
        return "attribute format"
    if s[0] != s[1]:
        return "strides"
    if len(set(p)) != 1:
        return "pads"
    if d != [1, 1]:
        return "dilations"
    if pool and (a.get("storage_order", 0) != 0 or len(n.outputs) > 1):
        return "Indices"
    return None


def _reason(n: Node) -> str | None:
    """The reason, if the attribute combination is not supported."""
    a = n.attrs
    if n.op_type == "Conv":
        return _conv_like(n, False)
    if n.op_type == "MaxPool":
        return _conv_like(n, True)
    if n.op_type == "Gemm" and a.get("transA", 0):
        return "transA"
    if n.op_type == "ReduceMean" and a.get("noop_with_empty_axes", 0):
        return "noop_with_empty_axes"
    return None


def unsupported(model: Model) -> list[str]:
    """Unsupported operators (`name` or `name(reason)`), sorted, without duplicates."""
    bad = set()
    for n in model.graph.nodes:
        if n.domain not in ("", "ai.onnx") or n.op_type not in TABLE:
            bad.add(n.op_type if n.domain in ("", "ai.onnx") else f"{n.domain}::{n.op_type}")
            continue
        r = _reason(n)
        if r is not None:
            bad.add(f"{n.op_type}({r})")
    return sorted(bad)


def check_io(model: Model) -> tuple[list[Spec], list[str]]:
    """Model inputs (graph inputs that are not initializers) must be float32 with fixed shapes. (input specs, output
    names)."""
    g = model.graph
    ins = []
    for vi in g.inputs:
        if vi.name in g.initializers:
            continue
        if vi.elem_type != FLOAT:
            raise ConvertError(f"input {vi.name}: only float32 is accepted (elem type {vi.elem_type})")
        if vi.shape is None or not all(isinstance(d, int) and d > 0 for d in vi.shape):
            raise ConvertError(f"input {vi.name}: shape must be fixed ({vi.shape})")
        ins.append(Spec(vi.name, tuple(vi.shape)))          # type: ignore[arg-type]
    if not ins:
        raise ConvertError("model has no inputs")
    if not g.outputs:
        raise ConvertError("model has no outputs")
    return ins, [o.name for o in g.outputs]


def layers(model: Model) -> list[Layer]:
    """int8 target layers (in graph order)."""
    out = []
    for n in model.graph.nodes:
        if n.op_type == "Conv":
            out.append(Layer(n.outputs[0], "conv" if int(n.attrs.get("group", 1)) == 1 else "wconv"))
        elif n.op_type == "Gemm":
            out.append(Layer(n.outputs[0], "linear"))
    return out


# ---- weight quantization (same formula as the driver _quant._weight_q) -------------------------------------------

def weight_q(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric int8 per output channel (dim 0). (int8 weights in the original shape, fp32 scales [cout])."""
    w2 = w.reshape(w.shape[0], -1).astype(np.float32)
    s = (np.abs(w2).max(axis=1) / np.float32(LIMIT)).astype(np.float32)
    s = np.where(s > 0, s, np.float32(1)).astype(np.float32)
    q = np.clip(np.round(w2 / s[:, None]), -LIMIT, LIMIT).astype(np.int8)
    return q.reshape(w.shape), s


def fold_zero_point(bias: np.ndarray, scale: np.ndarray, q2: np.ndarray, zp: int) -> np.ndarray:
    """bias[o] - scale[o]·zp·Σ_k q2[o, k] (float64 math, fp32 result). Same as the driver fold_zero_point."""
    wsum = q2.astype(np.int64).sum(axis=1).astype(np.float64)
    return (bias.astype(np.float64) - scale.astype(np.float64) * zp * wsum).astype(np.float32)


def _pad16(q2: np.ndarray) -> np.ndarray:
    m, k = q2.shape
    out = np.zeros((-(-m // 16) * 16, -(-k // 16) * 16), dtype=np.int8)
    out[:m, :k] = q2
    return out


# ---- building --------------------------------------------------------------------------------------------------

class _Builder:
    def __init__(self, G: ModuleType, model: Model, arrays: Callable[[str], np.ndarray], precision: str,
                 quant: dict[str, dict[str, Any]] | None, mode: str) -> None:
        self.G, self.model, self.arrays = G, model, arrays
        self.precision, self.quant, self.mode = precision, quant or {}, mode
        self.g = G.Graph()
        self.params: dict[str, np.ndarray] = {}
        self.env: dict[str, Any] = {}               # ONNX value name → G Value
        self.layers: list[Layer] = []
        self.taps: dict[str, list[Any]] = {}

    # constants and weights
    def const(self, name: str) -> np.ndarray:
        if name not in self.model.graph.initializers:
            raise ConvertError(f"{name}: must be a constant (initializer)")
        return self.arrays(name)

    def param(self, name: str, a: np.ndarray) -> Any:
        dt = {np.dtype(np.float32): "f32", np.dtype(np.int8): "i8"}[a.dtype]
        key = f"p{len(self.params)}:{name}"
        v = self.g.param(key, a.shape, dt)
        self.params[key] = np.asarray(a, order="C")
        return v

    def value(self, name: str) -> Any:
        if name in self.env:
            return self.env[name]
        if name in self.model.graph.initializers:
            a = self.arrays(name)
            if a.dtype != np.float32:
                raise ConvertError(f"{name}: constants used in compute must be float32 ({a.dtype})")
            v = self.param(name, a)
            self.env[name] = v
            return v
        raise ConvertError(f"value {name} used before it is defined")

    def weight(self, w: np.ndarray, kind: str, layer: str) -> np.ndarray:
        if self.precision == "fp16" or (self.precision == "int8" and self.quant.get(layer, {}).get("kind") == "fp16"):
            return w.astype(np.float16).astype(np.float32)
        return w

    # layers
    def conv(self, n: Node, x: Any) -> Any:
        a = n.attrs
        w = self.const(n.inputs[1]).astype(np.float32, copy=False)
        b = self.const(n.inputs[2]).astype(np.float32, copy=False) if len(n.inputs) > 2 and n.inputs[2] else None
        groups = int(a.get("group", 1))
        stride, pad = int(a.get("strides", [1, 1])[0]), int(a.get("pads", [0, 0, 0, 0])[0])
        layer = n.outputs[0]
        kind = "conv" if groups == 1 else "wconv"
        self.layers.append(Layer(layer, kind))
        x = self.g.contiguous(x)

        def fp32(wt: np.ndarray) -> Any:
            return self.g.conv2d(x, self.param(layer + ".w", wt), self.param(layer + ".b", b) if b is not None else None,
                                 stride, pad, groups)

        def int8() -> Any:
            if kind == "wconv":
                q, s = weight_q(w)
                wf = self.g.dequant_weight(self.param(layer + ".wq", q), self.param(layer + ".ws", s))
                return self.g.conv2d(x, wf, self.param(layer + ".b", b) if b is not None else None, stride, pad,
                                     groups)
            s_x, zp = self._qp(layer)
            q, s_w = weight_q(w)
            cout, _, kh, kw = w.shape
            scale = (s_w * np.float32(s_x)).astype(np.float32)
            bias = fold_zero_point(b if b is not None else np.zeros(cout, np.float32), scale, q.reshape(cout, -1), zp)
            inv = float(np.float32(1.0 / s_x))
            return self.g.qconv2d(x, self.param(layer + ".wq", _pad16(q.reshape(cout, -1))),
                                  self.param(layer + ".scale", scale), self.param(layer + ".bias", bias), inv, zp,
                                  cout, kh, kw, stride, pad)

        return self._layer(layer, kind, x, lambda: fp32(self.weight(w, kind, layer)), int8, lambda: fp32(w))

    def gemm(self, n: Node, x: Any) -> Any:
        a = n.attrs
        alpha, beta = float(a.get("alpha", 1.0)), float(a.get("beta", 1.0))
        bmat = self.const(n.inputs[1]).astype(np.float32, copy=False)
        if bmat.ndim != 2 or x.ndim != 2:
            raise ConvertError(f"Gemm {n.outputs[0]}: 2-D only")
        w = bmat if a.get("transB", 0) else bmat.T                  # [N, K]
        w = np.ascontiguousarray(w * np.float32(alpha) if alpha != 1.0 else w, dtype=np.float32)
        nout = w.shape[0]
        c = None
        if len(n.inputs) > 2 and n.inputs[2]:
            c = self.const(n.inputs[2]).astype(np.float32, copy=False)
            if c.size != nout or (c.ndim == 2 and c.shape[0] != 1):
                raise ConvertError(f"Gemm {n.outputs[0]}: C must be [N] or [1, N]")
            c = np.ascontiguousarray(c.reshape(nout) * np.float32(beta), dtype=np.float32)
        layer = n.outputs[0]
        self.layers.append(Layer(layer, "linear"))
        x = self.g.contiguous(x)

        def fp32(wt: np.ndarray) -> Any:
            return self.g.linear(x, self.param(layer + ".w", wt), self.param(layer + ".b", c) if c is not None else None)

        def int8() -> Any:
            s_x, zp = self._qp(layer)
            q, s_w = weight_q(w)
            scale = (s_w * np.float32(s_x)).astype(np.float32)
            bias = fold_zero_point(c if c is not None else np.zeros(nout, np.float32), scale, q, zp)
            return self.g.qlinear(x, self.param(layer + ".wq", _pad16(q)), self.param(layer + ".scale", scale),
                                  self.param(layer + ".bias", bias), float(np.float32(1.0 / s_x)), zp, nout)

        return self._layer(layer, "linear", x, lambda: fp32(self.weight(w, "linear", layer)), int8, lambda: fp32(w))

    def _qp(self, layer: str) -> tuple[float, int]:
        q = self.quant.get(layer, {})
        s, zp = q.get("s_x"), q.get("zp")
        if not isinstance(s, (int, float)) or not s > 0 or not math.isfinite(s):
            raise ConvertError(f"layer {layer}: missing activation scale")
        if isinstance(zp, bool) or not isinstance(zp, int) or not -128 <= zp <= 127:
            raise ConvertError(f"layer {layer}: missing activation zero point (re-register old scale tables)")
        return float(s), zp

    def _layer(self, layer: str, kind: str, x: Any, plain: Callable[[], Any], int8: Callable[[], Any],
               exact: Callable[[], Any]) -> Any:
        if self.mode == "taps":
            if kind != "wconv":
                self.taps[layer] = [x]
            return exact()
        if self.mode == "sqnr":
            y = exact()
            self.taps[layer] = [y, int8()]
            return y
        if self.precision == "int8" and self.quant.get(layer, {}).get("kind") in ("int8", "int8_weight"):
            return int8()
        return plain()

    # nodes
    def node(self, n: Node) -> None:
        g, op, a = self.g, n.op_type, n.attrs
        ins = n.inputs
        if op == "Conv":
            out = [self.conv(n, self.value(ins[0]))]
        elif op == "Gemm":
            out = [self.gemm(n, self.value(ins[0]))]
        elif op == "Relu":
            out = [g.relu(self.value(ins[0]))]
        elif op == "Clip":
            lo, hi = a.get("min", -math.inf), a.get("max", math.inf)
            if len(ins) > 1 and ins[1]:
                lo = float(self.const(ins[1]).reshape(-1)[0])
            if len(ins) > 2 and ins[2]:
                hi = float(self.const(ins[2]).reshape(-1)[0])
            out = [g.hardtanh(self.value(ins[0]), float(lo), float(hi))]
        elif op == "Add":
            out = [g.add(self.value(ins[0]), self.value(ins[1]))]
        elif op == "MaxPool":
            k = int(a["kernel_shape"][0])
            out = [g.maxpool2d(self.value(ins[0]), k, int(a.get("strides", [1, 1])[0]),
                               int(a.get("pads", [0, 0, 0, 0])[0]), bool(a.get("ceil_mode", 0)))]
        elif op == "ReduceMean":
            x = self.value(ins[0])
            axes = a.get("axes")
            if len(ins) > 1 and ins[1]:
                axes = [int(v) for v in self.const(ins[1]).reshape(-1)]
            if not axes:
                axes = list(range(x.ndim))
            out = [g.mean(x, axes, bool(a.get("keepdims", 1)))]
        elif op == "Reshape":
            x = self.value(ins[0])
            shape = [int(v) for v in self.const(ins[1]).reshape(-1)]
            if not a.get("allowzero", 0):
                shape = [x.shape[i] if s == 0 and i < x.ndim else s for i, s in enumerate(shape)]
            out = [g.reshape(x, shape)]
        elif op == "Concat":
            out = [g.cat([self.value(i) for i in ins], int(a["axis"]))]
        elif op == "Transpose":
            x = self.value(ins[0])
            perm = a.get("perm") or list(range(x.ndim))[::-1]
            out = [g.permute(x, perm)]
        elif op == "Split":
            x = self.value(ins[0])
            axis = int(a.get("axis", 0)) % x.ndim
            dim = x.shape[axis]
            if len(ins) > 1 and ins[1]:
                sizes = [int(v) for v in self.const(ins[1]).reshape(-1)]
            elif "split" in a:
                sizes = [int(v) for v in a["split"]]
            else:
                parts = int(a.get("num_outputs", len(n.outputs)))
                step = -(-dim // parts)
                sizes = [min(step, dim - i * step) for i in range(parts)]
            if len(sizes) != len(n.outputs) or sum(sizes) != dim or min(sizes) < 0:
                raise ConvertError(f"Split {n.outputs[0]}: pieces {sizes}, dim {dim}")
            out, at = [], 0
            for s in sizes:
                out.append(g.slice(x, axis, at, at + s))
                at += s
        else:                                       # unsupported() filters these out first
            raise ConvertError(f"operator {op} is not in the translation table")
        if len(out) != len(n.outputs):
            raise ConvertError(f"{op} {n.outputs[0]}: {len(n.outputs)} outputs")
        for name, v in zip(n.outputs, out):
            if name:
                self.env[name] = v


def build(G: ModuleType, model: Model, arrays: Callable[[str], np.ndarray], precision: str = "fp32",
          quant: dict[str, dict[str, Any]] | None = None, mode: str = "run", optimize: bool = True) -> Built:
    if precision not in ("fp32", "fp16", "int8") or mode not in ("run", "taps", "sqnr"):
        raise ValueError(f"precision {precision}, mode {mode}")
    bad = unsupported(model)
    if bad:
        raise ConvertError(f"unsupported operators: {', '.join(bad)}")
    ins, out_names = check_io(model)
    b = _Builder(G, model, arrays, precision, quant, mode)
    in_values = []
    for s in ins:
        v = b.g.input(s.name, s.shape)
        b.env[s.name] = v
        in_values.append(v)
    try:
        for n in model.graph.nodes:
            b.node(n)
    except (G.GraphError, OnnxError, KeyError, IndexError, TypeError) as e:
        raise ConvertError(f"cannot build graph: {type(e).__name__}: {e}") from None
    outs, specs = [], []
    for name in out_names:
        v = b.env.get(name)
        if v is None or v.dtype != "f32":
            raise ConvertError(f"output {name}: not a float32 compute result")
        v = b.g.contiguous(v)
        if v.storage.kind != "temp":                # outputs that pass an input or weight through get a copy
            v = b.g.copy(v)
        outs.append(v)
        specs.append(Spec(name, tuple(v.shape)))
    b.g.output(*outs)
    for layer, vs in b.taps.items():
        vs = [v if v.storage.kind == "temp" and v.is_contiguous() else b.g.copy(v) for v in vs]
        b.taps[layer] = vs
        b.g.output(*vs)
    if optimize:
        G.optimize(b.g)
    return Built(b.g, b.params, ins, specs, in_values, outs, b.layers, b.taps)
