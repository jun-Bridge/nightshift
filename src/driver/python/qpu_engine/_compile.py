"""torch.compile backend `qpu`.

Lowers the graph from dynamo to an aten inference graph with aot_autograd, and on the first call builds:
- FX nodes are converted to G one by one. A node that cannot be converted (no rule, a combination G does not accept,
  kernel binary rejected) ends the segment and runs eagerly (device path: the kernel if one exists, else CPU
  fallback + warning + stats).
- Per G segment: optimize, plan, record (driver `_graph_*`). Prepare jobs run once; the run job list is resubmitted
  as is on every call.
- Parameters and buffers (aot static_input_indices: dynamo marks nn.Module parameters and buffers as static inputs)
  are G params. Their values are frozen at record time (same idea as inductor freezing): batch norm folding, int8
  weight packing and weight unpacking run once in the prepare step. In-place changes to parameters after compile
  are not seen. If an address changes (the module was moved again), the segment is recorded again.
- Other segment inputs are first bound directly to the tensor address. An input whose address changes on a later
  call becomes a G input slot, the segment is recorded once more, and each call after that fills it with a copy kernel.
- Segment outputs are copied into a new qpu tensor on every call (the next call overwrites the arena).
Bound tensors are held by reference, so they are not freed while the recording lives.

Disk cache (`~/.cache/qpu-engine/graphs/`): holds only address-independent results: the segment split, and per
segment the optimized G memory plan + input/output map (FX node names). Recording runs every time, since weight
addresses differ per process.
The key is the aot graph text, input shapes, dtype and stride, the driver version and device identity (full deployed
VERSION), the tuning result hash, the torch version, and a hash of the driver Python sources (so a stale plan is not
used while VERSION stays the same during development). Segment keys add the input slot decisions (inputs whose
address changes, non-contiguous, dtype). On a read or write failure it warns and rebuilds.

Registration: qpu_engine-0.dist-info/entry_points.txt (torch_dynamo_backends group) in the deployed python folder
exposes `backend`. dynamo loads it through the entry point when `torch.compile(backend="qpu")` looks up the name.
Importing torch._dynamo in `import qpu_engine` costs about 3 s more on a Pi 4 (measured), so this route is used.
"""

from __future__ import annotations

import gc
import hashlib
import math
import operator
import os
import pickle
import sys
import time
import warnings
import weakref
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from collections.abc import Callable, Sequence
from typing import Any

import torch

from . import _ops, _tuning
from . import graph as G
from .graph import memory as gmem
from .graph.ir import GraphError

aten = torch.ops.aten
F32, I64 = torch.float32, torch.int64
DTYPE = {F32: "f32", I64: "i64", torch.int8: "i8", torch.bool: "b8"}
qops = torch.ops.qpu_engine                 # quantize ops (defined in _quant)
# The index math aot emits when it expands upsample (float arange → add/mul → int64 → unsqueeze) is an
# input-independent constant. It is computed on the CPU at record time (no G node) and lifted to a G constant
# only when another node uses it.
FOLD_OPS = frozenset({aten.add.Tensor, aten.sub.Tensor, aten.mul.Tensor, aten.div.Tensor, aten._to_copy.default,
                      aten.unsqueeze.default, aten.view.default})
FOLD_MAX = 1 << 16                          # max elements of a folded constant (what fits in the G const area)


def upsample_factor(ih: torch.Tensor, iw: torch.Tensor, h: int, w: int) -> tuple[int, int] | None:
    """(s_h, s_w) if the _unsafe_index row index [Ho, 1] and column index [Wo] are a nearest upsample (i // s)."""
    if ih.dim() != 2 or ih.shape[1] != 1 or iw.dim() != 1 or h <= 0 or w <= 0:
        return None
    ho, wo = ih.shape[0], iw.shape[0]
    if ho % h or wo % w or ho < h or wo < w:
        return None
    sh, sw = ho // h, wo // w
    if torch.equal(ih[:, 0].long(), torch.arange(ho) // sh) and torch.equal(iw.long(), torch.arange(wo) // sw):
        return sh, sw
    return None


class _NoRule(Exception):
    """There is no rule to convert this FX node to G."""


# ---- FX → G -----------------------------------------------------------------------------------------------------

def _pair(v: Any) -> int:
    v = list(v) if isinstance(v, (list, tuple)) else [v]
    if len(v) not in (1, 2) or len(set(v)) != 1:
        raise _NoRule("stride/padding differs per axis")
    return int(v[0])


def _num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


class _Builder:
    """Converts FX nodes to G nodes one at a time. Value table: FX node → G Value (or a tuple of them)."""

    def __init__(self, static: frozenset[torch.fx.Node] = frozenset()) -> None:
        self.g = G.Graph()
        self.vals: dict[Any, Any] = {}
        self.inputs: list[tuple[Any, G.Value]] = []         # (FX node, G input or param)
        self.static = static                                # parameter/buffer placeholders
        self.consts: dict[torch.fx.Node, torch.Tensor] = {}  # constants precomputed at record time (FOLD_OPS)
        self._nofold: set[torch.fx.Node] = set()

    def val(self, a: Any) -> Any:
        if isinstance(a, torch.fx.Node):
            if a in self.consts and a not in self.vals:    # a G node uses a folded constant: lift it to a constant
                c = self.consts[a]
                flat = c.flatten().tolist()
                self.vals[a] = (self.g.const(flat, tuple(c.shape)) if c.dtype == F32
                                else self.g.const_i64(flat, tuple(c.shape)))
            if a not in self.vals:
                meta = a.meta.get("val")
                if not isinstance(meta, torch.Tensor) or meta.dtype not in DTYPE:
                    raise _NoRule(f"{a.name}: non-tensor input")
                if meta.device.type != "qpu":       # CPU tensors (static cache running length, etc.) cannot be bound
                    raise _NoRule(f"{a.name}: {meta.device} tensor")
                make = self.g.param if a in self.static else self.g.input
                v = make(a.name, tuple(meta.shape), DTYPE[meta.dtype])
                self.vals[a] = v
                self.inputs.append((a, v))
            return self.vals[a]
        if isinstance(a, (list, tuple)):
            return type(a)(self.val(x) for x in a)
        return a

    def scalar_or(self, x: Any, like: G.Value) -> G.Value:
        if not _num(x):
            return x
        if like.dtype == "i64":
            if not isinstance(x, int):
                raise _NoRule("int64 + float")
            return self.g.const_i64([x], ())
        return self.g.scalar(float(x))

    def _const_of(self, n: torch.fx.Node) -> torch.Tensor | None:
        """The value of n if it can be precomputed as a constant. Nodes in earlier segments are computed by walking
        back the FX graph (same value even when a segment break creates a new builder)."""
        if n in self.consts:
            return self.consts[n]
        if n in self._nofold:
            return None
        r = self._fold(n)
        if r is None:
            self._nofold.add(n)
        else:
            self.consts[n] = r
        return r

    def _fold(self, n: torch.fx.Node) -> torch.Tensor | None:
        """Value of a float arange, or of a FOLD_OPS node whose inputs are all constant. Only small qpu tensors (CPU
        tensors are not folded: lifting them to a G constant would change the device)."""
        meta = n.meta.get("val")
        if (not isinstance(meta, torch.Tensor) or meta.dtype not in (F32, I64) or meta.numel() > FOLD_MAX
                or meta.device.type != "qpu"):
            return None
        t = n.target
        if t in (aten.arange.default, aten.arange.start, aten.arange.start_step):
            if meta.dtype != F32 or not all(_num(x) for x in n.args):
                return None                     # integer arange keeps the rule below (const_i64)
            return torch.arange(*n.args, dtype=F32)
        ins = n.all_input_nodes
        if t not in FOLD_OPS or not ins:
            return None
        vals = {x: self._const_of(x) for x in ins}
        if any(v is None for v in vals.values()):
            return None
        args = torch.fx.node.map_arg(n.args, lambda x: vals[x])
        kw = {k: v for k, v in n.kwargs.items() if k not in ("device", "layout", "pin_memory", "memory_format")}
        r = t(*args, **kw)
        return r if isinstance(r, torch.Tensor) and r.dtype == meta.dtype and r.shape == meta.shape else None

    def _index_upsample(self, n: torch.fx.Node) -> G.Value:
        """Upsample node if the indices of _unsafe_index(x, [None, None, row idx, col idx]) are folded constants of
        the form i // s."""
        x, idx = n.args[0], n.args[1]
        if (len(idx) != 4 or idx[0] is not None or idx[1] is not None
                or not all(isinstance(i, torch.fx.Node) and self._const_of(i) is not None for i in idx[2:])):
            raise _NoRule("_unsafe_index: not a constant-index upsample")
        xv = self.val(x)
        if xv.ndim != 4:
            raise _NoRule("_unsafe_index: 4-D input only")
        f = upsample_factor(self.consts[idx[2]], self.consts[idx[3]], xv.shape[2], xv.shape[3])
        if f is None:
            raise _NoRule("_unsafe_index: index is not an integer-factor nearest upsample")
        return self.g.upsample(xv, *f)

    def add(self, n: torch.fx.Node) -> None:
        g, t = self.g, n.target
        if self._const_of(n) is not None:      # constant: no G node (val lifts it to a constant if a node uses it)
            return
        if t == aten._unsafe_index.Tensor:
            out_index = self._index_upsample(n)
            self._check_new()
            self.vals[n] = out_index
            return
        a = [self.val(x) for x in n.args]
        kw = {k: self.val(v) for k, v in n.kwargs.items()}
        out: Any
        if t is operator.getitem:
            src, i = a
            if not isinstance(src, tuple) or src[i] is None:
                raise _NoRule("getitem")
            out = src[i]
        elif t == qops.qconv2d.default:
            x, wq, scale, bias, inv_sx, zp, cout, kh, kw, stride, pad = a
            out = g.qconv2d(x, wq, scale, bias, inv_sx, zp, cout, kh, kw, stride, pad)
        elif t == qops.qlinear.default:
            x, wq, scale, bias, inv_sx, zp, m = a
            out = g.qlinear(x, wq, scale, bias, inv_sx, zp, m)
        elif t == qops.dequant_weight.default:
            out = g.dequant_weight(*a)
        elif t == qops.wo_linear.default:
            out = g.wo_linear(*a)
        elif t == aten.convolution.default:
            x, w, b, stride, pad, dil, transposed, _, groups = a
            if transposed or any(d != 1 for d in dil):
                raise _NoRule("transposed/dilated convolution")
            out = g.conv2d(x, w, b, _pair(stride), _pair(pad), groups)
        elif t == aten._native_batch_norm_legit_no_training.default:
            x, w, b, mean, var, _, eps = a
            c = x.shape[1]
            w = w if w is not None else g.scalar(1.0, (c,))
            b = b if b is not None else g.scalar(0.0, (c,))
            out = (g.batchnorm(x, w, b, mean, var, eps), None, None)
        elif t in (aten.relu.default, aten.relu_.default):
            out = g.relu(a[0])
        elif t in (aten.hardtanh.default, aten.hardtanh_.default):
            out = g.hardtanh(a[0], *(a[1:] + [-1.0, 1.0][len(a) - 1:]))
        elif t in (aten.silu.default, aten.sigmoid.default, aten.neg.default, aten.rsqrt.default, aten.sin.default, aten.cos.default):
            out = g.unary(t.__name__.split(".")[0], a[0])
        elif t == aten.pow.Tensor_Scalar and a[1] == 2:
            out = g.unary("square", a[0])
        elif t in (aten.add.Tensor, aten.sub.Tensor):
            alpha = float(kw.get("alpha", 1))
            x, y = a[0], a[1]
            if not isinstance(x, G.Value):
                raise _NoRule("number + tensor")
            out = g.binary("add" if t == aten.add.Tensor else "sub", x, self.scalar_or(y, x), alpha)
        elif t == aten.mul.Tensor:
            x, y = a
            if not isinstance(x, G.Value):
                x, y = y, x
            out = g.mul(x, self.scalar_or(y, x))
        elif t == aten.addmm.default:
            bias, m1, m2 = a[:3]
            out = g.matmul(m1, m2, bias, float(kw.get("alpha", 1)), float(kw.get("beta", 1)))
        elif t == aten.mm.default:
            out = g.matmul(a[0], a[1])
        elif t == aten.t.default:
            out = g.transpose(a[0], 0, 1) if a[0].ndim == 2 else a[0]
        elif t == aten.transpose.int:
            out = g.transpose(a[0], a[1], a[2])
        elif t == aten.permute.default:
            out = g.permute(a[0], a[1])
        elif t in (aten.view.default, aten._unsafe_view.default, aten.reshape.default):
            out = g.reshape(a[0], a[1])
        elif t == aten.unsqueeze.default:
            out = g.unsqueeze(a[0], a[1])
        elif t == aten.squeeze.dim:
            out = g.squeeze(a[0], a[1])
        elif t == aten.expand.default:
            out = g.expand(a[0], a[1])
        elif t == aten.slice.Tensor:
            x, dim, start, end, step = (a + [0, None, None, 1][len(a) - 1:])[:5]
            n0 = x.shape[dim]
            out = g.slice(x, dim, start or 0, n0 if end is None else min(end, n0), step or 1)
        elif t == aten.split.Tensor:
            x, size = a[0], a[1]
            dim = a[2] if len(a) > 2 else kw.get("dim", 0)
            out = tuple(g.slice(x, dim, i, i + size) for i in range(0, x.shape[dim], size))
        elif t == aten.split_with_sizes.default:
            x, sizes = a[0], a[1]
            dim = a[2] if len(a) > 2 else kw.get("dim", 0)
            starts = [sum(sizes[:i]) for i in range(len(sizes))]
            out = tuple(g.slice(x, dim, s, s + z) for s, z in zip(starts, sizes))
        elif t == aten.clone.default:
            out = g.copy(a[0])
        elif t == aten.cat.default:
            out = g.cat(a[0], a[1] if len(a) > 1 else kw.get("dim", 0))
        elif t == aten.mean.dim:
            if kw.get("dtype") not in (None, F32):
                raise _NoRule("mean dtype")
            out = g.mean(a[0], a[1], bool(a[2]) if len(a) > 2 else bool(kw.get("keepdim", False)))
        elif t == aten.max_pool2d_with_indices.default:
            x, k = a[0], _pair(a[1])
            stride = _pair(a[2]) if len(a) > 2 and a[2] else k
            pad = _pair(a[3]) if len(a) > 3 else 0
            if len(a) > 4 and _pair(a[4]) != 1:
                raise _NoRule("dilation")
            out = (g.maxpool2d(x, k, stride, pad, bool(a[5]) if len(a) > 5 else False), None)
        elif t == aten.embedding.default:
            out = g.embedding(a[0], a[1])
        elif t == aten._to_copy.default:
            want = DTYPE.get(kw.get("dtype") or n.meta["val"].dtype)
            if n.meta["val"].device.type != "qpu":
                raise _NoRule("_to_copy: off qpu")
            if want == a[0].dtype:                  # same-dtype copy (a G value input is already on qpu)
                out = g.copy(a[0])
            elif (a[0].dtype, want) == ("i64", "f32"):
                out = g.cast(a[0], "f32")
            else:
                raise _NoRule(f"_to_copy {a[0].dtype} -> {want}")
        elif t == aten.zeros.default:
            if n.meta["val"].dtype != F32:
                raise _NoRule("zeros dtype")
            out = g.fill(a[0], 0.0)
        elif t in (aten.arange.default, aten.arange.start, aten.arange.start_step):
            vals = torch.arange(*a[:3]).tolist() if all(isinstance(x, int) for x in a[:3]) else None
            if vals is None or n.meta["val"].dtype != I64:
                raise _NoRule("arange: integers only")
            out = g.const_i64(vals)
        elif t == aten.index_copy.default:
            out = g.index_copy(*a[:4])
        elif t == aten.bmm.default:
            out = g.bmm(a[0], a[1])
        elif t == aten._softmax.default:
            if len(a) > 2 and a[2]:
                raise _NoRule("softmax half_to_float")
            out = g.softmax(a[0], a[1])
        elif t == aten.scaled_dot_product_attention.default:
            q, k, v = a[:3]
            rest = dict(zip(("attn_mask", "dropout_p", "is_causal"), a[3:])) | kw
            if rest.get("dropout_p", 0.0):
                raise _NoRule("sdpa dropout")
            out = g.sdpa(q, k, v, rest.get("attn_mask"), rest.get("scale"), bool(rest.get("is_causal", False)))
        elif t == aten.copy_.default:              # in-place input update left by aot (keep_inference_input_mutations)
            out = g.assign(a[0], a[1])
        elif t == aten.argmax.default:
            if len(a) < 2 or a[1] is None:
                raise _NoRule("argmax over all elements")
            out = g.argmax(a[0], a[1], bool(a[2]) if len(a) > 2 else False)
        else:
            raise _NoRule(str(t))
        self._check_new()
        self.vals[n] = out

    def _check_new(self) -> None:
        for nd in self.g.nodes:                 # reject combinations the kernel planner does not accept, now
            if not getattr(nd, "_checked", False):
                why = G.check(nd)
                nd._checked = True              # type: ignore[attr-defined]
                if why is not None:
                    raise _NoRule(why)


# ---- disk cache -------------------------------------------------------------------------------------------------

_CACHE_FORMAT = 1


def _cache_dir() -> Path:
    return Path.home() / ".cache" / "qpu-engine" / "graphs"


@cache
def _code_hash() -> str:
    """SHA-256 of the driver Python sources that build plans (G, kernel planners, this module, _ops)."""
    h = hashlib.sha256()
    files = sorted(Path(G.__file__).parent.glob("*.py")) + sorted(Path(_ops.K.__file__).parent.glob("*.py"))
    for f in files + [Path(__file__), Path(_ops.__file__)]:
        h.update(f.name.encode() + b"\0" + f.read_bytes())
    return h.hexdigest()


def _env_key() -> str:
    pkg = sys.modules[__package__]
    try:
        version = Path(pkg._VERSION_FILE).read_text()
    except OSError:
        version = "?"
    return "\n".join([str(_CACHE_FORMAT), version, str(pkg._driver.tuning_hash()), str(torch.__version__), _code_hash()])


def _graph_key(gm: torch.fx.GraphModule, static: frozenset[torch.fx.Node] = frozenset()) -> str:
    h = hashlib.sha256(_env_key().encode() + b"\0" + str(gm.graph).encode())
    for n in gm.graph.nodes:
        if n.op == "placeholder":
            m = n.meta.get("val")
            desc = (tuple(m.shape), str(m.dtype), tuple(m.stride())) if isinstance(m, torch.Tensor) else repr(m)
            h.update(f"{n.name}:{desc}:{n in static};".encode())
    return h.hexdigest()


_cache_warned: set[str] = set()


def _cache_warn(what: str, e: BaseException) -> None:
    if what not in _cache_warned:
        _cache_warned.add(what)
        warnings.warn(f"qpu compile: could not {what} the cache, rebuilding ({_cache_dir()}): {type(e).__name__}: {e}",
                      stacklevel=4)


def _cache_load(key: str) -> Any:
    path = _cache_dir() / f"{key}.pkl"
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return None
    except OSError as e:
        _cache_warn("read", e)
        return None
    try:
        fmt, value = pickle.loads(data)
        if fmt != _CACHE_FORMAT:
            raise ValueError(f"format {fmt}")
        return value
    except Exception as e:                      # corrupt file: rebuild and overwrite
        _cache_warn("read", e)
        return None


def _cache_store(key: str, value: Any) -> None:
    d = _cache_dir()
    tmp = d / f".{key}.{os.getpid()}.tmp"
    try:
        d.mkdir(parents=True, exist_ok=True)
        tmp.write_bytes(pickle.dumps((_CACHE_FORMAT, value), protocol=pickle.HIGHEST_PROTOCOL))
        os.replace(tmp, d / f"{key}.pkl")       # so no process reads a half-written file
    except OSError as e:
        tmp.unlink(missing_ok=True)
        _cache_warn("write", e)


@contextmanager
def _gc_paused() -> Any:
    """Pauses the cyclic GC during driver preparation. This step creates many objects and triggers a full GC, which
    scans the whole torch/dynamo heap and takes 0.35 s per run on a Pi 4 (measured on mobilenet_v2). The objects
    created have almost no reference cycles, so nothing piles up while paused. The GC is not skipped, only deferred."""
    on = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if on:
            gc.enable()


# ---- execution plan ---------------------------------------------------------------------------------------------

def _operand(t: torch.Tensor, addr: int) -> Any:
    return _ops.ew.Operand(addr, tuple(s * t.element_size() for s in t.stride()))


def _copy(dst_addr: int, dst_strides: tuple[int, ...], src_addr: int, src_strides: tuple[int, ...],
          shape: tuple[int, ...], i64: bool) -> None:
    if i64:                                     # as two 32-bit words
        shape, dst_strides, src_strides = shape + (2,), dst_strides + (4,), src_strides + (4,)
    with _ops.Launch() as L:
        L.eltwise("copy", shape, _ops.ew.Operand(dst_addr, dst_strides), [_ops.ew.Operand(src_addr, src_strides)])


class _FixedCopy:
    """A single copy with one fixed address (filling a segment input slot, emitting a segment output). Planning and
    binary checks run once; each call only patches the uniform slots that hold the varying address and submits
    (cuts per-call CPU time). Those slots are found by planning with two probe addresses and diffing the results
    (correct even when each chunk shifts its start address)."""

    PROBE = (0x1000_0000, 0x2000_0000)

    def __init__(self, fixed: int, fixed_strides: tuple[int, ...], var_strides: tuple[int, ...],
                 shape: tuple[int, ...], i64: bool, fixed_is_src: bool) -> None:
        self.var_strides = var_strides
        if i64:                                 # as two 32-bit words
            shape, fixed_strides, var_strides = shape + (2,), fixed_strides + (4,), var_strides + (4,)

        def plan(var: int) -> list[Any]:
            a, b = _ops.ew.Operand(var, var_strides), _ops.ew.Operand(fixed, fixed_strides)
            dst, src = (a, b) if fixed_is_src else (b, a)
            return _ops.ew.plan("copy", shape, dst, [src]) if math.prod(shape) else []

        p0, p1 = (plan(a) for a in self.PROBE)
        delta = self.PROBE[1] - self.PROBE[0]
        self.name, self.key, self.blob = _ops._binary(_ops.ew.source("copy"))
        self.jobs: list[tuple[Any, ...]] = []
        self.patch: list[tuple[list[int], list[int]]] = []     # per job (uniform slots, refs slots)
        for d0, d1 in zip(p0, p1, strict=True):
            ui = [i for i, (x, y) in enumerate(zip(d0.uniforms, d1.uniforms, strict=True)) if x != y]
            ri = [i for i, (x, y) in enumerate(zip(d0.refs, d1.refs, strict=True)) if x != y]
            if any(d1.uniforms[i] - d0.uniforms[i] != delta for i in ui) or \
                    any(d1.refs[i] - d0.refs[i] != delta for i in ri):
                raise RuntimeError("copy plan address slots are not linear in the address")
            us = [u - self.PROBE[0] if i in ui else u for i, u in enumerate(d0.uniforms)]
            rs = [r - self.PROBE[0] if i in ri else r for i, r in enumerate(d0.refs)]
            self.jobs.append((tuple(d0.wg_count), d0.wg_size, d0.wgs_per_sg, d0.flags, us, rs))
            self.patch.append((ui, ri))

    def run(self, var: int) -> None:
        if not self.jobs:
            return
        jobs = []
        for (wc, ws, wg, fl, us, rs), (ui, ri) in zip(self.jobs, self.patch):
            us, rs = list(us), list(rs)
            for i in ui:
                us[i] += var
            for i in ri:
                rs[i] += var
            jobs.append((wc, ws, wg, fl, us, tuple(rs)))
        _ops._ext._begin_op()
        try:
            _ops._ext._launch(self.name, self.key, self.blob, jobs)
        finally:
            _ops._ext._end_op()


def _byte_strides(t: torch.Tensor) -> tuple[int, ...]:
    return tuple(s * t.element_size() for s in t.stride())


def _contiguous_strides(shape: tuple[int, ...], itemsize: int) -> tuple[int, ...]:
    out, acc = [], itemsize
    for n in reversed(shape):
        out.append(acc)
        acc *= n
    return tuple(reversed(out))


class _Segment:
    """One G segment: inputs (FX nodes), outputs (FX nodes), driver recording."""

    def __init__(self, nodes: list[torch.fx.Node], users_after: Callable[[torch.fx.Node], bool], key: str,
                 report: dict[str, Any], static: frozenset[torch.fx.Node] = frozenset(),
                 mutated: frozenset[torch.fx.Node] = frozenset()) -> None:
        self.nodes = nodes
        self.static = static
        self.mutated = mutated                  # inputs updated in place: never slots (writing a slot skips the source)
        self.users_after = users_after
        self.key = key
        self.report = report
        self.dynamic: set[torch.fx.Node] = set()
        self.gid: int | None = None
        self._fin: Any = None

    def _plan_key(self, env: dict[Any, Any]) -> str:
        inside = set(self.nodes)
        h = hashlib.sha256(self.key.encode())
        for n in self.nodes:
            for a in n.all_input_nodes:
                if a not in inside:
                    t = env[a]
                    if isinstance(t, torch.Tensor):
                        h.update(f"{a.name}:{a in self.dynamic}:{t.is_contiguous()}:{t.dtype};".encode())
        return h.hexdigest()

    def _make_plan(self, env: dict[Any, Any]) -> tuple[Any, list[tuple[Any, G.Value]], list[tuple[Any, Any, G.Value]]]:
        b = _Builder(self.static)
        for n in self.nodes:
            b.add(n)
        g = b.g
        for fx, v in b.inputs:                  # moving or non-contiguous inputs: G-owned slots (filled by copy)
            t = env[fx]
            if fx in self.dynamic or not t.is_contiguous() or DTYPE.get(t.dtype) != v.dtype:
                if fx in self.mutated:          # writing to a slot would not update the original tensor
                    raise RuntimeError(f"qpu compile: in-place updated input {fx.name} is not contiguous")
                if v.storage.kind == "param":   # a slot cannot be used by the prepare step: make it a per-call input
                    g.params.remove(v)
                    g.inputs.append(v)
                if v.dtype == "i8":             # slot copy works in 32-bit units. int8 is weights, normally fixed
                    raise RuntimeError(f"qpu compile: int8 input {fx.name} moved or is not contiguous. "
                                       "Do not move a quantized model's buffers after compile")
                v.storage.kind = "slot"
        outs = []
        for n in self.nodes:
            if self.users_after(n):
                val = b.val(n) if n in b.consts else b.vals[n]     # folded constants are emitted as G constants
                for i, v in enumerate(val if isinstance(val, tuple) else (val,)):
                    if v is not None:
                        outs.append((n, i if isinstance(val, tuple) else None, v))
        g.output(*[v for _, _, v in outs])
        G.optimize(g)
        return G.plan(g), b.inputs, outs

    def _build(self, env: dict[Any, Any]) -> None:
        t0 = time.perf_counter()
        key = self._plan_key(env)
        hit = _cache_load(key)
        if hit is not None:
            by_name = {n.name: n for n in self.nodes[0].graph.nodes}
            plan, ins, outs = hit
            self.inputs = [(by_name[a], v) for a, v in ins]
            self.outputs = [(by_name[a], i, v) for a, i, v in outs]
        else:
            plan, self.inputs, self.outputs = self._make_plan(env)
            _cache_store(key, (plan, [(fx.name, v) for fx, v in self.inputs],
                               [(n.name, i, v) for n, i, v in self.outputs]))
        self.report["cache"].append("hit" if hit is not None else "miss")
        bound = {}
        for fx, v in self.inputs:
            if v.storage.kind in ("input", "param"):
                t = env[fx]
                if t.device.type != "qpu":
                    raise RuntimeError(f"qpu compile: graph input {fx.name}({t.dtype}{list(t.shape)}) on {t.device}")
                bound[v.storage] = _ops._ext._addr(t) - v.offset * v.itemsize
        self.bound_ptrs = {fx: env[fx].data_ptr() for fx, v in self.inputs if v.storage.kind in ("input", "param")}
        self.keep = [env[fx] for fx, _ in self.inputs]
        gid, arena, consts = _ops._ext._graph_new(plan.arena_bytes + gmem.TAIL, plan.const_bytes + gmem.TAIL)
        self._fin = weakref.finalize(self, _ops._ext._graph_free, gid)
        self.gid = gid
        pkg = sys.modules[__package__]
        _tuning.refresh(pkg._driver)                    # new tuning values apply from the next recording
        with _ops.tk.collect() as misses:
            rec = G.record(plan, bound, arena, consts)
        self.report["tuning_requests"] = self.report.get("tuning_requests", 0) + _tuning.report(pkg._driver, misses)
        for off, data in rec.const_writes:
            _ops._ext._graph_write(gid, off, data)
        for which, part in ((0, rec.prepare), (1, rec.run)):
            steps = []
            for _, sts in part:
                for src, ds in sts:
                    name, key, blob = _ops._binary(src)
                    steps.append((name, key, blob, [(tuple(d.wg_count), d.wg_size, d.wgs_per_sg, d.flags,
                                                     list(d.uniforms), tuple(d.refs)) for d in ds]))
            if steps:
                _ops._ext._graph_jobs(gid, which, steps)
                if which == 0:
                    _ops._ext._graph_submit(gid, 0)
        self.has_run = bool(rec.run)
        self.rec = rec
        self.plan = plan
        # slot fills (varying side = source tensor) and output emits (varying side = new tensor) use prebuilt copies
        self.fill = [(fx, _FixedCopy(rec.addr(v), v.byte_strides(), _byte_strides(env[fx]), tuple(v.shape),
                                     v.dtype == "i64", False))
                     for fx, v in self.inputs if v.storage.kind == "slot"]
        self.emit = [(n, i, v, _FixedCopy(rec.addr(v), v.byte_strides(),
                                          _contiguous_strides(tuple(v.shape), 4 if v.dtype == "f32" else 8),
                                          tuple(v.shape), v.dtype == "i64", True))
                     for n, i, v in self.outputs]
        self.report["prepare_s"] += time.perf_counter() - t0

    def run(self, env: dict[Any, Any]) -> None:
        if self.gid is not None:
            moved = {fx for fx, p in self.bound_ptrs.items() if env[fx].data_ptr() != p}
            if moved:                           # a bound address moved: inputs become slots, params re-record as is
                self.dynamic |= moved - self.static - self.mutated
                self.close()
        if self.gid is None:
            with _gc_paused():
                self._build(env)
        for fx, cp in self.fill:
            t = env[fx]
            st = _byte_strides(t)
            if st != cp.var_strides:            # source strides differ from record time (rare): plan this call only
                v = next(v for f, v in self.inputs if f is fx)
                _copy(self.rec.addr(v), v.byte_strides(), _ops._ext._addr(t), st, tuple(t.shape), t.dtype == I64)
            else:
                cp.run(_ops._ext._addr(t))
        if self.has_run:
            _ops._ext._graph_submit(self.gid, 1)
        for n, i, v, cp in self.emit:
            t = torch.empty(v.shape, dtype=F32 if v.dtype == "f32" else I64, device="qpu")
            cp.run(_ops._ext._addr(t))
            if i is None:
                env[n] = t
            else:
                cur = list(env.get(n, ()))
                cur += [None] * (i + 1 - len(cur))
                cur[i] = t
                env[n] = tuple(cur)

    def close(self) -> None:
        if self._fin is not None:
            self._fin()
            self._fin = None
        self.gid = None


def _has_symbols(v: Any) -> bool:
    if isinstance(v, (list, tuple)):
        return any(_has_symbols(x) for x in v)
    if isinstance(v, torch.Tensor):
        return any(isinstance(s, torch.SymInt) for s in (*v.shape, *v.stride()))
    return isinstance(v, (torch.SymInt, torch.SymFloat, torch.SymBool))


def _fetch_attr(gm: torch.fx.GraphModule, target: str) -> Any:
    obj: Any = gm
    for part in target.split("."):
        obj = getattr(obj, part)
    return obj


class Compiled:
    """Runner for one aot inference graph. Runs segments (G) and eager nodes in FX order."""

    def __init__(self, gm: torch.fx.GraphModule, static_idx: Sequence[int] = ()) -> None:
        self.gm = gm
        self.placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
        # constant attributes in the graph (tensor constants lifted by aot, etc.): put into env on each call
        self.attrs = [(n, _fetch_attr(gm, str(n.target))) for n in gm.graph.nodes if n.op == "get_attr"]
        # A graph with symbolic shapes (dynamo dynamic shapes, e.g. speculative decoding with varying length) cannot
        # be recorded with fixed shapes. It is not converted to G and runs as is (device path kernel per op)
        self.symbolic = any(_has_symbols(n.meta.get("val")) for n in gm.graph.nodes)
        self.output = next(n for n in gm.graph.nodes if n.op == "output")
        self.static = frozenset(self.placeholders[i] for i in static_idx if i < len(self.placeholders))
        self.mutated = frozenset(n.args[0] for n in gm.graph.nodes
                                 if n.target == aten.copy_.default and n.args[0] in self.placeholders)
        self.items: list[Any] | None = None
        self.report: dict[str, Any] = {"cache": [], "prepare_s": 0.0}

    def _split(self) -> tuple[list[list[torch.fx.Node] | torch.fx.Node], dict[str, int], dict[str, str]]:
        """Splits FX nodes into G segments (lists) and eager nodes."""
        nodes = [n for n in self.gm.graph.nodes if n.op == "call_function"]
        items: list[Any] = []
        cur: list[torch.fx.Node] = []
        probe = _Builder(self.static)
        eager_ops: dict[str, int] = {}
        why: dict[str, str] = {}
        for n in nodes:
            try:
                probe.add(n)
                cur.append(n)
            except (_NoRule, GraphError, _ops.Unsupported, G.Unsupported) as e:
                if cur:
                    items.append(cur)
                cur = []
                items.append(n)
                eager_ops[str(n.target)] = eager_ops.get(str(n.target), 0) + 1
                probe = _Builder(self.static)   # start a new segment (this node's result becomes an outside input)
                why[str(n.target)] = str(e)[:200]
        if cur:
            items.append(cur)
        return items, eager_ops, why

    def _partition(self) -> None:
        t0 = time.perf_counter()
        key = _graph_key(self.gm, self.static)
        hit = _cache_load(key)
        if hit is not None:
            by_name = {n.name: n for n in self.gm.graph.nodes}
            names, eager_ops, why = hit
            items = [[by_name[a] for a in it] if isinstance(it, list) else by_name[it] for it in names]
        else:
            items, eager_ops, why = self._split()
            _cache_store(key, ([[n.name for n in it] if isinstance(it, list) else it.name for it in items],
                               eager_ops, why))
        self.report["partition_cache"] = "hit" if hit is not None else "miss"
        if why:
            self.report["why"] = why

        def users_after_of(seg: list[torch.fx.Node]) -> Callable[[torch.fx.Node], bool]:
            inside = set(seg)
            return lambda n: any(u not in inside for u in n.users)
        self.items = [_Segment(it, users_after_of(it), f"{key}:{k}", self.report, self.static, self.mutated)
                      if isinstance(it, list) else it for k, it in enumerate(items)]
        self.report.update({"segments": sum(isinstance(i, _Segment) for i in self.items),
                            "eager_nodes": eager_ops})
        self.report["prepare_s"] += time.perf_counter() - t0
        if eager_ops:
            warnings.warn("qpu compile: ops the graph layer could not lower run on the device path (kernel or CPU fallback): "
                          + ", ".join(f"{k}×{v}" for k, v in sorted(eager_ops.items())), stacklevel=3)

    def __call__(self, *args: Any) -> Any:
        if self.symbolic:
            if "symbolic" not in self.report:
                self.report.update(symbolic=True, segments=0, eager_nodes={"(whole symbolic-shape graph)": 1})
                warnings.warn("qpu compile: symbolic (dynamic) shape graph runs on the device path, not recorded as G",
                              stacklevel=3)
            return self.gm(*args)
        if self.items is None:
            with _gc_paused():
                self._partition()
        assert self.items is not None
        env: dict[Any, Any] = dict(zip(self.placeholders, args))
        env.update(self.attrs)
        for it in self.items:
            if isinstance(it, _Segment):
                it.run(env)
            else:
                fa = torch.fx.node.map_arg(it.args, lambda x: env[x])
                fk = torch.fx.node.map_arg(it.kwargs, lambda x: env[x])
                env[it] = it.target(*fa, **fk)
        return torch.fx.node.map_arg(self.output.args[0], lambda x: env[x])


def _fw_compiler(gm: torch.fx.GraphModule, example_inputs: Sequence[Any]) -> Callable[..., Any]:
    from torch._functorch.aot_autograd import make_boxed_func
    ctx = torch._guards.TracingContext.try_get()
    meta = ctx.fw_metadata if ctx is not None else None
    c = Compiled(gm, list(meta.static_input_indices) if meta is not None else [])

    def run(*args: Any) -> Any:
        return c(*args)
    return make_boxed_func(run)


def backend(gm: torch.fx.GraphModule, example_inputs: Sequence[Any]) -> Callable[..., Any]:
    from torch._dynamo.backends.common import aot_autograd
    # In-place input updates (static KV cache, etc.) stay as copy_ in the graph so G writes the input directly. By
    # default aot returns the new value as an output and writes it back with an eager copy_ (full cache copy per layer)
    return aot_autograd(fw_compiler=_fw_compiler, inference_compiler=_fw_compiler,
                        keep_inference_input_mutations=True)(gm, example_inputs)
