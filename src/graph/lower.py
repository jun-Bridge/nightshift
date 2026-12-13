"""Lowers nodes to kernel steps (K → G contract: kernel plan functions build dispatches from addresses and shapes).

lower(node, addr, alloc) -> [(kernel source, dispatches)]
- addr(Value): device address of the view's first element.
- alloc(bytes, data or None): a buffer used by the plan. Without data, a temporary that lives only for this node
  (arena); with data, a table written once at record time (constant region). recorder.py lowers twice to size first.
Combinations the kernels do not accept raise Unsupported(reason); the compile path leaves that node in a CPU subgraph.
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Callable
from typing import Any

from .ir import Node, Value

try:                                        # inside the driver: qpu_engine/graph, qpu_engine/kernels
    from .. import kernels as K             # type: ignore[import-not-found]
except ImportError:                         # repository and manager: top-level kernels
    import kernels as K                     # type: ignore[no-redef]
conv, ew, mmk, rd, qk, sg, at, gv, lm = (importlib.import_module(f"{K.__name__}.{m}")
                                         for m in ("conv", "eltwise", "matmul", "reduce", "quant", "sgemm", "attention",
                                                   "gemv", "llm"))

Step = tuple[str, list[Any]]
Addr = Callable[[Value], int]
Alloc = Callable[[int, bytes | None], int]

INV_PI = 1 / math.pi
LOG2E = math.log2(math.e)


class Unsupported(Exception):
    """The kernels do not accept this node."""


def _consts(fn: str, attrs: dict[str, Any]) -> tuple[int, ...]:
    f = ew.f32bits
    return {
        "relu": (), "rsqrt": (), "square": (),
        "neg": (0x80000000,),
        "silu": (f(-LOG2E), f(1.0)), "sigmoid": (f(-LOG2E), f(1.0)),
        "sin": (f(INV_PI), f(0.5)), "cos": (f(INV_PI), f(0.5)),
        "hardtanh": (f(attrs.get("lo", -1.0)), f(attrs.get("hi", 1.0))),
    }[fn]


def operand(v: Value, addr: Addr, shape: tuple[int, ...]) -> Any:
    """Operand with byte strides for v broadcast to shape."""
    lead = len(shape) - v.ndim
    st = [0] * lead + [0 if (n == 1 and s != 1) else b for n, s, b in zip(v.shape, shape[lead:], v.byte_strides())]
    return ew.Operand(addr(v), tuple(st))


def _eltwise(name: str, out: Value, ins: list[Any], addr: Addr, consts: tuple[int, ...] = ()) -> list[Step]:
    """ins are Values (broadcast to the output shape) or prebuilt operands."""
    if out.numel == 0:
        return []
    shape = out.shape
    ops = [operand(v, addr, shape) if isinstance(v, Value) else v for v in ins]
    try:
        return [(ew.source(name), ew.plan(name, shape, operand(out, addr, shape), ops, consts))]
    except ValueError as e:
        raise Unsupported(str(e)) from e


def _mat(v: Value, addr: Addr) -> Any:
    rs, cs = v.byte_strides()
    return mmk.Mat(addr(v) if v.numel else 0, v.shape[0], v.shape[1], rs, cs)


def _plan_bmm(x: Value, w: Value, out: Value, addr: Addr, alloc: Alloc) -> list[Step]:
    """One GEMM per batch (kernels/matmul.plan_mm). No kernel for K = 0."""
    b, m, k = x.shape
    n = w.shape[2]
    if not out.numel:
        return []
    if k == 0:
        raise Unsupported("bmm: K 0")
    xs, ws = x.byte_strides(), w.byte_strides()
    steps: list[Step] = []
    for i in range(b):
        steps += mmk.plan_mm(mmk.Mat(addr(x) + i * xs[0], m, k, xs[1], xs[2]),
                             mmk.Mat(addr(w) + i * ws[0], k, n, ws[1], ws[2]),
                             mmk.Mat(addr(out) + i * m * n * 4, m, n, n * 4, 4), alloc)
    return steps


def lower(node: Node, addr: Addr, alloc: Alloc) -> list[Step]:
    a, out = node.attrs, node.outputs[0]
    ins = node.inputs
    try:
        if node.op == "copy":
            return _copy(out, ins[0], addr)  # type: ignore[arg-type]
        if node.op == "unary":
            return _eltwise(a["fn"], out, [ins[0]], addr, _consts(a["fn"], a))  # type: ignore[list-item]
        if node.op == "binary" and out.dtype == "i64":
            return _eltwise(a["fn"] + "64", out, ins, addr)  # type: ignore[arg-type]
        if node.op == "binary":
            alpha = a["alpha"] * (-1.0 if a["fn"] == "sub" else 1.0)
            if a["fn"] == "mul":
                return _eltwise("mul", out, ins, addr)  # type: ignore[arg-type]
            return _eltwise("add", out, ins, addr, (ew.f32bits(alpha),))  # type: ignore[arg-type]
        if node.op == "batchnorm":
            x, gamma, beta, mean, var = ins
            assert x is not None and gamma is not None and beta is not None and mean is not None and var is not None

            def chan(t: Value) -> Any:              # [C] as (1, C, 1, ...)
                st = [0] * out.ndim
                st[1] = t.byte_strides()[0] if out.shape[1] != 1 else 0
                return ew.Operand(addr(t), tuple(st))
            return _eltwise("batchnorm", out, [x, chan(mean), chan(var), chan(gamma), chan(beta)], addr,
                            (ew.f32bits(a["eps"]),))
        if node.op == "conv2d":
            x, w, b = ins
            assert x is not None and w is not None
            n, c, h, wd = x.shape
            cout, _, kh, kw = w.shape
            quant = None
            if a["quant"] is not None:                   # fuse_quant: result as int8 B [N, K16, N32]
                k16, n32 = out.shape[1], out.shape[2]
                quant = (a["quant"][0], a["quant"][1], n32, k16 * n32)
            return conv.plan_conv2d(conv.Nchw(addr(x), n, c, h, wd), addr(w), cout, kh, kw, addr(out),
                                    alloc, addr(b) if b is not None else 0, a["stride"], a["pad"], a["groups"],
                                    (a["lo"], a["hi"]), quant)
        if node.op == "matmul":
            x, w, bias = ins
            assert x is not None and w is not None
            return mmk.plan_mm(_mat(x, addr), _mat(w, addr), _mat(out, addr), alloc,
                               _mat(bias, addr) if bias is not None else None, a["alpha"], a["beta"])
        if node.op == "maxpool2d":
            x = ins[0]
            assert x is not None
            n, c, h, wd = x.shape
            if a["k"] not in conv.window.MAX_SIZES:
                raise Unsupported(f"window {a['k']}")
            idx = alloc(out.numel * 8, None)            # indices are unused in inference: temp for this node only
            return conv.plan_maxpool(conv.Nchw(addr(x), n, c, h, wd), a["k"], a["stride"], a["pad"], addr(out), idx,
                                     alloc, a.get("ceil", False))
        if node.op == "upsample":
            x = ins[0]
            assert x is not None
            return [(ew.source("copy"), ew.plan_upsample(operand(x, addr, x.shape), x.shape, a["sh"], a["sw"],
                                                         addr(out)))]
        if node.op == "bmm":
            x, w = ins
            assert x is not None and w is not None
            return _plan_bmm(x, w, out, addr, alloc)
        if node.op == "softmax":
            x = ins[0]
            assert x is not None
            return at.plan_softmax(operand(x, addr, x.shape), x.shape, addr(out), alloc)
        if node.op in ("mean", "argmax"):
            x = ins[0]
            assert x is not None
            length = math.prod(x.shape[d] for d in a["dims"]) if node.op == "mean" else x.shape[-1]
            rows = x.numel // length if length else 0
            if not rows or not length:
                raise Unsupported("empty reduction")
            kind, ostride, scale = ("sum", 4, 1.0 / length) if node.op == "mean" else ("argmax", 8, 0.0)
            return rd.plan(kind, rd.Rows(addr(x), rows, length, length * 4, 4), addr(out), ostride, scale,
                           lambda nb: alloc(nb, None))
        if node.op == "qpack":
            w = ins[0]
            assert w is not None
            m16, k16 = a["m16"], a["k16"]
            if out.numel * 4 < sg.packed_bytes(m16, k16):
                raise Unsupported("qpack: packed size differs from the kernel plan")
            return qk.plan_pack(addr(w), m16, k16, addr(out))
        if node.op == "qsb":
            scale, bias = ins
            assert scale is not None and bias is not None
            return qk.plan_sb(addr(scale), addr(bias), a["m"], addr(out))
        if node.op == "qconv2d":
            x, wp, sb = ins[:3]
            assert x is not None and wp is not None and sb is not None
            res = addr(ins[3]) if len(ins) > 3 and ins[3] is not None else 0     # residual from fuse_add
            if a["pre"]:
                n, k16, _ = x.shape
                return qk.plan_qconv1x1_pre(addr(x), n, k16, out.shape[2] * out.shape[3], addr(wp), a["cout"],
                                            addr(out), alloc, addr(sb), (a["lo"], a["hi"]), res)
            n, c, h, wd = x.shape
            return qk.plan_qconv2d(conv.Nchw(addr(x), n, c, h, wd), addr(wp), a["cout"], a["kh"], a["kw"], addr(out),
                                   alloc, addr(sb), a["inv_sx"], a["zp"], a["stride"], a["pad"], (a["lo"], a["hi"]),
                                   res)
        if node.op == "qlinear":
            x, wp, sb = ins
            assert x is not None and wp is not None and sb is not None
            return qk.plan_qlinear(ew.Operand(addr(x), x.byte_strides()), x.shape[0], x.shape[1], addr(wp), a["m"],
                                   ew.Operand(addr(out), out.byte_strides()), alloc, addr(sb), a["inv_sx"], a["zp"],
                                   (a["lo"], a["hi"]))
        if node.op == "dequant_weight":
            w, scale = ins
            assert w is not None and scale is not None
            rows = w.shape[0]
            return qk.plan_dequant_weight(addr(w), rows, w.numel // rows if rows else 0, addr(scale), addr(out))
        if node.op == "wo_linear":
            x, wp, scale, bias = ins
            assert x is not None and wp is not None and scale is not None
            n, (m, k) = a["n"], x.shape
            if wp.numel != gv.packed_bytes(n, k):
                raise Unsupported("wo_linear: packed weight size does not match K·N")
            b, bstep = (addr(bias), 4) if bias is not None else (alloc(4, bytes(4)), 0)
            return gv.plan_wo_linear(addr(x), m, k, k * 4, addr(wp), n, addr(scale), b, bstep, addr(out), n * 4, alloc)
        if node.op == "rmsnorm":
            x, w = ins
            assert x is not None and w is not None
            n = x.shape[-1]
            rx, ro = _rows(x, x.ndim - 1), _rows(out, out.ndim - 1)
            if rx is None or ro is None or x.strides[-1] != 1:
                raise Unsupported("rmsnorm: rows are not contiguous")
            rows = x.numel // n if n else 0
            return lm.plan_rmsnorm(addr(x), rows, n, rx[0] if rows > 1 else n * 4, addr(w), addr(out),
                                   ro[0] if rows > 1 else n * 4, a["eps"], alloc)
        if node.op == "rope":
            h = out.shape[-1] // 2
            shape = out.shape[:-1] + (h,)
            full = [operand(v, addr, out.shape) for v in ins]  # type: ignore[arg-type]
            o = operand(out, addr, out.shape)

            def half(op: Any, hi: bool) -> Any:
                return ew.Operand(op.addr + (h * op.strides[-1] if hi else 0), op.strides)
            x0, x1 = half(full[0], False), half(full[0], True)
            try:
                return [(ew.source(k), ew.plan(k, shape, half(o, hi), [x0, x1, half(full[1], hi), half(full[2], hi)]))
                        for k, hi in (("rope_lo", False), ("rope_hi", True))]
            except ValueError as e:
                raise Unsupported(str(e)) from e
        if node.op in ("fill", "cast", "embedding", "index_copy", "sdpa", "assign"):
            return _lower_llm(node, addr, alloc)
        if node.op == "cat":
            parts = [(ew.Operand(addr(v), v.byte_strides()), v.shape) for v in ins if v is not None]
            return [(ew.source("copy"), ew.plan_cat(addr(out), parts, a["dim"]))]
    except ValueError as e:                     # kernel plan rejections (stride/size ranges, etc.)
        raise Unsupported(f"{node.op}: {e}") from e
    raise Unsupported(f"op {node.op}")


def check(node: Node) -> str | None:
    """Rejection reason knowable before recording (None if none). Rejections that need addresses come from lower as
    Unsupported."""
    try:
        lower(node, lambda v: 0x1000_0000 + v.offset * v.itemsize, lambda n, d: 0x2000_0000)
    except Unsupported as e:
        return str(e)
    return None


def _rows(v: Value, d: int) -> tuple[int, int] | None:
    """(outer stride, row stride) in bytes, viewing v as [outer, dim d, contiguous inner]. None if the inner part is
    not contiguous or the outer dims do not fold into a single stride."""
    inner = 1
    for i in range(v.ndim - 1, d, -1):
        if v.shape[i] != 1 and v.strides[i] != inner:
            return None
        inner *= v.shape[i]
    outer = [i for i in range(d) if v.shape[i] != 1]
    for x, y in zip(outer, outer[1:]):
        if v.strides[x] != v.strides[y] * v.shape[y]:
            return None
    return (v.strides[outer[-1]] * v.itemsize if outer else 0), v.strides[d] * v.itemsize


def _t4(v: Value, addr: Addr) -> Any:
    return at.T4(addr(v), v.shape, v.byte_strides())


def _lower_llm(node: Node, addr: Addr, alloc: Alloc) -> list[Step]:
    """LLM nodes: fill, cast, embedding, index_copy, sdpa, assign."""
    a, out, ins = node.attrs, node.outputs[0], node.inputs
    if node.op == "fill":
        return _eltwise("fill", out, [], addr, (ew.f32bits(a["value"]),))
    if node.op == "cast":
        return _eltwise("i64_to_f32", out, [ins[0]], addr, (ew.f32bits(2.0 ** 32),))  # type: ignore[list-item]
    if node.op == "embedding":
        w, idx = ins
        assert w is not None and idx is not None
        return [(ew.source("embedding"), ew.plan_embedding(addr(w), w.shape[0], w.shape[1], addr(idx), idx.numel,
                                                           addr(out)))]
    if node.op == "index_copy":
        x, idx, src = ins
        assert x is not None and idx is not None and src is not None
        d = a["dim"]
        rs = _rows(src, d)
        if rs is None:
            raise Unsupported("index_copy: inner dims of the source are not contiguous")
        inner = math.prod(out.shape[d + 1:])
        rows, outer = out.shape[d], math.prod(out.shape[:d])
        steps = [] if a.get("inplace") else _eltwise("copy", out, [x], addr)
        return steps + [(ew.source("index_copy"),
                         ew.plan_index_copy(addr(out), rows * inner * 4, inner * 4, rows, addr(src), rs[0], rs[1],
                                            outer, idx.numel, inner, addr(idx)))]
    if node.op == "sdpa":
        q, k, v, mask = ins
        assert q is not None and k is not None and v is not None
        return at.plan_sdpa(_t4(q, addr), _t4(k, addr), _t4(v, addr), addr(out), alloc, a["causal"], a["scale"],
                            _t4(mask, addr) if mask is not None else None, mask is not None and mask.dtype == "b8")
    src = ins[0]                                    # assign
    assert src is not None
    return _copy(out, src, addr)


def _copy(out: Value, src: Value, addr: Addr) -> list[Step]:
    """out (contiguous) = src (view). i64 is treated as two 32-bit elements."""
    if out.dtype != "i64":
        return _eltwise("copy", out, [src], addr)
    if out.numel == 0:
        return []
    shape = out.shape + (2,)
    st = operand(src, addr, out.shape).strides + (4,)
    return [(ew.source("copy"), ew.plan("copy", shape, ew.Operand(addr(out), ew.contiguous_strides(shape)),
                                        [ew.Operand(addr(src), st)]))]
