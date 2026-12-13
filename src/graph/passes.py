"""Graph transforms (the share of fusion that G handles). optimize(g) calls them in order.

- fold_batchnorm: folds a batch norm right after a convolution into the conv weight and bias.
  The folded weights are computed with existing kernels, no host math:
    s  = batchnorm(1; mean 0, var, γ, β 0) = γ/√(var+ε)      [cout]
    w' = w · s (per output channel)
    b' = batchnorm(b or 0; mean, var, γ, β) = (b − mean)·s + β
  All inputs of these nodes are weights, so they become prepare nodes and run once at record time.
- fuse_add: folds int8 conv result + residual (skip connections in mobilenet_v2, resnet) into that conv's epilogue
  (the residual is a fourth input, added before clamping). Removes the add pass and its job. Same addition order,
  so the result is bit-identical.
- fuse_clamp: folds a ReLU/ReLU6 (hardtanh) right after a conv, int8 conv or int8 linear into that node's epilogue
  clamp (attrs lo, hi). For int8 the igemm epilogue clamps, for depthwise the bias-add pass does, and other convs get
  one in-place hardtanh pass after the GEMM. Bit-identical to running them separately (same fmax → fmin order).
- fuse_quant: when a depthwise conv (3x3 only) result is read only by one 1x1 stride 1 int8 conv, the depthwise
  quantizes to int8 straight from its epilogue into that conv's input B [N, K16, N32]. Removes the fp32 intermediate
  and the quant_i8 pass. Quantization order matches quant_i8, so the result is bit-identical.
- inplace_index_copy: turns a static KV cache update (index_copy, then write back into its input) into an in-place
  update of the input.
- fuse_rmsnorm: replaces RMSNorm (square, mean, add, rsqrt, mul, mul: 7 jobs) with one rmsnorm node (one job).
- fuse_rope: replaces rotary position encoding (mul, neg, cat, mul, add) with one rope node (two jobs). Bit-identical.
- sdpa_gqa: passes the original KV heads to sdpa instead of keys/values expanded by repeat_kv (removes the copy jobs).
- dce: removes nodes that do not reach an output (nodes that write graph inputs are kept).
- mark_prepare: marks nodes whose inputs are all param/const (or values derived only from them) as prepare nodes.
"""

from __future__ import annotations

import math
import struct
from typing import Any

from .ir import NO_CLAMP, Graph, Node, Storage, Value
from .lower import conv


def static_storages(g: Graph) -> set[Storage]:
    """Storages that do not change between calls: param, const, and outputs of nodes computed only from them."""
    static = {v.storage for v in g.params}
    static |= {v.storage for n in g.nodes for v in n.inputs if v is not None and v.storage.kind == "const"}
    for n in g.nodes:
        if all(v is None or v.storage in static for v in n.inputs):
            static |= {o.storage for o in n.outputs}
    return static


def fold_batchnorm(g: Graph) -> int:
    prod, users = g.producers(), g.users()
    outs = {v.storage for v in g.outputs}
    static = static_storages(g)
    folded = 0
    for bn in [n for n in g.nodes if n.op == "batchnorm"]:
        x = bn.inputs[0]
        assert x is not None
        c = prod.get(x.storage)
        if c is None or c.op != "conv2d" or x is not c.outputs[0] or x.storage in outs \
                or len(users.get(x.storage, [])) != 1:
            continue
        params = [v for v in [*c.inputs[1:], *bn.inputs[1:]] if v is not None]
        if not all(v.storage in static for v in params):
            continue
        _, gamma, beta, mean, var = bn.inputs
        w, b = c.inputs[1], c.inputs[2]
        assert gamma is not None and beta is not None and mean is not None and var is not None and w is not None
        eps, cout = bn.attrs["eps"], w.shape[0]
        mark = len(g.nodes)
        zeros = g.scalar(0.0, (cout,))
        s = g.batchnorm(g.scalar(1.0, (1, cout)), gamma, zeros, zeros, var, eps)
        w2 = g.mul(w, g.expand(g.reshape(s, (cout, 1, 1, 1)), w.shape))
        b0 = g.reshape(b, (1, cout)) if b is not None else g.scalar(0.0, (1, cout))
        b2 = g.batchnorm(b0, gamma, beta, mean, var, eps)
        new = g.nodes[mark:]
        del g.nodes[mark:]
        at = g.nodes.index(c)
        g.nodes[at:at] = new                    # prepare nodes go before the conv (keeps topological order)
        c.inputs = [c.inputs[0], w2, g.reshape(b2, (cout,))]
        c.outputs = bn.outputs                  # the conv writes straight into the batch norm's output
        g.nodes.remove(bn)
        folded += 1
    return folded


CLAMP_PRODUCERS = ("conv2d", "qconv2d", "qlinear")


def fuse_clamp(g: Graph) -> int:
    prod, users = g.producers(), g.users()
    outs = {v.storage for v in g.outputs}
    fused = 0
    for u in [n for n in g.nodes if n.op == "unary" and n.attrs["fn"] in ("relu", "hardtanh")]:
        x = u.inputs[0]
        assert x is not None
        p = prod.get(x.storage)
        if p is None or p.op not in CLAMP_PRODUCERS or x is not p.outputs[0] or x.storage in outs \
                or len(users.get(x.storage, [])) != 1 or {k: p.attrs[k] for k in NO_CLAMP} != NO_CLAMP:
            continue
        lo, hi = (0.0, math.inf) if u.attrs["fn"] == "relu" else (u.attrs["lo"], u.attrs["hi"])
        p.attrs.update(lo=float(lo), hi=float(hi))
        p.outputs = u.outputs                   # writes straight into the clamp's output
        g.nodes.remove(u)
        fused += 1
    return fused


def fuse_add(g: Graph) -> int:
    """Folds conv result + residual (add, alpha 1) into the int8 conv epilogue: qconv2d takes the residual as a fourth
    input and writes straight into the add's output. The conv result must be used only by that add (and not be a graph
    output) and have no clamp yet; the residual must be contiguous fp32 of the same shape and be produced before the
    conv (it is read at the conv's position). If both sides qualify, the later conv is chosen (resnet downsample).
    Runs before fuse_clamp: a following ReLU clamps after the add."""
    fused = 0
    for add in [n for n in g.nodes if n.op == "binary" and n.attrs["fn"] == "add" and n.attrs["alpha"] == 1.0]:
        prod, users = g.producers(), g.users()
        outs = {v.storage for v in g.outputs}
        order = {n: i for i, n in enumerate(g.nodes)}
        best = None
        for x, r in (add.inputs, add.inputs[::-1]):
            assert x is not None and r is not None
            p = prod.get(x.storage)
            if p is None or p.op != "qconv2d" or len(p.inputs) != 3 or x is not p.outputs[0] or x.storage in outs \
                    or len(users.get(x.storage, [])) != 1 or {k: p.attrs[k] for k in NO_CLAMP} != NO_CLAMP \
                    or r.shape != x.shape or r.dtype != "f32" or not r.is_contiguous():
                continue
            rp = prod.get(r.storage)
            if rp is not None and order[rp] >= order[p]:
                continue
            # cannot move if a node between the conv and the add touches the residual or the add's output storage
            between = g.nodes[order[p] + 1:order[add]]
            touched = {v.storage for n in between for v in (*n.outputs, *(i for i in n.inputs if i is not None))}
            if add.outputs[0].storage in touched or any(r.storage is v.storage for n in between for v in n.outputs):
                continue
            if best is None or order[p] > order[best[0]]:
                best = (p, r)
        if best is None:
            continue
        p, r = best
        p.inputs.append(r)
        p.outputs = add.outputs
        g.nodes.remove(add)
        fused += 1
    return fused


def _depthwise(n: Node) -> bool:
    x, w = n.inputs[0], n.inputs[1]
    assert x is not None and w is not None
    return conv.is_depthwise(x.shape[1], w.shape[0], n.attrs["groups"], w.shape[2], w.shape[3], n.attrs["stride"])


def _kernel_size(n: Node) -> int:
    w = n.inputs[1]
    assert w is not None
    return w.shape[2]


def fuse_quant(g: Graph) -> int:
    prod, users = g.producers(), g.users()
    outs = {v.storage for v in g.outputs}
    fused = 0
    for q in [n for n in g.nodes if n.op == "qconv2d" and not n.attrs["pre"]]:
        a = q.attrs
        if (a["kh"], a["kw"], a["stride"], a["pad"]) != (1, 1, 1, 0):
            continue
        x = q.inputs[0]
        assert x is not None
        p = prod.get(x.storage)
        if p is None or p.op != "conv2d" or not _depthwise(p) or not conv.fuses_quant(_kernel_size(p)) \
                or x is not p.outputs[0] or x.storage in outs \
                or len(users.get(x.storage, [])) != 1 or p.attrs["quant"] is not None:
            continue
        n, c, h, w = x.shape
        b = g._new("temp", (n, -(-c // 16) * 16, -(-(h * w) // 32) * 32), "i8", g._name("qb"))
        p.attrs["quant"] = (a["inv_sx"], a["zp"])
        p.outputs = [b]
        q.inputs[0] = b
        a["pre"] = True
        fused += 1
    return fused


def inplace_index_copy(g: Graph) -> int:
    """Rewrites an assign that writes index_copy(x, ...) back into x (index_copy_ on a static KV cache) so index_copy
    updates x in place. Removes the full copy of x and the write-back copy. Only when nothing but index_copy reads the
    old value of x."""
    done = 0
    for asg in [n for n in g.nodes if n.op == "assign"]:
        prod, users = g.producers(), g.users()
        dst, src = asg.outputs[0], asg.inputs[0]
        assert src is not None
        p = prod.get(src.storage)
        if p is None or p.op != "index_copy" or src is not p.outputs[0]:
            continue
        x = p.inputs[0]
        assert x is not None
        if x.storage is not dst.storage or any(n is not p for n in users.get(dst.storage, [])):
            continue
        old = src.storage
        for v in [*(v for n in g.nodes for v in (*n.inputs, *n.outputs) if v is not None), *g.outputs]:
            if v.storage is old:
                v.storage = dst.storage
        p.attrs["inplace"] = True
        g.nodes.remove(asg)
        done += 1
    return done


def _same_view(a: Value, b: Value) -> bool:
    return a.storage is b.storage and a.shape == b.shape and a.strides == b.strides and a.offset == b.offset


def _rot_source(g: Graph, r: Value) -> Value | None:
    """If r is cat([neg(second half of x), first half of x], last dim), returns x (full view)."""
    prod = g.producers()
    cat = prod.get(r.storage)
    if cat is None or cat.op != "cat" or len(cat.inputs) != 2 or cat.attrs["dim"] != r.ndim - 1:
        return None
    neg, lo = (prod.get(cat.inputs[0].storage) if cat.inputs[0] is not None else None), cat.inputs[1]
    if neg is None or neg.op != "unary" or neg.attrs["fn"] != "neg" or lo is None:
        return None
    hi = neg.inputs[0]
    assert hi is not None
    h = lo.shape[-1]
    if hi.storage is not lo.storage or hi.shape != lo.shape or hi.strides != lo.strides or \
            hi.offset != lo.offset + h * lo.strides[-1]:
        return None
    return Value(lo.storage, lo.shape[:-1] + (2 * h,), lo.dtype, lo.strides, lo.offset, lo.name + "_full")


def fuse_rope(g: Graph) -> int:
    """Replaces add(mul(x, cos), mul(rotate_half(x), sin)) (transformers apply_rotary_pos_emb) with one rope node.
    Same rounding for the two multiplies and the add, so the result is bit-identical. dce removes leftover
    mul/neg/cat."""
    done = 0
    for add in [n for n in g.nodes if n.op == "binary" and n.attrs["fn"] == "add" and n.attrs["alpha"] == 1.0]:
        prod = g.producers()
        muls = [prod.get(v.storage) for v in add.inputs if v is not None]
        if len(muls) != 2 or any(m is None or m.op != "binary" or m.attrs["fn"] != "mul" for m in muls):
            continue
        found = None
        for m1, m2 in (muls, muls[::-1]):
            for r, sin in (m2.inputs, m2.inputs[::-1]):
                x = _rot_source(g, r) if r is not None else None
                if x is None:
                    continue
                for xv, cos in (m1.inputs, m1.inputs[::-1]):
                    if xv is not None and _same_view(xv, x) and cos is not None and sin is not None:
                        found = (xv, cos, sin)
        if found is None or add.outputs[0].shape != found[0].shape:
            continue
        x, cos, sin = found
        if x.dtype != "f32" or cos.dtype != "f32" or sin.dtype != "f32":
            continue
        g.nodes[g.nodes.index(add)] = Node("rope", [x, cos, sin], add.outputs)
        done += 1
    return done


def _scalar_const(v: Value) -> float | None:
    """The value, if v is a view expanding a single f32 constant."""
    if v.storage.kind != "const" or v.dtype != "f32" or v.storage.data is None or len(v.storage.data) != 4:
        return None
    return struct.unpack("<f", v.storage.data)[0]


def fuse_rmsnorm(g: Graph) -> int:
    """Replaces mul(w, mul(x, rsqrt(add(mean(square(x), last dim, keepdim), eps)))) (transformers RMSNorm) with one
    rmsnorm node. Multiply order is the same; only the mean is sum·(1/n) instead of sum/n. dce removes the rest."""
    done = 0
    for m2 in [n for n in g.nodes if n.op == "binary" and n.attrs["fn"] == "mul"]:
        prod = g.producers()

        def node_of(v: Value | None, op: str, fn: str | None = None) -> Node | None:
            n = prod.get(v.storage) if v is not None else None
            return n if n is not None and n.op == op and (fn is None or n.attrs.get("fn") == fn) else None
        found = None
        for w, y in (m2.inputs, m2.inputs[::-1]):
            m1 = node_of(y, "binary", "mul")
            if m1 is None or w is None or w.ndim != 1:
                continue
            for x, r in (m1.inputs, m1.inputs[::-1]):
                rs = node_of(r, "unary", "rsqrt")
                ad = node_of(rs.inputs[0], "binary", "add") if rs is not None else None
                if ad is None or ad.attrs["alpha"] != 1.0 or x is None:
                    continue
                for mv, ev in (ad.inputs, ad.inputs[::-1]):
                    eps = _scalar_const(ev) if ev is not None else None
                    mn = node_of(mv, "mean")
                    sq = node_of(mn.inputs[0], "unary", "square") if mn is not None else None
                    if eps is None or sq is None or mn is None or mn.attrs["dims"] != (x.ndim - 1,) or \
                            mv is None or mv.shape != x.shape[:-1] + (1,):
                        continue
                    sx = sq.inputs[0]
                    if sx is not None and _same_view(sx, x) and w.shape == (x.shape[-1],):
                        found = (x, w, eps)
        if found is None or m2.outputs[0].shape != found[0].shape:
            continue
        x, w, eps = found
        g.nodes[g.nodes.index(m2)] = Node("rmsnorm", [x, w], m2.outputs, {"eps": eps})
        done += 1
    return done


def sdpa_gqa(g: Graph) -> int:
    """If sdpa's keys/values are KV heads repeated rep times by a copy (transformers repeat_kv: unsqueeze → expand →
    clone → reshape), passes the original KV heads from before the copy instead (the kernel supports GQA). The copy
    jobs go away and decode attention computes rep query rows per head group at once. If a node other than sdpa reads
    the copy, that input is kept; otherwise dce removes the copy."""
    done = 0
    prod = g.producers()
    for n in [n for n in g.nodes if n.op == "sdpa"]:
        q = n.inputs[0]
        assert q is not None
        new: list[Value] = []
        for v in n.inputs[1:3]:
            assert v is not None
            p = prod.get(v.storage)
            src = p.inputs[0] if p is not None and p.op == "copy" else None
            if src is None or v.ndim != 4 or not v.is_contiguous() or v.offset or src.ndim != 5 or src.strides[2] != 0 \
                    or src.shape[1] * src.shape[2] != v.shape[1] or (src.shape[0], *src.shape[3:]) != (v.shape[0], *v.shape[2:]):
                break
            b_, hkv, _, t, d = src.shape
            st = src.strides
            new.append(Value(src.storage, (b_, hkv, t, d), src.dtype, (st[0], st[1], st[3], st[4]), src.offset,
                             v.name + "_gqa"))
        if len(new) == 2 and new[0].shape[1] == new[1].shape[1] and q.shape[1] % new[0].shape[1] == 0:
            n.inputs[1], n.inputs[2] = new
            done += 1
    return done


def dce(g: Graph) -> int:
    """Removes nodes that do not reach an output. Keeps nodes that write graph inputs (assign, in-place index_copy)."""
    live = {v.storage for v in g.outputs}
    keep: list[Node] = []
    for n in reversed(g.nodes):
        if any(o.storage in live or o.storage.kind == "input" for o in n.outputs):
            keep.append(n)
            live |= {v.storage for v in n.inputs if v is not None}
    removed = len(g.nodes) - len(keep)
    g.nodes = list(reversed(keep))
    return removed


def mark_prepare(g: Graph) -> int:
    static = static_storages(g)
    for n in g.nodes:
        writes_input = any(o.storage.kind == "input" for o in n.outputs)     # must be rewritten on every call
        n.prepare = not writes_input and all(v is None or v.storage in static for v in n.inputs)
    return sum(n.prepare for n in g.nodes)


def optimize(g: Graph) -> dict[str, Any]:
    """Default transform order. Returns counts of what each pass did (for reporting)."""
    report = {"batchnorm_folded": fold_batchnorm(g), "add_fused": fuse_add(g), "clamp_fused": fuse_clamp(g),
              "quant_fused": fuse_quant(g), "index_copy_inplace": inplace_index_copy(g), "sdpa_gqa": sdpa_gqa(g), "rope_fused": fuse_rope(g),
              "rmsnorm_fused": fuse_rmsnorm(g),
              "dead_removed": dce(g)}
    report["prepare_nodes"] = mark_prepare(g)
    return report
