"""Attention: lowers scaled_dot_product_attention (including GQA) to two GEMMs and a row softmax.

- The rep (= Hq/Hkv) query heads that share key/value head g are adjacent in the contiguous [B, Hq, S, D] layout.
  So per key/value head there are two GEMMs: scores [rep·S, T] = Q_g @ K_gᵀ, output [rep·S, D] = P @ V_g
  (kernels/matmul.py). If rep·S <= gemv.MB_MAX (decoding), two fp32 GEMVs (kernels/gemv.plan_f32) replace the
  GEMMs: the general GEMM pads small M to 16 rows and packs the transposed Kᵀ, which cost 170 jobs per layer
  (514 ms per token for attention alone) in Qwen2.5-0.5B decoding.
- softmax kernel: dispatch (ceil(S/16), Hq, 1). Each lane owns one query row i and scans its score row three times
  (max -> exp sum -> normalize and write in place). Math is in base 2: z = x·scale·log2 e (+ mask·log2 e),
  p = 2^(z - m) / Σ. The causal mask is top-left aligned like torch (key j <= i) and masked entries are 0.
  Writes logsumexp (natural log, on scaled scores) to [B, Hq, S] (the second output of the CPU op).
- An additive (float) mask is taken as a view broadcast to [Hq, S, T] (stride 4 along T). For a bool mask the plan
  builds a 0/-inf float mask with where.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from . import eltwise as ew
from . import gemv
from .eltwise import _mul32, _Regs, f32bits
from .matmul import Alloc, Mat, Step, plan_mm, plan_mm_half
from .sgemm import END, FLAGS, Dispatch

LOG2E = math.log2(math.e)
LN2 = math.log(2)
# Key length limit. One softmax lane scans one query row's keys three times in sequence, so time grows with T, and
# 16 lanes read different rows, so with 8 workgroups running at once it is about 50x slower than alone (measured:
# masked T=1024 takes 52-70 ms). T=2048 takes about 140 ms. The plan rejects larger calls; the caller runs them on CPU.
T_MAX = 2048


def softmax_source(causal: bool, masked: bool, half: bool = False) -> str:
    """uniforms: S, T, score address, score row bytes, head bytes (S·row), scale·log2e, log2e, -inf, ln2,
    lse address, (if masked: mask address, mask row bytes, mask head bytes). Lane = query row i.
    With half (fp16 variant of standalone softmax, no causal or mask) scores are fp16: read the element address
    rounded down to a word, pick the half by address parity, and write 16-bit in the third scan (one store config
    per key at the end of the uniforms, T of them)."""
    if half and (causal or masked):
        raise ValueError("fp16 softmax supports only no causal and no mask")
    rg = _Regs()
    s_len, t_len, base, rowb, headb, cs, cl, ninf, ln2, lse = (rg.take() for _ in range(10))
    y, i, ic, row, lim, mrow, mx, sm, jrem, cnt, tmp = (rg.take() for _ in range(11))
    lines = [f"shr {y}, rf0, -16 ; nop", "shl r0, rf0, -16 ; nop", "shr r0, r0, -16 ; nop", "shl r0, r0, 4 ; nop",
             "eidx r1 ; nop", f"add {i}, r0, r1 ; nop"]
    lines += [f"nop ; nop ; ldunifrf.{r}" for r in (s_len, t_len, base, rowb, headb, cs, cl, ninf, ln2, lse)]
    lines += [f"sub r0, {s_len}, 1 ; nop", f"umin {ic}, {i}, r0 ; nop"]               # clamp reads to the last row
    lines += _mul32("r2", y, headb) + [f"add {row}, {base}, r2 ; nop", f"nop ; umul24 r0, {ic}, {rowb}",
                                       f"add {row}, {row}, r0 ; nop"]
    if masked:
        mbase, mrb, mhb = rg.take(), rg.take(), rg.take()
        lines += [f"nop ; nop ; ldunifrf.{r}" for r in (mbase, mrb, mhb)]
        lines += _mul32("r2", y, mhb) + [f"add {mrow}, {mbase}, r2 ; nop", f"nop ; umul24 r0, {ic}, {mrb}",
                                         f"add {mrow}, {mrow}, r0 ; nop"]
    # last key visible from this row
    lines.append(f"nop ; mov {lim}, {ic}" if causal else f"sub {lim}, {t_len}, 1 ; nop")
    lines.append(f"sub r0, {t_len}, 1 ; nop")
    lines.append(f"umin {lim}, {lim}, r0 ; nop")
    vals = rg.take()
    sh = rg.take() if half else ""
    es = 2 if half else 4

    def scan(label: str, consume: list[str]) -> list[str]:
        """Scans keys j = 0..T-1 one at a time. For each j: read the score (and mask), build z in r1, and run
        consume with the A flag set if j is masked. jrem = lim - j (negative means masked), pointers r2 (score),
        r3 (mask)."""
        body = [f"nop ; mov {cnt}, {t_len}", f"nop ; mov {jrem}, {lim}", f"nop ; mov r2, {row}"]
        if masked:
            body.append(f"nop ; mov r3, {mrow}")
        if half:
            body += [f"{label}:", "and tmua, r2, -4 ; nop", "and r0, r2, 2 ; nop", f"shl {sh}, r0, 3 ; nop",
                     "add r2, r2, 2 ; nop", "nop ; nop ; ldtmu.r1", f"shr r1, r1, {sh} ; nop", f"nop ; fmul r1, r1.l, {cs}"]
        else:
            body += [f"{label}:", "nop ; mov tmua, r2"]
            if masked:
                body.append("nop ; mov tmua, r3")
            body += ["add r2, r2, 4 ; nop", "nop ; nop ; ldtmu.r1", f"nop ; fmul r1, r1, {cs}"]
        if masked:
            body += ["add r3, r3, 4 ; nop", f"nop ; nop ; ldtmu.{vals}", f"nop ; fmul r0, {vals}, {cl}",
                     "fadd r1, r1, r0 ; nop"]
        body.append(f"or.pushn r0, {jrem}, {jrem} ; nop")              # A = masked key (jrem < 0)
        body += consume
        body += [f"sub {jrem}, {jrem}, 1 ; nop", f"sub.pushz {cnt}, {cnt}, 1 ; nop", f"b.anyna {label}",
                 "nop ; nop", "nop ; nop", "nop ; nop"]
        return body

    lines.append(f"nop ; mov {mx}, {ninf}")
    lines += scan("pmax", [f"nop ; mov.ifa r1, {ninf}", f"fmax {mx}, {mx}, r1 ; nop"])
    lines.append(f"nop ; mov {sm}, 0")
    expo = [f"fsub r1, r1, {mx} ; nop", "nop ; mov exp, r1", "nop ; nop", "nop ; nop", "nop ; mov r1, r4"]
    lines += scan("psum", [f"nop ; mov.ifa r1, {ninf}"] + expo + [f"fadd {sm}, {sm}, r1 ; nop"])
    # 1/Σ, logsumexp = (m + log2 Σ)·ln2
    inv = rg.take()
    lines += ["nop ; mov recip, " + sm, "nop ; nop", "nop ; nop", f"nop ; mov {inv}, r4",
              f"nop ; mov log, {sm}", "nop ; nop", "nop ; nop", f"fadd r0, r4, {mx} ; nop", f"nop ; fmul {tmp}, r0, {ln2}"]
    valid = f"sub.pushn r0, {i}, {s_len} ; nop"          # A = this lane's row exists
    # lse address: lse + (y·S + i)·4
    lines += [f"nop ; umul24 r0, {y}, {s_len}", f"add r0, r0, {i} ; nop", "shl r0, r0, 2 ; nop",
              f"add r0, {lse}, r0 ; nop", valid.replace("r0,", "r1,"), f"nop ; mov tmud, {tmp}",
              "nop ; mov.ifa tmua, r0"]
    # Third scan: write p = 2^(z - m)/Σ in place (masked keys get 0). The write pointer is tmp.
    store = (["nop ; fmov r1.l, r1", "nop ; mov tmud, r1", "sub r0, r2, 2 ; nop", "nop ; mov.ifa tmuau, r0"] if half
             else ["nop ; mov tmud, r1", f"sub r0, r2, {es} ; nop", "nop ; mov.ifa tmua, r0"])
    write = [f"nop ; mov.ifa r1, {ninf}"] + expo + [f"nop ; fmul r1, r1, {inv}", valid] + store
    lines += scan("pout", write)
    lines.append("tmuwt - ; nop")
    return "\n".join(lines) + "\n" + END


VARIANTS = [(c, m) for c in (False, True) for m in (False, True)]


@dataclass(frozen=True)
class T4:
    """[B, H, L, D] view. strides are in bytes."""
    addr: int
    shape: tuple[int, int, int, int]
    strides: tuple[int, int, int, int]

    def contiguous(self, es: int = 4) -> bool:
        return self.strides == ew.contiguous_strides(self.shape, es)


def _make_contiguous(t: T4, alloc: Alloc, es: int = 4) -> tuple[T4, list[Step]]:
    if t.contiguous(es) and t.addr % 4 == 0:
        return t, []
    addr = alloc(max(4, es * math.prod(t.shape)), None)
    dst = T4(addr, t.shape, ew.contiguous_strides(t.shape, es))
    if es == 2:
        return dst, ew.plan_half("copy", t.shape, ew.Operand(addr, dst.strides), [ew.Operand(t.addr, t.strides)])
    return dst, [(ew.source("copy"), ew.plan("copy", t.shape, ew.Operand(addr, dst.strides),
                                             [ew.Operand(t.addr, t.strides)]))]


def plan_sdpa(q: T4, k: T4, v: T4, out: int, alloc: Alloc, causal: bool = False, scale: float | None = None,
              mask: T4 | None = None, mask_bool: bool = False, lse: int = 0, half: bool = False) -> list[Step]:
    """Writes the attention result to contiguous out [B, Hq, S, Dv]. mask is a view broadcast to [B, Hq, S, T]
    (additive float, or with mask_bool a 1-byte bool where True means visible). If lse is nonzero, writes the
    [B, Hq, S] logsumexp there. With half, q, k, v, out and a float mask are fp16. Scores [rep·S, T] are produced in
    fp32 (sgemm_h_c32 or fp16-W GEMV), softmax runs in fp32, and P (fp32) @ V (fp16) gives fp16 output. A float fp16
    mask is converted to fp32 first."""
    b, hq, s, d = q.shape
    _, hkv, t, _ = k.shape
    dv = v.shape[3]
    if hq % hkv or k.shape[0] != b or v.shape[:3] != (b, hkv, t) or k.shape[3] != d:
        raise ValueError(f"attention shapes do not match: q {q.shape}, k {k.shape}, v {v.shape}")
    if b == 0 or hq == 0 or s == 0:
        return []
    if t > T_MAX or hq > ew.MAX_YZ or -(-s // 16) > ew.MAX_YZ:
        raise ValueError(f"attention keys {t} (limit {T_MAX}), query heads {hq}, queries {s}: exceeds dispatch limits")
    scale = 1 / math.sqrt(d) if scale is None else scale
    rep = hq // hkv
    small = rep * s <= gemv.MB_MAX              # few query rows per head group (decoding): GEMV instead of general GEMM
    es = 2 if half else 4
    q32 = 0
    if half and small and t:                    # small decode queries: one fp32 contiguous copy, not per group
        q32 = alloc(b * hq * s * d * 4, None)
        steps = [(ew.source("h2f"), ew.plan("h2f", q.shape, ew.Operand(q32, ew.contiguous_strides(q.shape)),
                                            [ew.Operand(q.addr, q.strides)]))]
    else:
        q, steps = _make_contiguous(q, alloc, es)
    lse_buf = lse or alloc(max(4, b * hq * s * 4), None)
    scores = alloc(hq * s * t * 4 + 64, None) if t else 0
    for bi in range(b):
        o_b = out + bi * hq * s * dv * es
        if t == 0:                                           # no keys: output 0 (torch gives NaN, but it is undefined)
            o_all = ew.Operand(o_b, (es,))
            steps += (ew.plan_half("fill", (hq * s * dv,), o_all, [], (0,)) if half else
                      [(ew.source("fill"), ew.plan("fill", (hq * s * dv,), o_all, [], (0,)))])
            continue
        for g in range(hkv):
            qg = Mat(q.addr + bi * q.strides[0] + g * rep * q.strides[1], rep * s, d, d * es, es)  # unused (fp16 decode)
            ka = k.addr + bi * k.strides[0] + g * k.strides[1]
            kt = Mat(ka, d, t, k.strides[3], k.strides[2])               # Kᵀ: rows = d, cols = t
            sc = Mat(scores + g * rep * s * t * 4, rep * s, t, t * 4, 4)
            if small:                                       # decoding: scores = Q_g·K_gᵀ as a GEMV with lane = key t
                xg = q32 + (bi * hq + g * rep) * s * d * 4 if half else qg.addr
                steps += gemv.plan_f32(xg, rep * s, d, d * 4, ka, k.strides[2], k.strides[3], t,
                                       sc.addr, t * 4, alloc, w_half=half)
            elif half:
                steps += plan_mm_half(qg, kt, sc, alloc, c32=True)
            else:
                steps += plan_mm(qg, kt, sc, alloc)
        m_args: list[int] = []
        if mask is not None:
            mb = mask.addr + bi * mask.strides[0]
            mstr = mask.strides
            if mask_bool or half or mstr[3] != 4:
                # build a [Hq, S, T] float mask (for bool: where(m, 0, -inf))
                madd = alloc(hq * s * t * 4, None)
                dst = ew.Operand(madd, ew.contiguous_strides((hq, s, t)))
                src = ew.Operand(mb, mstr[1:])
                if mask_bool:
                    zero = alloc(4, b"\x00" * 4)
                    ninf = alloc(4, f32bits(float("-inf")).to_bytes(4, "little"))
                    steps.append((ew.source("where"), ew.plan("where", (hq, s, t), dst,
                                                              [src, ew.Operand(zero, (0, 0, 0)),
                                                               ew.Operand(ninf, (0, 0, 0))])))
                else:                                       # float mask (fp16 is converted to fp32)
                    name = "h2f" if half else "copy"
                    steps.append((ew.source(name), ew.plan(name, (hq, s, t), dst, [src])))
                mb, mstr = madd, (0, s * t * 4, t * 4, 4)
            m_args = [mb, mstr[2], mstr[1]]
        uni = [s, t, scores, t * 4, s * t * 4, f32bits(scale * LOG2E), f32bits(LOG2E), f32bits(float("-inf")),
               f32bits(LN2), lse_buf + bi * hq * s * 4] + m_args
        steps.append((softmax_source(causal, mask is not None),
                      [Dispatch((-(-s // 16), hq, 1), 16, 16, FLAGS, uni)]))
        for g in range(hkv):
            p = Mat(scores + g * rep * s * t * 4, rep * s, t, t * 4, 4)
            va = v.addr + bi * v.strides[0] + g * v.strides[1]
            o_g = o_b + g * rep * s * dv * es
            if small:                                       # decoding: output = P_g·V_g as a GEMV with lane = dimension
                steps += gemv.plan_f32(p.addr, rep * s, t, t * 4, va, v.strides[3], v.strides[2], dv, o_g, dv * es,
                                       alloc, w_half=half, out_half=half)
            elif half:
                steps += plan_mm_half(p, Mat(va, t, dv, v.strides[2], v.strides[3]),
                                      Mat(o_g, rep * s, dv, dv * 2, 2), alloc, a32=True)
            else:
                steps += plan_mm(p, Mat(va, t, dv, v.strides[2], v.strides[3]), Mat(o_g, rep * s, dv, dv * 4, 4),
                                 alloc)
    return steps



def plan_softmax(src: ew.Operand, shape: tuple[int, ...], out: int, alloc: Alloc, rows_max: int = 16 * ew.MAX_YZ,
                 half: bool = False) -> list[Step]:
    """Softmax over the last dimension (aten._softmax). src is an operand with byte strides for shape, out is
    contiguous fp32 [rows, T]. Copies src to out (the copy uses the collapsed shape, like [rows, T]), then the row
    softmax kernel above (scale 1, no mask or causal) computes in place. The logsumexp the kernel always writes
    goes to a scratch buffer and is discarded. Rows are issued in chunks of rows_max (dispatch limit 16·MAX_YZ).
    Empty input issues nothing (with row length 0 the kernel scan never ends). With half, src and out are fp16
    (fp16 copy, kernel softmax_h)."""
    if not shape:
        raise ValueError("softmax: 0-dim")
    t, rows = shape[-1], math.prod(shape[:-1])
    if t > T_MAX:
        raise ValueError(f"softmax row length {t} (limit {T_MAX})")
    if rows_max <= 0 or rows_max % 16 or rows_max > 16 * ew.MAX_YZ:
        raise ValueError(f"rows_max {rows_max}")
    if rows == 0 or t == 0:
        return []
    # collapse first (size-1 dims, contiguous outer dims) so the stride limit (2^24) check is not hit on the raw shape
    es = 2 if half else 4
    cshape, (cs, co) = ew.collapse(tuple(shape), [src.strides, ew.contiguous_strides(tuple(shape), es)])
    if half:
        steps = ew.plan_half("copy", tuple(cshape), ew.Operand(out, tuple(co)), [ew.Operand(src.addr, tuple(cs))])
    else:
        steps = [(ew.source("copy"), ew.plan("copy", tuple(cshape), ew.Operand(out, tuple(co)),
                                             [ew.Operand(src.addr, tuple(cs))]))]
    lse = alloc(min(rows, rows_max) * 4 + 64, None)
    dispatches = []
    for r0 in range(0, rows, rows_max):
        s = min(rows_max, rows - r0)
        uni = [s, t, out + r0 * t * es, t * es, s * t * es, f32bits(LOG2E), f32bits(LOG2E), f32bits(float("-inf")),
               f32bits(LN2), lse] + ([ew.CFG_U16_STORE] * t if half else [])
        dispatches.append(Dispatch((-(-s // 16), 1, 1), 16, 16, FLAGS, uni))
    steps.append((softmax_source(False, False, half), dispatches))
    return steps

SOURCES = {f"attention/softmax{'_causal' if c else ''}{'_mask' if m else ''}.qasm": (lambda c=c, m=m: softmax_source(c, m))
           for c, m in VARIANTS}
SOURCES["attention/softmax_h.qasm"] = lambda: softmax_source(False, False, True)
