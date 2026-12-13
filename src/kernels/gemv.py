"""Weight-only int8 matrix-vector product: Y[m, n] = (Σ_k X[m, k]·Wq[n, k])·s[n] + b[n].

LLM decoding (M = 1) reads each weight once for a single multiply, so it is memory-bandwidth bound. The int8 weights are
therefore read directly instead of being expanded to fp32 first (fp32 would read 4x as much).
- One lane owns one output row n (workgroup = 16 rows). Each lane reads Wq[n, k..k+3] as one 32-bit word, unpacks the
  four bytes with sign via shifts, and converts them with itof. There is no cross-lane reduction.
- Weights are stored packed as Wp[N16/16, K/4, 16, 4] (pack_wo): the same word of 16 rows is contiguous, so one read is
  a single 64-byte line and a workgroup reads K·16 bytes sequentially. Reading row-major Wq directly made the 16 lanes
  touch 16 different lines and topped out at 1.2 GB/s on Qwen shapes.
- X is the same for all lanes, so it comes through the uniform stream (`ldunifa`). Computing mb rows at once uses each
  weight word mb times (prefill). X must then be in [K/4, mb, 4] order, so the plan transposes it once (X as is for
  mb = 1).
- Weight words are requested WORDS ahead (≤ 8 words outstanding). Requests past the end read the next block or the
  slack at the buffer end (TAIL) and are discarded at the end (there is no address clamp instruction).
- Sums are accumulated in fp32 in k order. Epilogue is acc·s[n] + b[n] (separate multiply, then add).
"""

from __future__ import annotations


from . import eltwise as ew
from .eltwise import _Regs
from .matmul import Alloc, Step
from .sgemm import END, FLAGS, Dispatch

WORDS = 8               # weight words requested ahead (outstanding read limit)
UNROLL = 4              # words unrolled per loop iteration (K is a multiple of 4·UNROLL = 16)
MB_MAX = 8              # X rows computed at once


def wo_source(mb: int) -> str:
    """uniform: X address (uniform stream, [K/4, mb, 4]), word count (K/4), Wp address, row-block bytes (16·K),
    scale address, bias address, bias stride (4, or a single zero word and 0 if none), output address, output row
    bytes, valid row count N."""
    if not 1 <= mb <= MB_MAX:
        raise ValueError(f"mb {mb}")
    rg = _Regs()
    xaddr, words, wbase, kb, sc, bias, bstep, out, ldy, nrows = (rg.take() for _ in range(10))
    n, wp, cnt, c64 = rg.take(), rg.take(), rg.take(), rg.take()
    acc = [rg.take() for _ in range(mb)]
    wf = [rg.take() for _ in range(4)]
    lines = [f"nop ; nop ; ldunifrf.{r}" for r in (xaddr, words, wbase, kb, sc, bias, bstep, out, ldy, nrows)]
    lines += ["shl r0, rf0, -16 ; nop", "shr r0, r0, -16 ; nop", "shl r0, r0, 4 ; nop",
              "eidx r1 ; nop", f"add {n}, r0, r1 ; nop",                      # n = 16·workgroup + lane
              f"nop ; mov unifa, {xaddr}",
              "shl r0, rf0, -16 ; nop", "shr r0, r0, -16 ; nop",            # block g
              f"nop ; umul24 r0, r0, {kb}", f"add {wp}, {wbase}, r0 ; nop",
              "shl r1, r1, 2 ; nop", f"add {wp}, {wp}, r1 ; nop",              # + lane·4
              f"nop ; mov {cnt}, {words}", "nop ; mov r0, 8", f"shl {c64}, r0, 3 ; nop"]
    lines += [f"nop ; mov {a}, 0" for a in acc]
    for _ in range(WORDS):                                                    # prefetch
        lines.append(f"add {wp}, {wp}, {c64} ; mov tmua, {wp}")

    def word() -> list[str]:
        out = ["nop ; nop ; ldtmu.r0",
               f"add {wp}, {wp}, {c64} ; mov tmua, {wp}",
               "shl r1, r0, -8 ; nop", "asr r1, r1, -8 ; nop", f"itof {wf[0]}, r1 ; nop",
               "shl r1, r0, -16 ; nop", "asr r1, r1, -8 ; nop", f"itof {wf[1]}, r1 ; nop",
               "shl r1, r0, 8 ; nop", "asr r1, r1, -8 ; nop", f"itof {wf[2]}, r1 ; nop",
               "asr r1, r0, -8 ; nop", f"itof {wf[3]}, r1 ; nop ; ldunifa"]
        # 4·mb x values in turn: each instruction adds the previous product and issues the next
        # (the ldunifa result lands in the next instruction's r5)
        seq = [(m, j) for m in range(mb) for j in range(4)]
        prev = None
        for i, (m, j) in enumerate(seq):
            sig = " ; ldunifa" if i + 1 < len(seq) else ""
            add = "nop" if prev is None else f"fadd {acc[prev[0]]}, {acc[prev[0]]}, r{2 + prev[1] % 2}"
            out.append(f"{add} ; fmul r{2 + i % 2}, r5, {wf[j]}{sig}")
            prev = (m, i)
        out.append(f"fadd {acc[prev[0]]}, {acc[prev[0]]}, r{2 + prev[1] % 2} ; nop")
        return out

    lines.append("loop:")
    for _ in range(UNROLL):
        lines += word()
    lines += [f"sub.pushz {cnt}, {cnt}, {UNROLL} ; nop", "b.anyna loop", "nop ; nop", "nop ; nop", "nop ; nop"]
    lines += ["nop ; nop ; ldtmu.r0"] * WORDS                                 # words requested past the end
    # epilogue: acc·s[n] + b[n], only valid lanes write
    lines += [f"sub r1, {nrows}, 1 ; nop", f"umin r1, {n}, r1 ; nop",             # spare lanes read the last row
              "shl r0, r1, 2 ; nop", f"add r0, {sc}, r0 ; nop", "nop ; mov tmua, r0",
              f"nop ; umul24 r1, r1, {bstep}", f"add r1, {bias}, r1 ; nop", "nop ; mov tmua, r1",
              f"shl r0, {n}, 2 ; nop", f"add {out}, {out}, r0 ; nop",
              "nop ; nop ; ldtmu.r2", "nop ; nop ; ldtmu.r3"]                   # r2 = s, r3 = b
    for m in range(mb):
        lines += [f"nop ; fmul r0, {acc[m]}, r2", "fadd r0, r0, r3 ; nop", "nop ; mov tmud, r0",
                  f"sub.pushn r1, {n}, {nrows} ; nop", f"nop ; mov.ifa tmua, {out}", f"add {out}, {out}, {ldy} ; nop"]
    lines.append("tmuwt - ; nop")
    return "\n".join(lines) + "\n" + END


TAIL = WORDS * 64       # slack after packed weights (how far the last block prefetches past the end)


def packed_bytes(n: int, k: int) -> int:
    """Packed weight buffer size (including TAIL)."""
    return -(-n // 16) * 16 * k + TAIL


def pack_wo(wq: "np.ndarray") -> "np.ndarray":  # type: ignore[name-defined]  # noqa: F821
    """Row-major int8 [N, K] → packed layout [N16/16, K/4, 16, 4] (spare rows 0) + TAIL zero bytes, 1-D. Reference only
    (the driver packs the same way with torch)."""
    import numpy as np
    n, k = wq.shape
    w = np.zeros((-(-n // 16) * 16, k), np.int8)
    w[:n] = wq
    return np.concatenate([w.reshape(-1, 16, k // 4, 4).transpose(0, 2, 1, 3).reshape(-1), np.zeros(TAIL, np.int8)])


def f32_source(mb: int) -> str:
    """fp32 matrix-vector product (decode attention): Y[m, n] = Σ_k X[m, k]·W(n, k), W(n, k) = W + n·sn + k·sk (bytes).
    Lane = n (workgroup = 16 n), X is the uniform stream [K, mb] (mb values per k). Elements are read one at a time
    (WORDS outstanding), clamped to the lane's last element address so nothing past the end is read. Spare lanes
    (n ≥ N) read the last n and do not write.
    uniform: X address, K, W address, sn, sk, output address, output row bytes (m stride), N."""
    if not 1 <= mb <= MB_MAX:
        raise ValueError(f"mb {mb}")
    rg = _Regs()
    xaddr, kk, wbase, sn, sk, out, ldy, nrows = (rg.take() for _ in range(8))
    n, wp, wend, cnt = rg.take(), rg.take(), rg.take(), rg.take()
    acc = [rg.take() for _ in range(mb)]
    lines = [f"nop ; nop ; ldunifrf.{r}" for r in (xaddr, kk, wbase, sn, sk, out, ldy, nrows)]
    lines += ["shl r0, rf0, -16 ; nop", "shr r0, r0, -16 ; nop", "shl r0, r0, 4 ; nop",
              "eidx r1 ; nop", f"add {n}, r0, r1 ; nop",
              f"nop ; mov unifa, {xaddr}",
              f"sub r1, {nrows}, 1 ; nop", f"umin r0, {n}, r1 ; nop",            # spare lanes use the last n
              f"nop ; umul24 r0, r0, {sn}", f"add {wp}, {wbase}, r0 ; nop",
              f"sub r1, {kk}, 1 ; nop", f"nop ; umul24 r1, r1, {sk}", f"add {wend}, {wp}, r1 ; nop",
              f"nop ; mov {cnt}, {kk}"]
    lines += [f"nop ; mov {a}, 0" for a in acc]
    for _ in range(WORDS):
        lines += [f"umin r0, {wp}, {wend} ; nop", f"add {wp}, {wp}, {sk} ; mov tmua, r0"]
    lines.append("loop:")
    lines += ["nop ; nop ; ldtmu.r2", f"umin r0, {wp}, {wend} ; nop",
              f"add {wp}, {wp}, {sk} ; mov tmua, r0 ; ldunifa"]
    for m in range(mb):                     # ldunifa result lands in the next instruction's r5
        sig = " ; ldunifa" if m + 1 < mb else ""
        lines += [f"nop ; fmul r1, r5, r2{sig}", f"fadd {acc[m]}, {acc[m]}, r1 ; nop"]
    lines += [f"sub.pushz {cnt}, {cnt}, 1 ; nop", "b.anyna loop", "nop ; nop", "nop ; nop", "nop ; nop"]
    lines += ["nop ; nop ; ldtmu.r0"] * WORDS
    lines += [f"shl r0, {n}, 2 ; nop", f"add {out}, {out}, r0 ; nop"]
    for m in range(mb):
        lines += [f"nop ; mov tmud, {acc[m]}", f"sub.pushn r1, {n}, {nrows} ; nop", f"nop ; mov.ifa tmua, {out}",
                  f"add {out}, {out}, {ldy} ; nop"]
    lines.append("tmuwt - ; nop")
    return "\n".join(lines) + "\n" + END


def f16_source(mb: int, oh: bool) -> str:
    """fp16-W variant of f32_source (K and V of decode attention): W(n, k) is fp16. The lane's element address is
    rounded down to a word for the read, and on receive the half is picked by the parity of a trailing address (wq)
    that follows the same order. X stays the fp32 uniform stream. With oh, Y is written as fp16 (one 16-bit store
    config per row m at the end of the uniforms). Uniforms otherwise match f32_source."""
    if not 1 <= mb <= MB_MAX:
        raise ValueError(f"mb {mb}")
    rg = _Regs()
    xaddr, kk, wbase, sn, sk, out, ldy, nrows = (rg.take() for _ in range(8))
    n, wp, wq, wend, cnt = rg.take(), rg.take(), rg.take(), rg.take(), rg.take()
    acc = [rg.take() for _ in range(mb)]
    lines = [f"nop ; nop ; ldunifrf.{r}" for r in (xaddr, kk, wbase, sn, sk, out, ldy, nrows)]
    lines += ["shl r0, rf0, -16 ; nop", "shr r0, r0, -16 ; nop", "shl r0, r0, 4 ; nop",
              "eidx r1 ; nop", f"add {n}, r0, r1 ; nop",
              f"nop ; mov unifa, {xaddr}",
              f"sub r1, {nrows}, 1 ; nop", f"umin r0, {n}, r1 ; nop",
              f"nop ; umul24 r0, r0, {sn}", f"add {wp}, {wbase}, r0 ; nop", f"nop ; mov {wq}, {wp}",
              f"sub r1, {kk}, 1 ; nop", f"nop ; umul24 r1, r1, {sk}", f"add {wend}, {wp}, r1 ; nop",
              f"nop ; mov {cnt}, {kk}"]
    lines += [f"nop ; mov {a}, 0" for a in acc]
    for _ in range(WORDS):
        lines += [f"umin r0, {wp}, {wend} ; nop", "and tmua, r0, -4 ; nop", f"add {wp}, {wp}, {sk} ; nop"]
    lines.append("loop:")
    lines += ["nop ; nop ; ldtmu.r2", f"umin r0, {wq}, {wend} ; nop", "and r0, r0, 2 ; nop", "shl r1, r0, 3 ; nop",
              "shr r2, r2, r1 ; nop", f"add {wq}, {wq}, {sk} ; nop",
              f"umin r0, {wp}, {wend} ; nop", "and tmua, r0, -4 ; nop", f"add {wp}, {wp}, {sk} ; nop ; ldunifa"]
    for m in range(mb):
        sig = " ; ldunifa" if m + 1 < mb else ""
        lines += [f"nop ; fmul r1, r5, r2.l{sig}", f"fadd {acc[m]}, {acc[m]}, r1 ; nop"]
    lines += [f"sub.pushz {cnt}, {cnt}, 1 ; nop", "b.anyna loop", "nop ; nop", "nop ; nop", "nop ; nop"]
    lines += ["nop ; nop ; ldtmu.r0"] * WORDS
    lines += [f"shl r0, {n}, {1 if oh else 2} ; nop", f"add {out}, {out}, r0 ; nop"]
    for m in range(mb):
        if oh:
            lines += [f"nop ; fmov {acc[m]}.l, {acc[m]}", f"nop ; mov tmud, {acc[m]}",
                      f"sub.pushn r1, {n}, {nrows} ; nop", f"nop ; mov.ifa tmuau, {out}"]
        else:
            lines += [f"nop ; mov tmud, {acc[m]}", f"sub.pushn r1, {n}, {nrows} ; nop", f"nop ; mov.ifa tmua, {out}"]
        lines.append(f"add {out}, {out}, {ldy} ; nop")
    lines.append("tmuwt - ; nop")
    return "\n".join(lines) + "\n" + END


def plan_f32(x: int, m: int, k: int, ldx: int, w: int, sn: int, sk: int, n: int, out: int, ldy: int,
             alloc: Alloc, w_half: bool = False, out_half: bool = False) -> list[Step]:
    """Y[m, :] (out + m·ldy, n contiguous) = Σ_k X[m, k] (x + m·ldx + 4k)·W(n, k). X is transposed to [K, mb] in
    chunks of MB_MAX rows. fp16 variant: w_half means W is fp16 (f16_source), out_half means Y is fp16. X is fp32
    (the uniform stream only takes fp32)."""
    if k <= 0 or n <= 0 or -(-n // 16) > ew.MAX_YZ or max(sn, sk) >= 1 << 24:
        raise ValueError(f"f32 GEMV K {k}, N {n}, strides {sn}·{sk}")
    if out_half and not w_half:
        raise ValueError("fp16 output requires the fp16 W variant")
    steps: list[Step] = []
    for m0 in range(0, m, MB_MAX):
        mb = min(MB_MAX, m - m0)
        xs = x + m0 * ldx
        if mb > 1:
            xt = alloc(k * mb * 4, None)
            steps.append((ew.source("copy"), ew.plan("copy", (k, mb), ew.Operand(xt, (mb * 4, 4)),
                                                     [ew.Operand(xs, (4, ldx))])))
            xs = xt
        uni = [xs, k, w, sn, sk, out + m0 * ldy, ldy, n]
        if w_half:
            uni += [ew.CFG_U16_STORE] * mb if out_half else []
            steps.append((f16_source(mb, out_half), [Dispatch((-(-n // 16), 1, 1), 16, 16, FLAGS, uni)]))
        else:
            steps.append((f32_source(mb), [Dispatch((-(-n // 16), 1, 1), 16, 16, FLAGS, uni)]))
    return steps


def _check(k: int, n: int) -> None:
    if k % (4 * UNROLL) or k <= 0 or n <= 0 or -(-n // 16) > ew.MAX_YZ or k >= 1 << 24 or n * k >= 1 << 32:
        raise ValueError(f"wo_linear K {k} (multiple of 16), N {n} (workgroups ≤ {ew.MAX_YZ})")


def plan_wo_linear(x: int, m: int, k: int, ldx: int, wq: int, n: int, scale: int, bias: int, bias_step: int,
                   out: int, ldy: int, alloc: Alloc) -> list[Step]:
    """Y[m, :] (out + m·ldy, n contiguous) = X[m, :] (x + m·ldx, k contiguous)·Wq[n, k]ᵀ·scale + bias. wq is the packed
    layout (pack_wo, packed_bytes(n, k) bytes).
    bias has stride bias_step (4, or a single zero word and 0 if none)."""
    _check(k, n)
    steps: list[Step] = []
    for m0 in range(0, m, MB_MAX):
        mb = min(MB_MAX, m - m0)
        xs = x + m0 * ldx
        if mb > 1:                                      # transpose to [K/4, mb, 4] to match the uniform stream order
            xt = alloc(k * mb * 4, None)
            shape = (k // 4, mb, 4)
            steps.append((ew.source("copy"), ew.plan("copy", shape, ew.Operand(xt, ew.contiguous_strides(shape)),
                                                     [ew.Operand(xs, (16, ldx, 4))])))
            xs = xt
        uni = [xs, k // 4, wq, 16 * k, scale, bias, bias_step, out + m0 * ldy, ldy, n]
        steps.append((wo_source(mb), [Dispatch((-(-n // 16), 1, 1), 16, 16, FLAGS, uni)]))
    return steps


SOURCES = {f"gemv/wo_m{mb}.qasm": (lambda mb=mb: wo_source(mb)) for mb in range(1, MB_MAX + 1)}
SOURCES.update({f"gemv/f32_m{mb}.qasm": (lambda mb=mb: f32_source(mb)) for mb in range(1, MB_MAX + 1)})
SOURCES.update({f"gemv/f16{'_oh' if oh else ''}_m{mb}.qasm": (lambda mb=mb, oh=oh: f16_source(mb, oh))
                for oh in (False, True) for mb in range(1, MB_MAX + 1)})
