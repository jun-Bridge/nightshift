"""Reduction kernels: per-row sum (mean) and argmax. Input is R rows × L columns fp32 with any row/column strides.

Runs in two stages.
1. part: dispatch (chunks C, rows R). One workgroup reduces one chunk of one row across 16 lanes and writes 16 partial
   values to part[row][chunk][lane]. Reads are 16 contiguous lanes (stride xs), 8 vectors per iteration (8 words
   outstanding). Lanes past the end of X do not read and use the identity value (sum 0, max -inf).
   argmax keeps each lane's first maximum and its index (strict >). Comparison is bitwise (-0 normalized to +0).
2. final: one lane per row. Reduces the P = 16·C partial values in order.
   - sum: add, multiply by scale (1/L for mean) and write to out[row].
   - argmax: pass 1 finds the maximum M, pass 2 picks the smallest index among partials bitwise equal to M (first
     occurrence, like torch/numpy). A row of all -inf yields 0. Result is int64 (index in the low word, high word 0).
   NaN is not handled (torch treats NaN as the maximum).
fp16 variant (half=True): stage 1 extracts half-words from the fp16 input and reduces in fp32 (same as the eltwise h16
read), and stage 2 of sum writes the result as fp16 (16-bit store, one config uniform). Partials and argmax indices
are unchanged.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .eltwise import CFG_U16_STORE, MAX_L, MAX_YZ, TARGET_WGS, _add64, _mul32, _Regs, f32bits
from .sgemm import END, FLAGS, Dispatch

V = 8
NEG_INF = f32bits(float("-inf"))
INT_MAX = 0x7FFFFFFF
# Per-workgroup work limits. Times are with 8 workgroups running at once (measured). Kernels where each lane scans a
# different row (stage 2, cumsum) scatter the 16 lanes over 16 cache lines and run 25 to 28x slower concurrently.
LPW_MAX = 4096      # stage 1 vector count (argmax, 16 B element stride: 256 vectors 0.7 ms → about 11 ms)
C_MAX = 256         # chunks per row (stage 2 argmax: C=64 8 ms → about 32 ms)
CUMSUM_SEG = 2048   # columns per cumsum dispatch (512 columns 8.5 ms → about 35 ms)
KINDS = ("sum", "argmax")


def part_source(kind: str, half: bool = False) -> str:
    """uniform: X (row length), L, 16·V·L, input [address, sy, xs, 16·xs], partials address, partial bytes per row
    (C·64), (index partials address for argmax). Dispatch (C, R, 1). With half the input is fp16."""
    rg = _Regs()
    y, wx, xi, tmp = rg.take(), rg.take(), rg.take(), rg.take()
    x_len, loop, remr, remw, a, s, acc = (rg.take() for _ in range(7))
    lines = [f"shr {y}, rf0, -16 ; nop", "shl r0, rf0, -16 ; nop", f"shr {wx}, r0, -16 ; nop",
             f"nop ; nop ; ldunifrf.{x_len}", f"nop ; nop ; ldunifrf.{loop}", f"nop ; nop ; ldunifrf.{tmp}",
             f"nop ; umul24 r0, {wx}, {tmp}", "eidx r1 ; nop", f"add {xi}, r0, r1 ; nop",
             f"sub r0, {x_len}, {xi} ; nop", f"add {remr}, r0, 15 ; nop", f"add {remw}, r0, 15 ; nop",
             f"nop ; nop ; ldunifrf.{a}", f"nop ; nop ; ldunifrf.{tmp}"]
    lines += _mul32("r2", y, tmp) + [f"add {a}, {a}, r2 ; nop", f"nop ; nop ; ldunifrf.{tmp}",
                                     f"nop ; umul24 r2, {xi}, {tmp}", f"add {a}, {a}, r2 ; nop",
                                     f"nop ; nop ; ldunifrf.{s}"]
    # partials address: part + y·(C·64) + wx·64 + lane·4
    outp = rg.take()
    lines += [f"nop ; nop ; ldunifrf.{outp}", f"nop ; nop ; ldunifrf.{tmp}"] + _mul32("r2", y, tmp)
    lines += [f"add {outp}, {outp}, r2 ; nop", f"shl r0, {wx}, 6 ; nop", f"add {outp}, {outp}, r0 ; nop",
              "eidx r1 ; nop", "shl r1, r1, 2 ; nop", f"add {outp}, {outp}, r1 ; nop"]
    vals = [rg.take() for _ in range(V)]
    shifts = [rg.take() for _ in range(V)] if half else []
    if kind == "sum":
        lines.append(f"nop ; mov {acc}, 0")
    else:
        outi, bidx, cur, ninf, imax = (rg.take() for _ in range(5))
        lines += [f"nop ; nop ; ldunifrf.{outi}", f"add {outi}, {outi}, r2 ; nop",
                  f"shl r0, {wx}, 6 ; nop", f"add {outi}, {outi}, r0 ; nop", f"add {outi}, {outi}, r1 ; nop",
                  f"nop ; nop ; ldunifrf.{ninf}", f"nop ; nop ; ldunifrf.{imax}",
                  f"nop ; mov {acc}, {ninf}", f"nop ; mov {bidx}, {imax}", f"nop ; mov {cur}, {xi}"]
    lines.append("loop:")
    for v in range(V):
        if half:                                          # read the word holding the half-word, record the shift
            lines += [f"add.pushn {remr}, {remr}, -16 ; nop", f"and r0, {a}, -4 ; nop", f"and r1, {a}, 3 ; nop",
                      f"shl {shifts[v]}, r1, 3 ; nop", f"add {a}, {a}, {s} ; mov.ifna tmua, r0"]
        else:
            lines += [f"add.pushn {remr}, {remr}, -16 ; nop", f"add {a}, {a}, {s} ; mov.ifna tmua, {a}"]
    for v in range(V):
        lines.append(f"nop ; nop ; ldtmu.{vals[v]}")
        if half:                                          # to fp32 (-0 becomes +0, matching the argmax compare)
            lines += [f"shr {vals[v]}, {vals[v]}, {shifts[v]} ; nop", f"fadd {vals[v]}, {vals[v]}.l, 0 ; nop"]
        lines.append(f"add.pushn {remw}, {remw}, -16 ; nop")
        if kind == "sum":
            lines += [f"nop ; mov.ifa {vals[v]}, 0", f"fadd {acc}, {acc}, {vals[v]} ; nop"]
        else:
            # Update when the fmax result differs bitwise from the current max (a subtract compare fails on
            # inf - inf = NaN). -0 is normalized to +0 (fadd x, 0).
            lines += [f"nop ; mov.ifa {vals[v]}, {ninf}", f"fadd {vals[v]}, {vals[v]}, 0 ; nop",
                      f"fmax r0, {acc}, {vals[v]} ; nop", f"sub.pushz r1, r0, {acc} ; nop",
                      f"nop ; mov.ifna {acc}, r0", f"nop ; mov.ifna {bidx}, {cur}",
                      f"add {cur}, {cur}, r3 ; nop"]
    if kind == "argmax":
        at = lines.index("loop:")
        lines[at:at] = ["nop ; mov r3, 8", "shl r3, r3, 1 ; nop"]          # r3 = 16 (index step per vector)
    lines += [f"sub.pushz {loop}, {loop}, 1 ; nop", "b.anyna loop", "nop ; nop", "nop ; nop", "nop ; nop",
              f"nop ; mov tmud, {acc}", f"nop ; mov tmua, {outp}"]
    if kind == "argmax":
        lines += [f"nop ; mov tmud, {bidx}", f"nop ; mov tmua, {outi}"]
    lines.append("tmuwt - ; nop")
    return "\n".join(lines) + "\n" + END


def final_source(kind: str, half: bool = False) -> str:
    """uniform: R, P/8, partials address, partial bytes per row (P·4), output address, output stride, scale (sum) or
    index partials address (argmax), (-inf, INT_MAX for argmax). Dispatch (ceil(R/16), 1, 1). Lane = row.
    With half (sum only) the result is written as fp16 (one 16-bit store config at the end of the uniforms)."""
    rg = _Regs()
    rows, count, part, prow, out, ostride, extra, row, acc, loop = (rg.take() for _ in range(10))
    lines = ["shl r0, rf0, -16 ; nop", "shr r0, r0, -16 ; nop", "shl r0, r0, 4 ; nop", "eidx r1 ; nop",
             f"add {row}, r0, r1 ; nop"]
    lines += [f"nop ; nop ; ldunifrf.{r}" for r in (rows, count, part, prow, out, ostride, extra)]
    lines += [f"nop ; umul24 r0, {row}, {prow}", f"add {part}, {part}, r0 ; nop",
              f"nop ; umul24 r1, {row}, {ostride}", f"add {out}, {out}, r1 ; nop"]
    if kind == "argmax":
        lines.append(f"add {extra}, {extra}, r0 ; nop")     # index partials use the same row offset
    valid = f"sub.pushn r0, {row}, {rows} ; nop"        # A = this lane's row exists
    vals = [rg.take() for _ in range(8)]

    def scan(label: str, per_val: Callable[[int], list[str]], streams: list[str]) -> list[str]:
        """Read 8 partials per iteration (4 pairs with value and index streams) and call per_val(i). Pointers are
        r2 (values) and r3 (indices)."""
        k = 8 // len(streams)
        body = [f"nop ; mov {loop}, {count}" if k == 8 else f"shl {loop}, {count}, 1 ; nop",
                f"nop ; mov r2, {streams[0]}"]
        if len(streams) == 2:
            body.append(f"nop ; mov r3, {streams[1]}")
        body += [f"{label}:", valid]
        for _ in range(k):
            body.append("add r2, r2, 4 ; mov.ifa tmua, r2")
            if len(streams) == 2:
                body.append("add r3, r3, 4 ; mov.ifa tmua, r3")
        for i in range(k):
            if len(streams) == 2:
                body += [f"nop ; nop ; ldtmu.{vals[2 * i]}", f"nop ; nop ; ldtmu.{vals[2 * i + 1]}"]
            else:
                body.append(f"nop ; nop ; ldtmu.{vals[i]}")
            body += per_val(i)
        body += [f"sub.pushz {loop}, {loop}, 1 ; nop", f"b.anyna {label}", "nop ; nop", "nop ; nop", "nop ; nop"]
        return body

    if kind == "sum":
        lines.append(f"nop ; mov {acc}, 0")
        lines += scan("psum", lambda i: [f"fadd {acc}, {acc}, {vals[i]} ; nop"], [part])
        lines += [f"nop ; fmul {acc}, {acc}, {extra}", valid]
        if half:
            lines += [f"nop ; fmov {acc}.l, {acc}", f"nop ; mov tmud, {acc}", f"nop ; mov.ifa tmuau, {out}"]
        else:
            lines += [f"nop ; mov tmud, {acc}", f"nop ; mov.ifa tmua, {out}"]
    else:
        best, ninf, imax = rg.take(), rg.take(), rg.take()
        lines += [f"nop ; nop ; ldunifrf.{ninf}", f"nop ; nop ; ldunifrf.{imax}", f"nop ; mov {acc}, {ninf}"]
        lines += scan("pmax", lambda i: [f"fmax {acc}, {acc}, {vals[i]} ; nop"], [part])
        lines.append(f"nop ; mov {best}, {imax}")
        lines += scan("pidx", lambda i: [f"sub.pushz r0, {vals[2 * i]}, {acc} ; nop",
                                         f"umin.ifa {best}, {best}, {vals[2 * i + 1]} ; nop"], [part, extra])
        lines += [f"sub.pushz r0, {best}, {imax} ; nop", f"nop ; mov.ifa {best}, 0", valid,
                  f"nop ; mov tmud, {best}", f"nop ; mov.ifa tmua, {out}", "nop ; mov tmud, 0",
                  f"add r0, {out}, 4 ; nop", "nop ; mov.ifa tmua, r0"]
    lines.append("tmuwt - ; nop")
    return "\n".join(lines) + "\n" + END


@dataclass(frozen=True)
class Rows:
    """Input of R rows × L columns. sy, xs are byte strides."""
    addr: int
    rows: int
    length: int
    sy: int
    xs: int


def plan(kind: str, src: Rows, out: int, out_stride: int, scale: float,
         alloc: Callable[[int], int], lpw_max: int = LPW_MAX, half: bool = False) -> list[tuple[str, list[Dispatch]]]:
    """List of (kernel source, dispatches). alloc(bytes) -> device address creates the partials buffers.
    A small lpw_max exercises the more-than-64-chunks path on small shapes. With half the input is fp16 and so is the
    sum result (argmax indices stay int64)."""
    if kind not in KINDS:
        raise ValueError(kind)
    if src.length <= 0 or src.rows <= 0:
        raise ValueError("empty reductions are handled by the caller")
    vec = 16 * V
    chunks = -(-src.length // vec)
    # With few rows, use more chunks to fill the QPU. Stage 2 reads 16·C values per row in order, so keep C at 64 or
    # below where possible, but never exceed LPW_MAX vectors per workgroup. Rows that still need C > C_MAX (over
    # 130 million elements) are rejected.
    lpw = max(1, min(MAX_L, chunks, -(-chunks * src.rows // TARGET_WGS)))
    c = -(-chunks // lpw)
    if c > 64:
        lpw = min(lpw_max, -(-chunks // 64))
        c = -(-chunks // lpw)
    if c > C_MAX:
        raise ValueError(f"reduction row length {src.length}: exceeds the workgroup time limit")
    p = 16 * c
    steps: list[tuple[str, list[Dispatch]]] = []
    part = alloc(src.rows * p * 4)
    pidx = alloc(src.rows * p * 4) if kind == "argmax" else 0
    parts = []
    for r0 in range(0, src.rows, MAX_YZ):
        rn = min(MAX_YZ, src.rows - r0)
        uni = [src.length, lpw, vec * lpw, src.addr + r0 * src.sy, src.sy, src.xs, 16 * src.xs,
               part + r0 * p * 4, p * 4]
        if kind == "argmax":
            uni += [pidx + r0 * p * 4, NEG_INF, INT_MAX]
        parts.append(Dispatch((c, rn, 1), 16, 16, FLAGS, uni))
    steps.append((part_source(kind, half), parts))
    extra = f32bits(scale) if kind == "sum" else pidx
    fin = [src.rows, p // 8, part, p * 4, out, out_stride, extra]
    if kind == "argmax":
        fin += [NEG_INF, INT_MAX]
    half_out = half and kind == "sum"
    if half_out:
        fin.append(CFG_U16_STORE)
    steps.append((final_source(kind, half_out), [Dispatch((-(-src.rows // 16), 1, 1), 16, 16, FLAGS, fin)]))
    return steps


CUMSUM_INPUTS = ("u8", "i64")


def cumsum_source(kind: str) -> str:
    """Cumulative sum → int64 (bool/int64 input, the cumsum in LLM position computation). One lane scans one row in
    order (for small tensors).
    uniform: R, L, input address, input row bytes, input column bytes, output address, output row bytes, carry
    (0 or -1).
    Dispatch (ceil(R/16), 1, 1). With carry -1 the sum starts from the slot just before the output (the previous
    chunk's last value; dispatches split by CUMSUM_SEG columns run in order). With 0 that slot (the first output slot,
    a valid address) is read and discarded."""
    rg = _Regs()
    rows, length, src, srow, scol, out, orow, row, alo, ahi, val, vhi, sh, carry = (rg.take() for _ in range(14))
    lines = ["shl r0, rf0, -16 ; nop", "shr r0, r0, -16 ; nop", "shl r0, r0, 4 ; nop", "eidx r1 ; nop",
             f"add {row}, r0, r1 ; nop"]
    lines += [f"nop ; nop ; ldunifrf.{r}" for r in (rows, length, src, srow, scol, out, orow, carry)]
    lines += [f"sub r0, {rows}, 1 ; nop", f"umin r0, {row}, r0 ; nop", f"nop ; umul24 r1, r0, {srow}",
              f"add {src}, {src}, r1 ; nop", f"nop ; umul24 r1, r0, {orow}", f"add {out}, {out}, r1 ; nop",
              f"and r0, {carry}, 8 ; nop", f"sub r1, {out}, r0 ; nop", "nop ; mov tmua, r1", "add tmua, r1, 4 ; nop",
              "nop ; nop ; ldtmu.r0", f"and {alo}, r0, {carry} ; nop", "nop ; nop ; ldtmu.r0",
              f"and {ahi}, r0, {carry} ; nop", "loop:"]
    if kind == "u8":
        lines += [f"and r0, {src}, -4 ; nop", f"and r1, {src}, 3 ; nop", f"shl {sh}, r1, 3 ; nop",
                  "nop ; mov tmua, r0", "nop ; nop ; ldtmu.r0", f"shr r0, r0, {sh} ; nop", "shl r0, r0, -8 ; nop",
                  f"shr {val}, r0, -8 ; nop", f"nop ; mov {vhi}, 0"]
    else:
        lines += [f"nop ; mov tmua, {src}", f"add tmua, {src}, 4 ; nop", f"nop ; nop ; ldtmu.{val}",
                  f"nop ; nop ; ldtmu.{vhi}"]
    lines += [f"add {src}, {src}, {scol} ; nop"]
    lines += _add64([alo, ahi, val, vhi], sub=False)
    lines += [f"nop ; mov {alo}, r3", f"nop ; mov {ahi}, r2",
              f"sub.pushn r0, {row}, {rows} ; mov tmud, r3", f"nop ; mov.ifa tmua, {out}",
              f"nop ; mov tmud, {ahi}", f"add.ifa tmua, {out}, 4 ; nop", f"add {out}, {out}, 8 ; nop",
              f"sub.pushz {length}, {length}, 1 ; nop", "b.anyna loop", "nop ; nop", "nop ; nop", "nop ; nop",
              "tmuwt - ; nop"]
    return "\n".join(lines) + "\n" + END


def plan_cumsum(kind: str, src: Rows, out: int, out_row: int, seg: int = CUMSUM_SEG) -> list[Dispatch]:
    """Per-row cumulative sum. out is [R, L] int64 (row bytes out_row, column 8). Columns are split by seg, rows by
    the dispatch limit."""
    if kind not in CUMSUM_INPUTS:
        raise ValueError(kind)
    if src.rows == 0 or src.length == 0:
        return []
    if max(src.sy, out_row) >= 1 << 24:
        raise ValueError("cumsum: row stride must be < 2^24")
    out_list = []
    for r0 in range(0, src.rows, 16 * MAX_YZ):
        rn = min(16 * MAX_YZ, src.rows - r0)
        for j0 in range(0, src.length, seg):
            out_list.append(Dispatch((-(-rn // 16), 1, 1), 16, 16, FLAGS,
                                     [rn, min(seg, src.length - j0), src.addr + r0 * src.sy + j0 * src.xs, src.sy,
                                      src.xs, out + r0 * out_row + j0 * 8, out_row, 0xFFFFFFFF if j0 else 0]))
    return out_list


SOURCES = {f"reduce/{k}_{stage}.qasm": (lambda k=k, f=f: f(k))
           for k in KINDS for stage, f in (("part", part_source), ("final", final_source))}
SOURCES.update({f"reduce/cumsum_{k}.qasm": (lambda k=k: cumsum_source(k)) for k in CUMSUM_INPUTS})
SOURCES.update({f"reduce/{k}_part_h.qasm": (lambda k=k: part_source(k, True)) for k in KINDS})
SOURCES["reduce/sum_final_h.qasm"] = lambda: final_source("sum", True)
