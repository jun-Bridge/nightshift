"""Window kernels: depthwise convolution and max pooling (with indices).

- max: dispatch (1, Ho, C). One workgroup owns output row y of channel z; lanes own output columns, 16 at a time.
  Input is fp32 [C, Hp, Wp] padded with -inf, so there is no bounds check. Lanes past the end of Wo clamp the read
  column to the last column (no out-of-buffer reads) and have the store masked by a flag. The k×k taps are read by
  row. For k=3 two rows (6 words) are requested up front, and each row consumed requests the next (outstanding <= 8
  words). For k=5 (YOLO26n SPPF) two rows exceed 8 words, so 8 taps are requested up front in (ky, kx) order and each
  receive requests the tap 8 later. Output = window max, index = position of the first max (iy·W + ix in the unpadded
  plane, first occurrence like torch). The compare checks bitwise whether the fmax result changed (-0 is folded to +0).
  The index is written as int64 (high word 0).
- dw: dispatch (⌈Wo/16⌉, 1, C), one kernel per stride (1, 2). One workgroup owns 16 output columns of channel z and
  walks output rows top to bottom, reading each input row once in order (k words per row) and keeping a k-row
  window in registers. Each output row loads stride new rows and shifts the rest. Input rows are requested two rows
  ahead (2k words outstanding). The first version (one workgroup per output row, reading k·k taps per output vector)
  waited on the TMU two or three times per vector, so mobilenet_v2 depthwise took about 880 cycles per vector.
  Input is unpadded [C, H, W] and the kernel emulates zero padding: read rows/columns are clamped to [0, H-1]/[0, W-1],
  out-of-range columns zero that lane's tap weights (once per workgroup), and out-of-range rows zero the loaded values.
  Clamped positions hold finite in-buffer values, so for finite input the result matches the padded input (an inf in
  the input can give NaN via 0·inf). Output = Σ w·x (summed from 0 in tap order ky, kx) + channel bias, clamped to
  [lo, hi] (ReLU/ReLU6 folded in by G). The k·k channel weights and the bias are read with `ldunifa`. dwq quantizes
  that result to int8 in the same order as quant_i8 and stores it (fuse_quant).
"""

from __future__ import annotations

from dataclasses import dataclass

import math

from .eltwise import CFG_U8_STORE, CFG_U16_STORE, MAX_YZ, WORDS, _mul32, _Regs, f32bits
from .sgemm import END, FLAGS, Dispatch

KINDS = ("dw", "max")
SIZES = (3,)             # depthwise conv windows: weights and window kept in registers (dw, dwq)
STREAM_SIZES = (5,)      # weights streamed per tap with ldunifa, window kept in registers (dw only)
TAP_SIZES = (7,)         # read per tap from padded input (dw only; no registers for a 49-value window)
DW_SIZES = SIZES + STREAM_SIZES + TAP_SIZES
MAX_SIZES = (3, 5)       # max pooling windows
COLS_MAX = 65536   # output cols per workgroup, split beyond (stride-2 max, 8 at once: 4096 cols 0.7 ms -> ~11 ms, measured)


def source(kind: str, k: int, stride: int = 1) -> str:
    """kind: dw, dwq (dw result quantized to int8, 3×3 only), max. dw and dwq are built per stride (DW_STRIDES)."""
    if kind == "dw" and k in STREAM_SIZES:
        return _dw_stream_source(k, stride)
    if kind == "dw" and k in TAP_SIZES:
        return _dw_tap_source(k, stride)
    return _dw_source(k, stride, kind == "dwq") if kind in ("dw", "dwq") else _max_source(k)


DW_UNIFORMS = 16
DWQ_UNIFORMS = 4
DW_STRIDES = (1, 2)
DW_AHEAD = 2             # input rows requested ahead (outstanding k·DW_AHEAD words <= 8)


def _zero(regs: list[str], cond: str) -> list[str]:
    """Zeroes regs in lanes where cond holds (paired across the add and mul ALUs). Only reads r1."""
    out = [f"and{cond} {regs[i]}, r1, 0 ; mov{cond} {regs[i + 1]}, 0" for i in range(0, len(regs) - 1, 2)]
    return out + ([f"and{cond} {regs[-1]}, r1, 0 ; nop"] if len(regs) % 2 else [])


def _dw_source(k: int, stride: int, q8: bool = False) -> str:
    """uniforms: Wo, Ho, input address (first plane of the chunk), input plane bytes, input row bytes, pad, output
    address, output plane bytes, output row bytes, weight address (k·k contiguous per channel), H-1, W-1, bias address,
    bias stride (4 per channel; with no bias, a single zero word and 0), lo, hi. With q8, then 1/s_x, zero point zp
    (fp32), -128, 127 and one 8-bit store config per output row: the result is quantized in the same order as
    quant_i8 and stored one byte each (output plane and row strides are in bytes too).

    Workgroup (x, z) owns output columns 16x..16x+15 of channel z and walks output rows top to bottom. Each input row
    is read once in order (k tap columns per row = k words) and a k-row window is kept in registers: each output row
    loads stride new rows and shifts the rest. Input rows are requested DW_AHEAD rows ahead. Zero padding: read
    rows/columns are clamped to [0, H-1]/[0, W-1], out-of-range columns zero that lane's tap weights (once per
    workgroup), and out-of-range rows zero the loaded values. The sum starts at 0 and runs in tap order (ky, kx)."""
    if not 1 <= stride <= k:
        raise ValueError(f"depthwise stride {stride}")
    rg = _Regs()
    vx, z = rg.take(), rg.take()
    u = [rg.take() for _ in range(DW_UNIFORMS + (DWQ_UNIFORMS if q8 else 0))]
    wo, ho, inb, plane, irow, pad, outb, oplane, orow, wbase, hm1, wm1, bias, bstep, lo, hi = u[:DW_UNIFORMS]
    lines = ["shl r0, rf0, -16 ; nop", f"shr {vx}, r0, -16 ; nop", "shl r0, rf2, -16 ; nop", f"shr {z}, r0, -16 ; nop"]
    lines += [f"nop ; nop ; ldunifrf.{r}" for r in u]
    lines += _mul32("r2", z, plane) + [f"add {inb}, {inb}, r2 ; nop"]
    lines += _mul32("r2", z, oplane) + [f"add {outb}, {outb}, r2 ; nop"]
    weights = [rg.take() for _ in range(k * k)]
    lines += [f"nop ; mov r0, {k * k}", "shl r0, r0, 2 ; nop", f"nop ; umul24 r0, {z}, r0",
              f"add r0, {wbase}, r0 ; nop", "nop ; mov unifa, r0", "nop ; nop", "nop ; nop", "nop ; nop"]
    lines += ["nop ; nop ; ldunifa", *[f"nop ; mov {weights[i]}, r5 ; ldunifa" for i in range(k * k - 1)],
              f"nop ; mov {weights[-1]}, r5"]
    # lane output column ox, output address. This fills the 3 delay slots after the bias unifa write
    bval, ox, ixb = rg.take(), rg.take(), rg.take()
    lines += [f"nop ; umul24 r0, {z}, {bstep}", f"add r0, {bias}, r0 ; nop", "nop ; mov unifa, r0",
              "eidx r0 ; nop", f"shl r1, {vx}, 4 ; nop", f"add {ox}, r1, r0 ; nop",
              "nop ; nop ; ldunifa", f"nop ; mov {bval}, r5",
              f"shl r1, {ox}, {0 if q8 else 2} ; nop", f"add {outb}, {outb}, r1 ; nop"]   # lane output (1 or 4 bytes)
    # tap column kx: read offset (clamped column · 4), and zero weights for that column if out of range
    lines += [f"nop ; mov r1, {ox}"] + (["shl r1, r1, 1 ; nop"] if stride == 2 else
                                         [f"nop ; umul24 r1, r1, {stride}"] if stride > 2 else [])
    lines.append(f"sub {ixb}, r1, {pad} ; nop")
    offs = [rg.take() for _ in range(k)]
    for kx in range(k):
        lines += [f"add r0, {ixb}, {kx} ; nop" if kx else f"nop ; mov r0, {ixb}",
                  "max r1, r0, 0 ; nop", f"min r1, r1, {wm1} ; nop", f"shl {offs[kx]}, r1, 2 ; nop",
                  f"sub r1, {wm1}, r0 ; nop", "min.pushn r1, r0, r1 ; nop"]               # A = column out of range
        lines += _zero([weights[ky * k + kx] for ky in range(k)], ".ifa")
    fy, cy = rg.take(), rg.take()                   # next input row to request, next input row to receive
    win = [[rg.take() for _ in range(k)] for _ in range(k)]
    lines += ["nop ; mov r0, 0", f"sub {fy}, r0, {pad} ; nop", f"nop ; mov {cy}, {fy}"]

    def fetch() -> list[str]:
        return [f"max r0, {fy}, 0 ; nop", f"min r0, r0, {hm1} ; nop", f"nop ; umul24 r0, r0, {irow}",
                f"add r0, {inb}, r0 ; nop", *[f"add tmua, r0, {offs[kx]} ; nop" for kx in range(k)],
                f"add {fy}, {fy}, 1 ; nop"]

    def take(row: list[str]) -> list[str]:          # receive row cy into row, 0 if the row is out of range
        out = [f"nop ; nop ; ldtmu.{r}" for r in row]
        out += [f"sub r1, {hm1}, {cy} ; nop", f"min.pushn r1, {cy}, r1 ; nop"] + _zero(row, ".ifa")
        return out + [f"add {cy}, {cy}, 1 ; nop"] + fetch()

    for _ in range(DW_AHEAD):
        lines += fetch()
    for i in range(k - stride):                     # first k - stride rows of the first window (the loop shifts first)
        lines += take(win[stride + i])
    lines.append("loop:")
    for ky in range(k - stride):
        lines += [f"nop ; mov {a}, {b}" for a, b in zip(win[ky], win[ky + stride])]
    for i in range(stride):
        lines += take(win[k - stride + i])
    taps = [(win[t // k][t % k], weights[t]) for t in range(k * k)]
    lines += ["nop ; mov r3, 0", f"nop ; fmul r1, {taps[0][0]}, {taps[0][1]}"]
    for t in range(1, k * k):
        lines.append(f"fadd r3, r3, r{1 + (t - 1) % 2} ; fmul r{1 + t % 2}, {taps[t][0]}, {taps[t][1]}")
    lines += [f"fadd r3, r3, r{1 + (k * k - 1) % 2} ; nop", f"fadd r0, r3, {bval} ; nop", f"fmax r0, r0, {lo} ; nop"]
    if q8:
        inv, zp, qlo, qhi = u[DW_UNIFORMS:]
        lines += [f"fmin r0, r0, {hi} ; nop", f"nop ; fmul r0, r0, {inv}", f"fadd r0, r0, {zp} ; nop",
                  f"fmax r0, r0, {qlo} ; nop",
                  f"fmin r0, r0, {qhi} ; nop", "ftoin tmud, r0 ; nop",
                  f"sub.pushn r1, {ox}, {wo} ; nop", f"nop ; mov.ifa tmuau, {outb}"]
    else:
        lines += [f"fmin tmud, r0, {hi} ; nop", f"sub.pushn r1, {ox}, {wo} ; nop", f"nop ; mov.ifa tmua, {outb}"]
    lines += [f"add {outb}, {outb}, {orow} ; nop",
              f"sub.pushz {ho}, {ho}, 1 ; nop", "b.anyna loop", "nop ; nop", "nop ; nop", "nop ; nop"]
    lines += ["nop ; nop ; ldtmu.r0"] * (k * DW_AHEAD)        # rows prefetched past the end
    lines.append("tmuwt - ; nop")
    return "\n".join(lines) + "\n" + END


def _dw_head(rg: _Regs, nuni: int) -> tuple[str, str, list[str], list[str]]:
    """Prologue that reads workgroup (x, z) and nuni uniforms. Returns (vx, z, uniform registers, lines)."""
    vx, z = rg.take(), rg.take()
    u = [rg.take() for _ in range(nuni)]
    lines = ["shl r0, rf0, -16 ; nop", f"shr {vx}, r0, -16 ; nop", "shl r0, rf2, -16 ; nop", f"shr {z}, r0, -16 ; nop"]
    lines += [f"nop ; nop ; ldunifrf.{r}" for r in u]
    return vx, z, u, lines


def _channel_weights(k: int, z: str, wbase: str) -> list[str]:
    """wbase += z · k·k·4 (first weight address of channel z). Uses r0."""
    return [f"nop ; mov r0, {k}", f"nop ; umul24 r0, r0, {k}", "shl r0, r0, 2 ; nop", f"nop ; umul24 r0, {z}, r0",
            f"add {wbase}, {wbase}, r0 ; nop"]


def _stream_taps(vals: list[str], prod: tuple[str, str], last_load: bool = False) -> list[str]:
    """r3 = Σ vals[t]·w[t]. w[t] is read per tap with ldunifa (unifa must be set to the channel's first weight at least
    3 instructions earlier). An ldunifa value lands in r5 of the next instruction. Products alternate between prod."""
    n = len(vals)
    lines = ["nop ; mov r3, 0", "nop ; nop ; ldunifa", f"nop ; fmul {prod[0]}, {vals[0]}, r5" + (" ; ldunifa" if n > 1 else "")]
    for t in range(1, n):
        lines.append(f"fadd r3, r3, {prod[(t - 1) % 2]} ; fmul {prod[t % 2]}, {vals[t]}, r5" +
                     (" ; ldunifa" if t < n - 1 else ""))
    return lines + [f"fadd r3, r3, {prod[(n - 1) % 2]} ; nop"]


def _dw_stream_source(k: int, stride: int) -> str:
    """depthwise k×k (STREAM_SIZES), uniforms as in _dw_source (DW_UNIFORMS). Like _dw_source, the k-row window stays in
    registers and each input row is read once. Differences:
    - Weights are not held in registers; they are read with ldunifa in tap order per output vector (holding 5×5
      would need 78 registers > 62).
    - The loaded weights are the same for all lanes, so out-of-range column weights cannot be zeroed per lane. Instead
      each column kx has a mask (0 if out of range, all ones if in range) ANDed into new rows as they arrive (a loaded
      inf still becomes 0).
    - Input rows are requested ⌊8/k⌋ rows ahead (k words outstanding · rows <= 8)."""
    if not 1 <= stride <= k:
        raise ValueError(f"depthwise stride {stride}")
    ahead = WORDS // k
    if ahead < 1:
        raise ValueError(f"depthwise {k}x{k}: one row exceeds the outstanding load limit")
    rg = _Regs()
    vx, z, u, lines = _dw_head(rg, DW_UNIFORMS)
    wo, ho, inb, plane, irow, pad, outb, oplane, orow, wbase, hm1, wm1, bias, bstep, lo, hi = u
    lines += _mul32("r2", z, plane) + [f"add {inb}, {inb}, r2 ; nop"]
    lines += _mul32("r2", z, oplane) + [f"add {outb}, {outb}, r2 ; nop"]
    lines += _channel_weights(k, z, wbase)
    bval, ox, ixb = rg.take(), rg.take(), rg.take()
    lines += [f"nop ; umul24 r0, {z}, {bstep}", f"add r0, {bias}, r0 ; nop", "nop ; mov unifa, r0",
              "eidx r0 ; nop", f"shl r1, {vx}, 4 ; nop", f"add {ox}, r1, r0 ; nop",
              "nop ; nop ; ldunifa", f"nop ; mov {bval}, r5",
              "shl r1, " + ox + ", 2 ; nop", f"add {outb}, {outb}, r1 ; nop"]
    lines += [f"nop ; mov r1, {ox}"] + (["shl r1, r1, 1 ; nop"] if stride == 2 else
                                         [f"nop ; umul24 r1, r1, {stride}"] if stride > 2 else [])
    lines.append(f"sub {ixb}, r1, {pad} ; nop")
    offs = [rg.take() for _ in range(k)]
    masks = [rg.take() for _ in range(k)]
    for kx in range(k):
        lines += [f"add r0, {ixb}, {kx} ; nop" if kx else f"nop ; mov r0, {ixb}",
                  "max r1, r0, 0 ; nop", f"min r1, r1, {wm1} ; nop", f"shl {offs[kx]}, r1, 2 ; nop",
                  f"sub r1, {wm1}, r0 ; nop", "min.pushn r1, r0, r1 ; nop",              # A = column out of range
                  f"nop ; mov {masks[kx]}, -1", f"nop ; mov.ifa {masks[kx]}, 0"]
    fy, cy = rg.take(), rg.take()
    win = [[rg.take() for _ in range(k)] for _ in range(k)]
    lines += ["nop ; mov r0, 0", f"sub {fy}, r0, {pad} ; nop", f"nop ; mov {cy}, {fy}"]

    def fetch() -> list[str]:
        return [f"max r0, {fy}, 0 ; nop", f"min r0, r0, {hm1} ; nop", f"nop ; umul24 r0, r0, {irow}",
                f"add r0, {inb}, r0 ; nop", *[f"add tmua, r0, {offs[kx]} ; nop" for kx in range(k)],
                f"add {fy}, {fy}, 1 ; nop"]

    def take(row: list[str]) -> list[str]:          # receive row cy into row; out-of-range rows and columns become 0
        out = [f"nop ; nop ; ldtmu.{r}" for r in row]
        out += [f"sub r1, {hm1}, {cy} ; nop", f"min.pushn r1, {cy}, r1 ; nop"] + _zero(row, ".ifa")
        out += [f"and {row[kx]}, {row[kx]}, {masks[kx]} ; nop" for kx in range(k)]
        return out + [f"add {cy}, {cy}, 1 ; nop"] + fetch()

    for _ in range(ahead):
        lines += fetch()
    for i in range(k - stride):
        lines += take(win[stride + i])
    lines += ["loop:", f"nop ; mov unifa, {wbase}"]          # this row's weights from the start (delay covered below)
    for ky in range(k - stride):
        lines += [f"nop ; mov {a}, {b}" for a, b in zip(win[ky], win[ky + stride])]
    for i in range(stride):
        lines += take(win[k - stride + i])
    lines += _stream_taps([win[t // k][t % k] for t in range(k * k)], ("r1", "r2"))
    lines += [f"fadd r0, r3, {bval} ; nop", f"fmax r0, r0, {lo} ; nop",
              f"fmin tmud, r0, {hi} ; nop", f"sub.pushn r1, {ox}, {wo} ; nop", f"nop ; mov.ifa tmua, {outb}"]
    lines += [f"add {outb}, {outb}, {orow} ; nop",
              f"sub.pushz {ho}, {ho}, 1 ; nop", "b.anyna loop", "nop ; nop", "nop ; nop", "nop ; nop"]
    lines += ["nop ; nop ; ldtmu.r0"] * (k * ahead)          # rows prefetched past the end
    lines.append("tmuwt - ; nop")
    return "\n".join(lines) + "\n" + END


TAP_UNIFORMS = 14


def _dw_tap_source(k: int, stride: int) -> str:
    """depthwise k×k (TAP_SIZES), input [C, Hp, Wp] zero-padded. uniforms: Wo, Ho, input address (first plane of the
    chunk), input plane bytes, input row bytes, row step (stride·row bytes), output address, output plane bytes, output
    row bytes, weight address (k·k contiguous per channel), bias address, bias stride, lo, hi.

    Workgroup (x, z) owns output columns 16x..16x+15 of channel z and walks down the output rows. Each output vector
    reads k·k taps in (ky, kx) order (7 requested ahead, so with the new request issued alongside a receive at most 8
    are outstanding) and reads weights per tap with ldunifa. The input is padded, so there is no bounds check. Lanes
    past the end of Wo clamp the read column to the last output column and have the store masked by a flag."""
    if not 1 <= stride <= k:
        raise ValueError(f"depthwise stride {stride}")
    rg = _Regs()
    vx, z, u, lines = _dw_head(rg, TAP_UNIFORMS)
    wo, ho, inb, plane, irow, srow, outb, oplane, orow, wbase, bias, bstep, lo, hi = u
    lines += _mul32("r2", z, plane) + [f"add {inb}, {inb}, r2 ; nop"]
    lines += _mul32("r2", z, oplane) + [f"add {outb}, {outb}, r2 ; nop"]
    lines += _channel_weights(k, z, wbase)
    bval, ox = rg.take(), rg.take()
    lines += [f"nop ; umul24 r0, {z}, {bstep}", f"add r0, {bias}, r0 ; nop", "nop ; mov unifa, r0",
              "eidx r0 ; nop", f"shl r1, {vx}, 4 ; nop", f"add {ox}, r1, r0 ; nop",
              "nop ; nop ; ldunifa", f"nop ; mov {bval}, r5",
              f"shl r1, {ox}, 2 ; nop", f"add {outb}, {outb}, r1 ; nop"]
    # lane read column: min(ox, Wo-1)·stride·4 + input address, plus 4kx for each tap column kx
    lines += [f"sub r1, {wo}, 1 ; nop", f"umin r0, {ox}, r1 ; nop", "shl r0, r0, 2 ; nop"]
    lines += (["shl r0, r0, 1 ; nop"] if stride == 2 else [f"nop ; umul24 r0, r0, {stride}"] if stride > 2 else [])
    offs = [rg.take() for _ in range(k)]
    lines.append(f"add {offs[0]}, {inb}, r0 ; nop")
    lines += [f"add {offs[kx]}, {offs[kx - 1]}, 4 ; nop" for kx in range(1, k)]
    rowb = [rg.take() for _ in range(k)]                   # tap row ky offsets for this output row
    lines.append(f"nop ; mov {rowb[0]}, 0")
    lines += [f"add {rowb[ky]}, {rowb[ky - 1]}, {irow} ; nop" for ky in range(1, k)]
    taps = [(ky, kx) for ky in range(k) for kx in range(k)]

    def issue(t: int) -> str:
        ky, kx = taps[t]
        return f"add tmua, {offs[kx]}, {rowb[ky]} ; nop"

    lines += ["loop:", f"nop ; mov unifa, {wbase}"]
    ahead = WORDS - 1                                      # <= 8 outstanding even with a request beside a receive
    lines += [issue(t) for t in range(min(ahead, len(taps)))]
    lines += ["nop ; mov r3, 0", "nop ; nop ; ldunifa"]
    n = len(taps)
    for t in range(n):
        recv = "nop ; nop ; ldtmu.r1"
        if t + ahead < n:
            recv = issue(t + ahead) + " ; ldtmu.r1"
        lines.append(recv)
        cur, prev = ("r0", "r2")[t % 2], ("r0", "r2")[(t - 1) % 2]
        mul = f"fmul {cur}, r1, r5" + (" ; ldunifa" if t < n - 1 else "")
        lines.append(f"fadd r3, r3, {prev} ; {mul}" if t else f"nop ; {mul}")
    lines.append(f"fadd r3, r3, {('r0', 'r2')[(n - 1) % 2]} ; nop")
    lines += [f"fadd r0, r3, {bval} ; nop", f"fmax r0, r0, {lo} ; nop",
              f"fmin tmud, r0, {hi} ; nop", f"sub.pushn r1, {ox}, {wo} ; nop", f"nop ; mov.ifa tmua, {outb}"]
    lines += [f"add {outb}, {outb}, {orow} ; nop"]
    lines += [f"add {r}, {r}, {srow} ; nop" for r in rowb]
    lines += [f"sub.pushz {ho}, {ho}, 1 ; nop", "b.anyna loop", "nop ; nop", "nop ; nop", "nop ; nop"]
    lines.append("tmuwt - ; nop")
    return "\n".join(lines) + "\n" + END


def _max_source(k: int) -> str:
    """uniforms: Wo, vector count, column step (stride·4), input address, input plane bytes, input row bytes, row step
    (stride·row bytes), output address, output plane bytes, output row bytes, index address, -inf, row index step
    (stride·W), column step (stride), first index (-(pad·W + pad)), original W."""
    rg = _Regs()
    y, z, tmp, wo, nvec, s4, inb, plane, irow, srow, outb, oplane, orow = (rg.take() for _ in range(13))
    lines = ["shl r0, rf2, -16 ; nop", f"shr {z}, r0, -16 ; nop", f"shr {y}, rf0, -16 ; nop"]
    lines += [f"nop ; nop ; ldunifrf.{r}" for r in (wo, nvec, s4, inb, plane, irow, srow, outb, oplane, orow)]
    lines += _mul32("r2", z, plane) + [f"add {inb}, {inb}, r2 ; nop"]
    lines += _mul32("r2", y, srow) + [f"add {inb}, {inb}, r2 ; nop"]
    lines += _mul32("r2", z, oplane) + [f"add {outb}, {outb}, r2 ; nop"]
    lines += _mul32("r2", y, orow) + [f"add {outb}, {outb}, r2 ; nop"]
    rows = [rg.take() for _ in range(k)]
    lines.append(f"nop ; mov {rows[0]}, {inb}")
    lines += [f"add {rows[i]}, {rows[i - 1]}, {irow} ; nop" for i in range(1, k)]
    x, rem, acc, c16 = rg.take(), rg.take(), rg.take(), rg.take()
    lines += ["nop ; mov r0, 8", f"shl {c16}, r0, 1 ; nop", "eidx r0 ; nop", f"nop ; mov {x}, r0", f"sub r1, {wo}, r0 ; nop", f"add {rem}, r1, 15 ; nop",
              "shl r0, r0, 2 ; nop", f"add {outb}, {outb}, r0 ; nop", f"sub {wo}, {wo}, 1 ; nop"]   # wo = last column
    oidx, ninf, sw, s1, idx0, wcols, ybase, rowoff = (rg.take() for _ in range(8))
    lines += [f"nop ; nop ; ldunifrf.{r}" for r in (oidx, ninf, sw, s1, idx0, wcols)]
    # index output: plane and row are twice the value output's (int64), 8 bytes per lane
    lines += _mul32("r2", z, oplane) + ["shl r2, r2, 1 ; nop", f"add {oidx}, {oidx}, r2 ; nop"]
    lines += _mul32("r2", y, orow) + ["shl r2, r2, 1 ; nop", f"add {oidx}, {oidx}, r2 ; nop",
                                      "eidx r0 ; nop", "shl r0, r0, 3 ; nop", f"add {oidx}, {oidx}, r0 ; nop"]
    lines += _mul32("r2", y, sw) + [f"add {ybase}, r2, {idx0} ; nop", f"nop ; mov {rowoff}, 0"]
    lines.append("loop:")
    # read column offset for this vector (clamped column · step)
    lines += [f"umin r0, {x}, {wo} ; nop", f"nop ; umul24 r3, r0, {s4}"]

    def issue(ky: int) -> list[str]:
        out = [f"add r2, {rows[ky]}, r3 ; nop", "nop ; mov tmua, r2"]
        out += [f"add tmua, r2, {4 * kx} ; nop" for kx in range(1, k)]
        return out

    ahead = 2 * k <= WORDS                      # request two rows ahead (k=3: 6 words); otherwise 8 taps ahead
    taps = [(ky, kx) for ky in range(k) for kx in range(k)]

    def one(t: int) -> list[str]:
        ky, kx = taps[t]
        off = 4 * kx
        last = ("nop ; mov tmua, r2" if off == 0 else
                f"add tmua, r2, {off} ; nop" if off < 16 else f"add tmua, r2, {c16} ; nop" if off == 16 else "")
        assert last, "tap column offset must be at most 16 bytes"
        return [f"add r2, {rows[ky]}, r3 ; nop", last]

    if ahead:
        lines += issue(0) + (issue(1) if k > 1 else [])
    else:
        lines += [ln for t in range(min(WORDS, len(taps))) for ln in one(t)]
    lines.append(f"nop ; mov {acc}, {ninf}")
    bidx, cidx = rg.take(), rg.take()
    lines += [f"nop ; umul24 r0, {x}, {s1}", f"add {cidx}, {ybase}, r0 ; nop", f"nop ; mov {bidx}, 0"]
    for ky in range(k):
        for kx in range(k):
            lines += ["nop ; nop ; ldtmu.r1", "fadd r1, r1, 0 ; nop", f"fmax r0, {acc}, r1 ; nop",
                      f"sub.pushz r1, r0, {acc} ; nop", f"nop ; mov.ifna {acc}, r0",
                      f"add.ifna {bidx}, {cidx}, {kx} ; nop" if kx else f"nop ; mov.ifna {bidx}, {cidx}"]
            if not ahead and ky * k + kx + WORDS < len(taps):
                lines += one(ky * k + kx + WORDS)
        if ky + 1 < k:
            lines.append(f"add {cidx}, {cidx}, {wcols} ; nop")
        if ahead and ky + 2 < k:
            lines += issue(ky + 2)
    lines += [f"nop ; mov tmud, {acc}", f"add.pushn {rem}, {rem}, -16 ; nop", f"nop ; mov.ifna tmua, {outb}",
              f"shl r0, {c16}, 2 ; nop", f"add {outb}, {outb}, r0 ; nop"]               # advance output 64 bytes
    lines += [f"nop ; mov tmud, {bidx}", f"nop ; mov.ifna tmua, {oidx}", "nop ; mov tmud, 0",
              f"add r0, {oidx}, 4 ; nop", "nop ; mov.ifna tmua, r0", f"shl r0, {c16}, 3 ; nop",
              f"add {oidx}, {oidx}, r0 ; nop"]                                            # advance index 128 bytes
    lines += [f"add {x}, {x}, {c16} ; nop",
              f"sub.pushz {nvec}, {nvec}, 1 ; nop", "b.anyna loop", "nop ; nop", "nop ; nop", "nop ; nop",
              "tmuwt - ; nop"]
    return "\n".join(lines) + "\n" + END


# ---- fp16 variants: even-width fp16 input (rows word aligned), two values per word. Math is fp32 ----

HALF_ROW_SIZES = (3, 5)      # k-row window held in registers, each input row read once
HALF_TAP_SIZES = (7,)        # read per tap
DW_HALF_UNIFORMS = 15


def _half_taps(vals: list[tuple[str, str]], prod: tuple[str, str]) -> list[str]:
    """r3 = Σ vals[t]·w[t]. w is streamed as fp16 words with ldunifa; tap t is half t%2 of word t//2 (unifa must be
    set to the channel's first word at least 3 instructions earlier). vals[t] = (register, unpack). Afterwards r5.h is
    the half after the taps (the bias)."""
    n = len(vals)
    lines = ["nop ; mov r3, 0", "nop ; nop ; ldunifa"]
    for t in range(n):
        reg, up = vals[t]
        mul = f"fmul {prod[t % 2]}, {reg}.{up}, r5.{'h' if t % 2 else 'l'}"
        if t % 2 and t + 1 < n:
            mul += " ; ldunifa"
        lines.append(f"fadd r3, r3, {prod[(t - 1) % 2]} ; {mul}" if t else f"nop ; {mul}")
    return lines + [f"fadd r3, r3, {prod[(n - 1) % 2]} ; nop"]


def _half_store(val: str, flag: str, outb: str) -> list[str]:
    """Converts fp32 val to fp16 and stores 16 bits to outb in flag lanes (tmuau consumes one store config uniform)."""
    return [f"nop ; fmov {val}.l, {val}", f"nop ; mov tmud, {val}", f"nop ; mov{flag} tmuau, {outb}"]


def _outside(idx: str, last: str, mask: str) -> list[str]:
    """mask = -1 if idx is in [0, last], else 0 (per lane). Uses r1."""
    return [f"sub r1, {last}, {idx} ; nop", f"min.pushn r1, {idx}, r1 ; mov {mask}, -1", f"nop ; mov.ifa {mask}, 0"]


def _dw_half_source(k: int, stride: int) -> str:
    """fp16 depthwise. uniforms: Wo, Ho, input address ([C, H, W], W even, word aligned), input plane bytes, input row
    bytes, pad, output address, output plane bytes, output row bytes, weight address ([C, k·k+1] fp16: k·k taps and the
    bias), channel weight bytes ((k·k+1)·2), lo, hi, H-1, W-1, then one 16-bit store config per output row.

    Workgroup (x, z) owns output columns 16x..16x+15 of channel z and walks down the output rows. For k in
    HALF_ROW_SIZES, like _dw_source, a k-row window is held in registers and each input row is read once (⌊8/k⌋ rows
    requested ahead); for HALF_TAP_SIZES taps are read individually (7 ahead). The kernel does zero padding like
    _dw_source: read rows/columns are clamped to [0, H-1]/[0, W-1], out-of-range columns are zeroed by a per-lane column
    mask, and out-of-range rows by the row flag (row kernel) or a row mask (tap kernel). The value word is the tap
    column's word and the half is picked by a column-parity shift (the parity of a lane's first tap column depends on
    the lane and pad). Weights and bias are streamed with ldunifa per output vector. Result = clamp(Σ w·x + b) stored
    as fp16. Lanes past the end of Wo clamp the read column to the last output column and have the store masked by a
    flag."""
    if stride not in DW_STRIDES or k not in HALF_ROW_SIZES + HALF_TAP_SIZES:
        raise ValueError(f"fp16 depthwise {k}x{k} stride {stride}")
    rg = _Regs()
    vx, z, u, lines = _dw_head(rg, DW_HALF_UNIFORMS)
    wo, ho, inb, plane, irow, pad, outb, oplane, orow, wbase, wstep, lo, hi, hm1, wm1 = u
    lines += _mul32("r2", z, plane) + [f"add {inb}, {inb}, r2 ; nop"]
    lines += _mul32("r2", z, oplane) + [f"add {outb}, {outb}, r2 ; nop"]
    lines += _mul32("r2", z, wstep) + [f"add {wbase}, {wbase}, r2 ; nop"]
    ox = rg.take()
    lines += ["eidx r0 ; nop", f"shl r1, {vx}, 4 ; nop", f"add {ox}, r1, r0 ; nop",
              f"shl r1, {ox}, 1 ; nop", f"add {outb}, {outb}, r1 ; nop"]
    # lane's first tap column c0 = min(ox, Wo-1)·stride - pad (may be negative)
    ixb = rg.take()
    lines += [f"sub r1, {wo}, 1 ; nop", f"umin r0, {ox}, r1 ; nop"]
    lines += (["shl r0, r0, 1 ; nop"] if stride == 2 else [])
    lines += [f"sub {ixb}, r0, {pad} ; nop"]
    sh = (rg.take(), rg.take())          # shift for even/odd kx (0, 16). Shifts use only the low 5 bits, so -16 is 16
    lines += [f"and r1, {ixb}, 1 ; nop", f"shl {sh[0]}, r1, 4 ; nop", f"add {sh[1]}, {sh[0]}, -16 ; nop"]
    offs = [rg.take() for _ in range(k)]
    cmask = [rg.take() for _ in range(k)]
    for kx in range(k):                  # tap column kx: word offset = (clamped col · 2) & -4, mask 0 if out of range
        lines += [f"add r0, {ixb}, {kx} ; nop" if kx else f"nop ; mov r0, {ixb}",
                  "max r1, r0, 0 ; nop", f"min r1, r1, {wm1} ; nop", "shl r1, r1, 1 ; nop",
                  f"and {offs[kx]}, r1, -4 ; nop"] + _outside("r0", wm1, cmask[kx])

    def pick(reg: str, kx: int) -> list[str]:            # tap column kx's half to the low bits, 0 if out of range
        return [f"shr {reg}, {reg}, {sh[kx % 2]} ; nop", f"and {reg}, {reg}, {cmask[kx]} ; nop"]

    if k in HALF_ROW_SIZES:
        ahead = WORDS // k
        fy, cy = rg.take(), rg.take()                      # next input row to request, next input row to receive
        win = [[rg.take() for _ in range(k)] for _ in range(k)]
        lines += ["nop ; mov r0, 0", f"sub {fy}, r0, {pad} ; nop", f"nop ; mov {cy}, {fy}"]

        def fetch() -> list[str]:
            return [f"max r0, {fy}, 0 ; nop", f"min r0, r0, {hm1} ; nop", f"nop ; umul24 r0, r0, {irow}",
                    f"add r0, {inb}, r0 ; nop", *[f"add tmua, r0, {offs[kx]} ; nop" for kx in range(k)],
                    f"add {fy}, {fy}, 1 ; nop"]

        def take(row: list[str]) -> list[str]:          # receive row cy into row, 0 if the row is out of range
            out = [f"nop ; nop ; ldtmu.{r}" for r in row]
            for kx in range(k):
                out += pick(row[kx], kx)
            out += [f"sub r1, {hm1}, {cy} ; nop", f"min.pushn r1, {cy}, r1 ; nop"] + _zero(row, ".ifa")
            return out + [f"add {cy}, {cy}, 1 ; nop"] + fetch()

        for _ in range(ahead):
            lines += fetch()
        for i in range(k - stride):
            lines += take(win[stride + i])
        lines += ["loop:", f"nop ; mov unifa, {wbase}"]
        for ky in range(k - stride):
            lines += [f"nop ; mov {a}, {b}" for a, b in zip(win[ky], win[ky + stride])]
        for i in range(stride):
            lines += take(win[k - stride + i])
        lines += _half_taps([(win[t // k][t % k], "l") for t in range(k * k)], ("r1", "r2"))
        tail = ["nop ; nop ; ldtmu.r0"] * (k * ahead)
    else:
        ry = rg.take()                                     # first tap row of the output row (may be negative)
        rowb = [rg.take() for _ in range(k)]
        rmask = [rg.take() for _ in range(k)]
        lines += ["nop ; mov r0, 0", f"sub {ry}, r0, {pad} ; nop"]
        taps = [(ky, kx) for ky in range(k) for kx in range(k)]

        def issue(t: int) -> str:
            ky, kx = taps[t]
            return f"add tmua, {offs[kx]}, {rowb[ky]} ; nop"

        ahead = WORDS - 1
        n = len(taps)
        lines.append("loop:")
        for ky in range(k):                                # tap row ky: clamped row address, mask 0 if out of range
            lines += [f"add r0, {ry}, {ky} ; nop" if ky else f"nop ; mov r0, {ry}",
                      "max r1, r0, 0 ; nop", f"min r1, r1, {hm1} ; nop", f"nop ; umul24 r1, r1, {irow}",
                      f"add {rowb[ky]}, {inb}, r1 ; nop"] + _outside("r0", hm1, rmask[ky])
        lines.append(f"nop ; mov unifa, {wbase}")
        lines += [issue(t) for t in range(min(ahead, n))]
        lines += ["nop ; mov r3, 0", "nop ; nop ; ldunifa"]
        for t in range(n):
            ky, kx = taps[t]
            lines.append((issue(t + ahead) if t + ahead < n else "nop ; nop") + " ; ldtmu.r1")
            lines += pick("r1", kx) + [f"and r1, r1, {rmask[ky]} ; nop"]
            cur, prev = ("r0", "r2")[t % 2], ("r0", "r2")[(t - 1) % 2]
            mul = f"fmul {cur}, r1.l, r5.{'h' if t % 2 else 'l'}"
            if t % 2 and t + 1 < n:
                mul += " ; ldunifa"
            lines.append(f"fadd r3, r3, {prev} ; {mul}" if t else f"nop ; {mul}")
        lines += [f"fadd r3, r3, {('r0', 'r2')[(n - 1) % 2]} ; nop", f"add {ry}, {ry}, {stride} ; nop"]
        tail = []
    lines += [f"fadd r0, r3, r5.h ; nop", f"fmax r0, r0, {lo} ; nop", f"fmin r0, r0, {hi} ; nop",
              f"sub.pushn r1, {ox}, {wo} ; nop"] + _half_store("r0", ".ifa", outb)
    lines += [f"add {outb}, {outb}, {orow} ; nop",
              f"sub.pushz {ho}, {ho}, 1 ; nop", "b.anyna loop", "nop ; nop", "nop ; nop", "nop ; nop"]
    lines += tail + ["tmuwt - ; nop"]
    return "\n".join(lines) + "\n" + END


def _max_half_source(k: int) -> str:
    """fp16 max pooling. uniforms as in _max_source, except the column step is stride·2, input/output addresses and
    plane/row bytes are in fp16 terms (input is even width, padded with -inf), and one 16-bit store config per vector
    follows at the end. Lane tap addresses are rounded down to a word for the read and the half is picked by an
    address-parity shift (a lane's column parity is the same for every vector: x advances by 16)."""
    rg = _Regs()
    y, z, tmp, wo, nvec, s4, inb, plane, irow, srow, outb, oplane, orow = (rg.take() for _ in range(13))
    lines = ["shl r0, rf2, -16 ; nop", f"shr {z}, r0, -16 ; nop", f"shr {y}, rf0, -16 ; nop"]
    lines += [f"nop ; nop ; ldunifrf.{r}" for r in (wo, nvec, s4, inb, plane, irow, srow, outb, oplane, orow)]
    lines += _mul32("r2", z, plane) + [f"add {inb}, {inb}, r2 ; nop"]
    lines += _mul32("r2", y, srow) + [f"add {inb}, {inb}, r2 ; nop"]
    lines += _mul32("r2", z, oplane) + [f"add {outb}, {outb}, r2 ; nop"]
    lines += _mul32("r2", y, orow) + [f"add {outb}, {outb}, r2 ; nop"]
    rows = [rg.take() for _ in range(k)]
    lines.append(f"nop ; mov {rows[0]}, {inb}")
    lines += [f"add {rows[i]}, {rows[i - 1]}, {irow} ; nop" for i in range(1, k)]
    x, acc, c16 = rg.take(), rg.take(), rg.take()
    sh = (rg.take(), rg.take())
    lines += ["nop ; mov r0, 8", f"shl {c16}, r0, 1 ; nop", "eidx r0 ; nop", f"nop ; mov {x}, r0",
              "shl r1, r0, 1 ; nop", f"add {outb}, {outb}, r1 ; nop", f"sub {wo}, {wo}, 1 ; nop",
              f"nop ; umul24 r1, r0, {s4}", "and r1, r1, 2 ; nop", f"shl {sh[0]}, r1, 3 ; nop",
              f"add {sh[1]}, {sh[0]}, -16 ; nop"]
    oidx, ninf, sw, s1, idx0, wcols, ybase = (rg.take() for _ in range(7))
    lines += [f"nop ; nop ; ldunifrf.{r}" for r in (oidx, ninf, sw, s1, idx0, wcols)]
    lines += _mul32("r2", z, oplane) + ["shl r2, r2, 2 ; nop", f"add {oidx}, {oidx}, r2 ; nop"]
    lines += _mul32("r2", y, orow) + ["shl r2, r2, 2 ; nop", f"add {oidx}, {oidx}, r2 ; nop",
                                      "eidx r0 ; nop", "shl r0, r0, 3 ; nop", f"add {oidx}, {oidx}, r0 ; nop"]
    lines += _mul32("r2", y, sw) + [f"add {ybase}, r2, {idx0} ; nop"]
    taps = [(ky, kx) for ky in range(k) for kx in range(k)]
    lines.append("loop:")
    lines += [f"umin r0, {x}, {wo} ; nop", f"nop ; umul24 r3, r0, {s4}"]

    def one(t: int) -> list[str]:
        ky, kx = taps[t]
        add = [f"add r2, r2, {2 * kx} ; nop"] if kx else []
        return [f"add r2, {rows[ky]}, r3 ; nop", *add, "and tmua, r2, -4 ; nop"]

    lines += [ln for t in range(min(WORDS, len(taps))) for ln in one(t)]
    lines.append(f"nop ; mov {acc}, {ninf}")
    bidx, cidx = rg.take(), rg.take()
    lines += [f"nop ; umul24 r0, {x}, {s1}", f"add {cidx}, {ybase}, r0 ; nop", f"nop ; mov {bidx}, 0"]
    for t, (ky, kx) in enumerate(taps):
        lines += ["nop ; nop ; ldtmu.r1", f"shr r1, r1, {sh[kx % 2]} ; nop", "fadd r1, r1.l, 0 ; nop",
                  f"fmax r0, {acc}, r1 ; nop", f"sub.pushz r1, r0, {acc} ; nop", f"nop ; mov.ifna {acc}, r0",
                  f"add.ifna {bidx}, {cidx}, {kx} ; nop" if kx else f"nop ; mov.ifna {bidx}, {cidx}"]
        if t + WORDS < len(taps):
            lines += one(t + WORDS)
        if kx == k - 1 and ky + 1 < k:
            lines.append(f"add {cidx}, {cidx}, {wcols} ; nop")
    lines += [f"sub.pushn r1, {wo}, {x} ; nop"]                                   # A = column past Wo
    lines += [f"nop ; fmov {acc}.l, {acc}", f"nop ; mov tmud, {acc}", f"nop ; mov.ifna tmuau, {outb}",
              f"shl r0, {c16}, 1 ; nop", f"add {outb}, {outb}, r0 ; nop"]               # advance output 32 bytes
    lines += [f"nop ; mov tmud, {bidx}", f"nop ; mov.ifna tmua, {oidx}", "nop ; mov tmud, 0",
              f"add r0, {oidx}, 4 ; nop", "nop ; mov.ifna tmua, r0", f"shl r0, {c16}, 3 ; nop",
              f"add {oidx}, {oidx}, r0 ; nop"]                                            # advance index 128 bytes
    lines += [f"add {x}, {x}, {c16} ; nop",
              f"sub.pushz {nvec}, {nvec}, 1 ; nop", "b.anyna loop", "nop ; nop", "nop ; nop", "nop ; nop",
              "tmuwt - ; nop"]
    return "\n".join(lines) + "\n" + END


def source_half(kind: str, k: int, stride: int = 1) -> str:
    """fp16 window kernels: dw (k = 3, 5, 7, stride 1, 2), max (k = MAX_SIZES)."""
    return _dw_half_source(k, stride) if kind == "dw" else _max_half_source(k)


@dataclass(frozen=True)
class Planes:
    """C planes [C, H, W], contiguous fp32 (plane stride H·W·4, row stride W·4)."""
    addr: int
    c: int
    h: int
    w: int


def _check(k: int, ho: int, wo: int, cols_max: int) -> None:
    if k not in MAX_SIZES:
        raise ValueError(f"no {k}x{k} window kernel")
    if ho > MAX_YZ:
        raise ValueError(f"output height {ho} > {MAX_YZ}")
    if cols_max % 16:
        raise ValueError("cols_max must be a multiple of 16")


def _chunks(c: int, wo: int, cols_max: int) -> list[tuple[int, int, int, int]]:
    """(first channel, channel count, first column, column count): channels split by the dispatch limit, output
    columns by cols_max."""
    return [(c0, min(MAX_YZ, c - c0), x0, min(cols_max, wo - x0))
            for c0 in range(0, c, MAX_YZ) for x0 in range(0, wo, cols_max)]


def plan(kind: str, k: int, src: Planes, stride: int, out: int, ho: int, wo: int, out_idx: int = 0, pad: int = 0,
         orig_w: int = 0, cols_max: int = COLS_MAX) -> list[Dispatch]:
    """Max pooling. src is planes padded with -inf, out is contiguous [C, Ho, Wo], out_idx is [C, Ho, Wo] int64, plus
    pad and the unpadded W. Each chunk shifts the address and first index by its starting column."""
    if kind != "max":
        raise ValueError(f"window kernel {kind}: use plan_dw for depthwise")
    _check(k, ho, wo, cols_max)
    if (ho - 1) * stride + k > src.h or (wo - 1) * stride + k > src.w:
        raise ValueError("output is larger than the padded input")
    if ho == 0 or wo == 0 or src.c == 0:
        return []
    out_list = []
    for c0, cn, x0, xn in _chunks(src.c, wo, cols_max):
        uni = [xn, -(-xn // 16), stride * 4, src.addr + c0 * src.h * src.w * 4 + x0 * stride * 4,
               src.h * src.w * 4, src.w * 4, stride * src.w * 4, out + (c0 * ho * wo + x0) * 4, ho * wo * 4, wo * 4,
               out_idx + (c0 * ho * wo + x0) * 8, f32bits(float("-inf")), stride * orig_w, stride,
               (x0 * stride - (pad * orig_w + pad)) & 0xFFFFFFFF, orig_w]
        out_list.append(Dispatch((1, ho, cn), 16, 16, FLAGS, uni))
    return out_list


def plan_dw(k: int, src: Planes, stride: int, pad: int, out: int, ho: int, wo: int, weight: int, bias: int,
            bias_step: int, clamp: tuple[float, float] = (-math.inf, math.inf),
            quant: tuple[float, int, int] | None = None) -> list[Dispatch]:
    """depthwise. src is unpadded [C, H, W], out is contiguous [C, Ho, Wo], weight is [C, k, k], bias is the channel
    bias (stride bias_step: 4; with no bias, a single zero word and 0). Result = clamp(Σ w·x + bias). The kernel
    emulates zero padding (pad). With quant = (1/s_x, zero point, channel stride bytes) the result is quantized to
    int8 and written to out + c·stride + y·Wo + x (dwq, builds input B [K16, N32] of a 1x1 int8 conv directly).
    Dispatch (⌈Wo/16⌉, 1, C) (channels split by MAX_YZ)."""
    if k not in SIZES + STREAM_SIZES or stride not in DW_STRIDES:
        raise ValueError(f"no depthwise {k}x{k} stride {stride} (7×7 uses plan_dw_tap)")
    if quant and k not in SIZES:
        raise ValueError(f"quantized-output depthwise supports only {SIZES}")
    if pad < 0 or (ho - 1) * stride + k > src.h + 2 * pad or (wo - 1) * stride + k > src.w + 2 * pad:
        raise ValueError("output is larger than the padded input")
    if ho == 0 or wo == 0 or src.c == 0:
        return []
    if -(-wo // 16) > MAX_YZ:
        raise ValueError(f"output width {wo}")
    oplane, orow = (quant[2], wo) if quant else (ho * wo * 4, wo * 4)
    out_list = []
    for c0 in range(0, src.c, MAX_YZ):
        uni = [wo, ho, src.addr + c0 * src.h * src.w * 4, src.h * src.w * 4, src.w * 4, pad, out + c0 * oplane,
               oplane, orow, weight + c0 * k * k * 4, src.h - 1, src.w - 1, bias + c0 * bias_step, bias_step,
               f32bits(clamp[0]), f32bits(clamp[1])]
        assert len(uni) == DW_UNIFORMS
        if quant:
            uni += [f32bits(quant[0]), f32bits(float(quant[1])), f32bits(-128.0), f32bits(127.0)] + [CFG_U8_STORE] * ho
        out_list.append(Dispatch((-(-wo // 16), 1, min(MAX_YZ, src.c - c0)), 16, 16, FLAGS, uni))
    return out_list


def plan_dw_tap(k: int, src: Planes, stride: int, out: int, ho: int, wo: int, weight: int, bias: int,
                bias_step: int, clamp: tuple[float, float] = (-math.inf, math.inf)) -> list[Dispatch]:
    """depthwise k×k (TAP_SIZES). src is zero-padded [C, Hp, Wp], out is contiguous [C, Ho, Wo], weight is [C, k, k],
    bias as in plan_dw. Dispatch (⌈Wo/16⌉, 1, C) (channels split by MAX_YZ)."""
    if k not in TAP_SIZES or stride not in DW_STRIDES:
        raise ValueError(f"no depthwise {k}x{k} stride {stride}")
    if (ho - 1) * stride + k > src.h or (wo - 1) * stride + k > src.w:
        raise ValueError("output is larger than the padded input")
    if ho == 0 or wo == 0 or src.c == 0:
        return []
    if -(-wo // 16) > MAX_YZ:
        raise ValueError(f"output width {wo}")
    out_list = []
    for c0 in range(0, src.c, MAX_YZ):
        uni = [wo, ho, src.addr + c0 * src.h * src.w * 4, src.h * src.w * 4, src.w * 4, stride * src.w * 4,
               out + c0 * ho * wo * 4, ho * wo * 4, wo * 4, weight + c0 * k * k * 4, bias + c0 * bias_step, bias_step,
               f32bits(clamp[0]), f32bits(clamp[1])]
        assert len(uni) == TAP_UNIFORMS
        out_list.append(Dispatch((-(-wo // 16), 1, min(MAX_YZ, src.c - c0)), 16, 16, FLAGS, uni))
    return out_list


def plan_dw_half(k: int, src: Planes, stride: int, pad: int, out: int, ho: int, wo: int, wpack: int,
                 clamp: tuple[float, float] = (-math.inf, math.inf)) -> list[Dispatch]:
    """fp16 depthwise. src is fp16 [C, H, W] (W even, address word aligned; the kernel treats the pad border as 0), out
    is contiguous fp16 [C, Ho, Wo], wpack is fp16 [C, k·k+1] (taps and bias, address word aligned)."""
    if k not in HALF_ROW_SIZES + HALF_TAP_SIZES or stride not in DW_STRIDES:
        raise ValueError(f"no fp16 depthwise {k}x{k} stride {stride}")
    if src.w % 2 or src.addr % 4 or wpack % 4:
        raise ValueError("fp16 depthwise input must have even width and be word aligned")
    if not 0 <= pad < k or (ho - 1) * stride + k > src.h + 2 * pad or (wo - 1) * stride + k > src.w + 2 * pad:
        raise ValueError(f"fp16 depthwise pad {pad}: output {ho}x{wo} does not fit input {src.h}x{src.w}")
    if ho == 0 or wo == 0 or src.c == 0:
        return []
    if -(-wo // 16) > MAX_YZ:
        raise ValueError(f"output width {wo}")
    wstep = (k * k + 1) * 2
    out_list = []
    for c0 in range(0, src.c, MAX_YZ):
        uni = [wo, ho, src.addr + c0 * src.h * src.w * 2, src.h * src.w * 2, src.w * 2, pad,
               out + c0 * ho * wo * 2, ho * wo * 2, wo * 2, wpack + c0 * wstep, wstep,
               f32bits(clamp[0]), f32bits(clamp[1]), src.h - 1, src.w - 1]
        assert len(uni) == DW_HALF_UNIFORMS
        out_list.append(Dispatch((-(-wo // 16), 1, min(MAX_YZ, src.c - c0)), 16, 16, FLAGS,
                                 uni + [CFG_U16_STORE] * ho))
    return out_list


def plan_max_half(k: int, src: Planes, stride: int, out: int, ho: int, wo: int, out_idx: int, pad: int,
                  orig_w: int, cols_max: int = COLS_MAX) -> list[Dispatch]:
    """fp16 max pooling. src is even-width fp16 planes padded with -inf (address word aligned), out is fp16 [C, Ho, Wo],
    out_idx is int64."""
    _check(k, ho, wo, cols_max)
    if src.w % 2 or src.addr % 4:
        raise ValueError("fp16 max pooling input must have even width and be word aligned")
    if (ho - 1) * stride + k > src.h or (wo - 1) * stride + k > src.w:
        raise ValueError("output is larger than the padded input")
    if ho == 0 or wo == 0 or src.c == 0:
        return []
    out_list = []
    for c0, cn, x0, xn in _chunks(src.c, wo, cols_max):
        nvec = -(-xn // 16)
        uni = [xn, nvec, stride * 2, src.addr + c0 * src.h * src.w * 2 + x0 * stride * 2,
               src.h * src.w * 2, src.w * 2, stride * src.w * 2, out + (c0 * ho * wo + x0) * 2, ho * wo * 2, wo * 2,
               out_idx + (c0 * ho * wo + x0) * 8, f32bits(float("-inf")), stride * orig_w, stride,
               (x0 * stride - (pad * orig_w + pad)) & 0xFFFFFFFF, orig_w]
        out_list.append(Dispatch((1, ho, cn), 16, 16, FLAGS, uni + [CFG_U16_STORE] * nvec))
    return out_list


SOURCES = {f"window/max{k}.qasm": (lambda k=k: source("max", k)) for k in MAX_SIZES}
SOURCES.update({f"window/{kind}{k}s{s}.qasm": (lambda kind=kind, k=k, s=s: source(kind, k, s))
                for kind in ("dw", "dwq") for k in (DW_SIZES if kind == "dw" else SIZES) for s in DW_STRIDES})
SOURCES.update({f"window/max{k}_h.qasm": (lambda k=k: source_half("max", k)) for k in MAX_SIZES})
SOURCES.update({f"window/dw{k}s{s}_h.qasm": (lambda k=k, s=s: source_half("dw", k, s))
                for k in HALF_ROW_SIZES + HALF_TAP_SIZES for s in DW_STRIDES})
