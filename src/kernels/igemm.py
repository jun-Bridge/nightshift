"""int8 GEMM kernel: C = A·B. A is M×K, B is K×N (int8, row-major), C is M×N (int32, row-major).

Uses the kernels/sgemm.py skeleton (A panel `ldunifa` stream, 3-stage B prefetch, 16 × 32 tiles, tile table) with three
differences.
- Multiply is `smul24` (low 32 bits of a 24-bit signed product), accumulate is `add` (int32). One instruction = one
  multiply + one accumulate (unpaired path). Sums of int8 products cannot overflow while |K × 128 × 128| < 2^31
  (K < 131072).
- A panels are packed as int32 (sign-extended) (`pack_a16_i8`), because `ldunifa` works in 32-bit units.
- B is read as int8 directly. An 8-bit sign-extending read needs no unpack instructions, and memory traffic is 1/4 of
  fp32. This read format takes one config uniform per read (`tmuau`), so two configs per step are laid out at the end
  of the uniform array.
"""

from __future__ import annotations

import struct

from .sgemm import (
    COLS, D, END, FLAGS, ROWS, U, Dispatch, _acc, check_shape, packed_bytes, table_bytes, tile_order,
    tile_table,
)

__all__ = ["CFG_I8", "DQ_DESC_BYTES", "GROUP", "Dispatch", "check_shape", "dq_table", "igemm_dispatch",
           "igemm_dq_dispatch", "igemm_dq_source", "igemm_source", "pack_dispatch", "pack_source", "packed_bytes",
           "table_bytes", "tile_order", "tile_table"]

# 32 consecutive workgroups take 32 strips of the same A panel in turn (row-major per panel at 1024 columns). The 8
# running at once read the same panel, so uniform cache misses drop to K/4 via slice sharing. Since B is int8, the L2T
# cost of reading several strips at once is smaller than that gain (order experiment, kernel only: panel 4 × strip 2
# 16.2, 1 × 8 19.5, 1 × 16 20.1, 1 × 32 20.6 GOPS).
GROUP = (1, 32)

# TMU general read config: general read (op 15), per pixel, 8-bit sign extend (Mesa nir_to_vir.c)
CFG_I8 = 0xFFFFFF00 | (15 << 3) | 0x80 | 0


def _head() -> list[str]:
    return [f"add {_acc(31)}, {_acc(31)}, r4 ; mov tmuau, rf8 ; ldtmu.r0",
            "add tmuau, rf8, r2 ; add rf8, rf8, r3 ; ldtmu.r1"]


def _compute(c: int) -> str:
    q = c % 2
    add = "umin rf8, rf8, rf10" if c == 0 else f"add {_acc(c - 1)}, {_acc(c - 1)}, r4"
    return f"{add} ; smul24 r4, r5, r{q}" + (" ; ldunifa" if q == 1 else "")


HEAD_UNIFORMS = 7


def _loop(u: int, d: int) -> list[str]:
    """Zero the accumulators and run the K loop (r2 = 16, r3 = B row bytes, after rf8/rf10 are set). On exit 2d reads
    are still outstanding."""
    lines = [f"and {_acc(2 * i)}, r1, 0 ; mov {_acc(2 * i + 1)}, 0" for i in range(16)]
    lines.append("nop ; nop ; ldunifa")
    for _ in range(d):
        lines += ["nop ; mov tmuau, rf8", "add tmuau, rf8, r2 ; add rf8, rf8, r3", "umin rf8, rf8, rf10 ; nop"]
    lines.append("nop ; mov r4, 0")
    step_tail = [_compute(c) for c in range(1, 32)]
    lines += _head() + [_compute(0)]
    lines += ["loop:", "sub.pushz rf2, rf2, 1 ; nop"] + step_tail
    for _ in range(u - 1):
        lines += _head() + [_compute(0)] + step_tail
    return lines + ["b.anyna loop"] + _head() + [_compute(0)]


def igemm_source(u: int = U, d: int = D) -> str:
    """uniform: tile table, iteration count (K/u), B row bytes (N), last row offset ((K-1)*N), 16, C row bytes (4N), 64,
    then 2*(d + K + 1) B read configs (filled in by igemm_dispatch)."""
    if d < 1 or 2 * d + 1 > 8:
        raise ValueError("outstanding reads exceed 8 words")
    lines = [f"nop ; nop ; ldunifrf.rf{r}" for r in (1, 2, 3, 4, 11, 12, 13)]
    lines += [
        "shl r0, rf0, -16 ; nop", "shr r0, r0, -16 ; nop", "shl r0, r0, 4 ; nop", "add r0, rf1, r0 ; nop",
        "nop ; mov tmua, r0", "add tmua, r0, 4 ; nop", "add tmua, r0, 8 ; nop",
        "eidx r1 ; nop", "shl r2, r1, 2 ; nop",
        "nop ; nop ; ldtmu.rf5", "nop ; nop ; ldtmu.rf6", "nop ; nop ; ldtmu.rf7",
        "add rf8, rf6, r1 ; mov unifa, rf5",        # rf8 = B request pointer (lane column, bytes)
        "add rf9, rf7, r2 ; mov r3, rf3",           # rf9 = C pointer, r3 = B row bytes
        "add rf10, rf8, rf4 ; nop",                 # rf10 = last row
        "nop ; mov r2, rf11",                       # r2 = 16 (q=1 column offset, bytes)
    ]
    lines += _loop(u, d)
    lines += ["nop ; nop ; ldtmu.r0"] * (2 * d)
    lines += ["nop ; mov r2, rf13", "nop ; mov r3, rf12"]
    for r in range(ROWS):
        lines += [f"nop ; mov tmud, {_acc(2 * r)}", "nop ; mov tmua, rf9",
                  f"nop ; mov tmud, {_acc(2 * r + 1)}", "add tmua, rf9, r2 ; add rf9, rf9, r3"]
    lines.append("tmuwt - ; nop")
    return "\n".join(lines) + "\n" + END


def pack_source() -> str:
    """int8 A → int32 panels. uniform: A, Ap, A row bytes (K), source panel bytes (16K), packed panel bytes (64K), 64.
    2-D dispatch: X = 16-column chunk c, Y = panel p. Layout matches the fp32 pack_a16.

    Lane r reads the 16 bytes (4 words) of row 16p+r as 32-bit words, unpacks them with shifts (shl/asr, a shift of 24
    is written as -8) and writes Ap[p][k][r] for each k. One write is 16 lanes × 64 contiguous bytes, i.e. one line.
    The first version (lanes owning columns via 8-bit sign-extending reads, writes scattered over 16 lines) took
    5.7 ms at 1024², mostly in the scattered writes.
    """
    lines = [f"nop ; nop ; ldunifrf.rf{r}" for r in (1, 2, 3, 4, 5, 9)]
    lines += [
        "shl r0, rf0, -16 ; nop", "shr r0, r0, -16 ; nop",       # r0 = c
        "shr r1, rf0, -16 ; nop",                                 # r1 = p
        "eidx rf8 ; mov r3, rf4",                                 # rf8 = r
        "nop ; umul24 r3, r1, r3",                                # p * 16K
        "shl r4, r0, 4 ; nop",
        "add r4, r4, r3 ; mov r3, rf3",                           # p*16K + 16c, r3 = K
        "nop ; mov r2, rf8",
        "nop ; umul24 r2, r2, r3",                                # r * K
        "add r4, r4, r2 ; nop",
        "add rf6, rf1, r4 ; mov r3, rf5",                         # rf6 = A[16p+r][16c]
        "nop ; umul24 r3, r1, r3",                                # p * 64K
        "shl r4, r0, 10 ; nop", "add r4, r4, r3 ; nop",
        "shl r2, rf8, 2 ; nop", "add r4, r4, r2 ; nop",
        "add rf7, rf2, r4 ; nop",                                 # rf7 = Ap[p][16c][r]
        "nop ; mov tmua, rf6", "add tmua, rf6, 4 ; nop", "add tmua, rf6, 8 ; nop", "add tmua, rf6, 12 ; nop",
        "nop ; mov r3, rf9",                                      # r3 = 64 (next k)
    ]
    for _ in range(4):
        lines.append("nop ; nop ; ldtmu.r0")
        for shift in (-8, -16, 8, 0):                             # bytes 0..3 = k order (little-endian)
            if shift:
                lines += [f"shl r1, r0, {shift} ; nop", "asr r1, r1, -8 ; nop"]
            else:
                lines.append("asr r1, r0, -8 ; nop")
            lines += ["nop ; mov tmud, r1", "add rf7, rf7, r3 ; mov tmua, rf7"]
    lines.append("tmuwt - ; nop")
    return "\n".join(lines) + "\n" + END


def pack_dispatch(m: int, k: int, a: int, ap: int) -> Dispatch:
    check_shape(m, COLS, k)
    return Dispatch((k // 16, m // ROWS, 1), 16, 16, FLAGS, [a, ap, k, 16 * k, 64 * k, 64])


def igemm_dispatch(m: int, n: int, k: int, table: int, u: int = U, d: int = D) -> Dispatch:
    check_shape(m, n, k)
    tiles = (m // ROWS) * (n // COLS)
    # Workgroup count limit and per-tile K (same value as fp32 matmul.K_MAX). The int8 plan does the splitting.
    if not 0 < tiles <= 65535 or k > 8192:
        raise ValueError(f"igemm {tiles} tiles, K {k}: one dispatch needs 1 to 65535 tiles and K ≤ 8192")
    head = [table, k // u, n, (k - 1) * n, 16, 4 * n, 64]
    assert len(head) == HEAD_UNIFORMS
    return Dispatch((tiles, 1, 1), 16, 16, FLAGS, head + [CFG_I8] * (2 * (d + k + 1)))


DQ_HEAD_UNIFORMS = 10
DQ_DESC_BYTES = 32       # row: A panel, B strip, C tile, valid cols, epilogue (scale/bias), -valid rows, residual, 0


def igemm_dq_source(u: int = U, d: int = D, res: bool = False) -> str:
    """igemm + epilogue: writes out[o, j] = min(max(itof(C[o, j])·scale[o] + bias[o] (+ R[o, j]), lo), hi) directly as
    fp32. This removes the int32 C buffer and the separate dequant, hardtanh and add passes.

    uniform: tile table, iteration count (K/u), B row bytes (N32), (K-1)·N32, 16, output row bytes (o stride),
    16·column stride, column stride (j stride: 4 for contiguous output, row bytes for linear's transposed output), lo,
    hi, the residual's last element address if res, then the B read configs (same as igemm).
    The epilogue table is [M16, 2] fp32 (scale, bias interleaved), read per row with two `ldunifarf` (same for all
    lanes).
    Only valid rows (o < m) and columns (j < n) are written. Row r's write flag is
    max(lane column - valid columns, r - valid rows) < 0.
    res (residual add, fuse_add): R has the same layout as the output (table residual tile + o·ldc + j·ldl) and is read
    one row ahead (2 words outstanding; reading two or three rows ahead was not faster: read bandwidth is the limit).
    Read addresses are clamped to the last element address (umin): invalid lanes still read inside the buffer, and
    their values are not written."""
    if d < 1 or 2 * d + 1 > 8:
        raise ValueError("outstanding reads exceed 8 words")
    lines = [f"nop ; nop ; ldunifrf.rf{r}" for r in (1, 2, 3, 4, 11, 12, 13, 14, 50, 51, *((54,) if res else ()))]
    lines += [
        "shl r0, rf0, -16 ; nop", "shr r0, r0, -16 ; nop", "shl r0, r0, 5 ; nop", "add r0, rf1, r0 ; nop",
        "nop ; mov tmua, r0", "add tmua, r0, 4 ; nop", "add tmua, r0, 8 ; nop", "add tmua, r0, 12 ; nop",
        "add r0, r0, 8 ; nop", "add r0, r0, 8 ; nop",
        "nop ; mov tmua, r0", "add tmua, r0, 4 ; nop", *(["add tmua, r0, 8 ; nop"] if res else []),
        "eidx r1 ; nop",
        "nop ; nop ; ldtmu.rf5", "nop ; nop ; ldtmu.rf6", "nop ; nop ; ldtmu.rf7",
        "nop ; nop ; ldtmu.rf56", "nop ; nop ; ldtmu.rf57", "nop ; nop ; ldtmu.rf58",
        *(["nop ; nop ; ldtmu.rf59"] if res else []),
        "nop ; umul24 r2, r1, rf14",                # lane column · column stride
        "add rf8, rf6, r1 ; mov unifa, rf5",        # rf8 = B request pointer (lane column, bytes)
        "add rf9, rf7, r2 ; mov r3, rf3",           # rf9 = output pointer, r3 = B row bytes
        *(["add rf60, rf59, r2 ; nop"] if res else []),   # rf60 = residual pointer
        "add rf10, rf8, rf4 ; nop",                 # rf10 = last row
        "nop ; mov r2, rf11",                       # r2 = 16 (q=1 column offset, bytes)
    ]
    lines += _loop(u, d)
    lines.append("nop ; mov unifa, rf57")           # epilogue table (the drains below fill the 3 delay slots after it)
    lines += ["nop ; nop ; ldtmu.r0"] * (2 * d)
    lines += ["eidx r0 ; nop", "sub rf52, r0, rf56 ; nop", "sub r0, r0, -16 ; nop", "sub rf53, r0, rf56 ; nop",
              "nop ; mov r2, rf13", "nop ; mov r3, rf12", "nop ; mov r4, rf58"]
    fetch = ["umin tmua, rf60, rf54 ; nop", "add rf63, rf60, r2 ; nop", "umin tmua, rf63, rf54 ; nop"]
    if res:
        lines += fetch
    for r in range(ROWS):
        lines += [f"itof r0, {_acc(2 * r)} ; nop ; ldunifarf.rf48",
                  f"itof r1, {_acc(2 * r + 1)} ; nop ; ldunifarf.rf49",
                  "max.pushn rf55, rf52, r4 ; fmul r0, r0, rf48",      # after 2nd push: A = q=1 valid, B = q=0 valid
                  "max.pushn rf55, rf53, r4 ; fmul r1, r1, rf48",
                  "fadd r0, r0, rf49 ; add r4, r4, 1",
                  "fadd r1, r1, rf49 ; nop"]
        if res:
            lines += ["nop ; nop ; ldtmu.rf61", "nop ; nop ; ldtmu.rf62"]
            if r + 1 < ROWS:                        # request the next row's residual first (before this row's tmud)
                lines += ["add rf60, rf60, r3 ; nop", *fetch]
            lines += ["fadd r0, r0, rf61 ; nop", "fadd r1, r1, rf62 ; nop"]
        lines += ["fmax r0, r0, rf50 ; nop", "fmax r1, r1, rf50 ; nop",
                  "fmin tmud, r0, rf51 ; nop", "nop ; mov.ifb tmua, rf9",
                  "fmin tmud, r1, rf51 ; nop", "add.ifa tmua, rf9, r2 ; add rf9, rf9, r3"]
    lines.append("tmuwt - ; nop")
    return "\n".join(lines) + "\n" + END


def dq_table(m: int, n: int, k: int, ap: int, b: int, out: int, ldc: int, ldl: int, sb: int, res: int = 0,
             group: tuple[int, int] = GROUP) -> bytes:
    """igemm_dq tile table. m, n are the valid row/column counts (rounded up to M16, N32 to count tiles), B is [K, N32]
    int8, out's (o, j) is out + o·ldc + j·ldl, sb is the [M16, 2] epilogue table, res is a residual with the output's
    layout (0 for none). group is the tile order grouping (tuning knob, kernels/tuning.py)."""
    m16, n32 = -(-m // ROWS) * ROWS, -(-n // COLS) * COLS
    rows = []
    for p, s in tile_order(m16, n32, group):
        off = p * ROWS * ldc + s * COLS * ldl
        rows.append(struct.pack("<8I", ap + p * k * ROWS * 4, b + s * COLS, out + off, min(COLS, n - s * COLS),
                                sb + p * ROWS * 8, (p * ROWS - m) & 0xFFFFFFFF, res + off if res else 0, 0))
    return b"".join(rows)


def igemm_dq_dispatch(m16: int, n32: int, k: int, table: int, ldc: int, ldl: int, lo: float, hi: float,
                      refs: tuple[int, ...], u: int = U, d: int = D, res_last: int | None = None) -> Dispatch:
    """refs: buffers whose addresses appear only in the table (A panel, B, output, epilogue table, residual). The
    executor attaches them to the job.
    res_last: the residual's last element address (pairs with igemm_dq_source(res=True), None if absent)."""
    check_shape(m16, n32, k)
    tiles = (m16 // ROWS) * (n32 // COLS)
    if not 0 < tiles <= 65535 or k > 8192:
        raise ValueError(f"igemm {tiles} tiles, K {k}: one dispatch needs 1 to 65535 tiles and K ≤ 8192")
    head = [table, k // u, n32, (k - 1) * n32, 16, ldc, 16 * ldl, ldl, _f32(lo), _f32(hi)]
    assert len(head) == DQ_HEAD_UNIFORMS
    if res_last is not None:
        head.append(res_last)
    return Dispatch((tiles, 1, 1), 16, 16, FLAGS, head + [CFG_I8] * (2 * (d + k + 1)), refs)


def _f32(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


SOURCES = {"gemm/pack_a16_i8.qasm": pack_source, "gemm/igemm_i8.qasm": igemm_source,
           "gemm/igemm_dq.qasm": igemm_dq_source, "gemm/igemm_dqr.qasm": lambda: igemm_dq_source(res=True)}
