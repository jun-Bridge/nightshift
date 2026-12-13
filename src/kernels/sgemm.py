"""sgemm fp32 kernel: C = A·B. A is M×K, B is K×N, C is M×N, all row-major fp32.

Runs as two kernels.
1. pack_a16: rearranges A into 16-row panels. Ap[p][k][r] = A[16p + r][k]. One workgroup per 16-row × 16-column chunk.
2. sgemm_f32: one workgroup per 16-row × 32-column output tile. Lane l owns columns j0+l (q=0) and j0+16+l (q=1) and
   keeps 32 accumulators (rf16 to rf47, slot = 2r+q) in the register file.
   - A: point `unifa` at the panel once, then receive values in order via `ldunifa`. Each a_r feeds two instructions
     (q=0,1), so every q=1 instruction carries an `ldunifa` that lands the next value in r5 (the same instruction
     still reads the old value; confirmed by measurement).
   - B: two 32-bit reads per lane (B[k][j0+l], B[k][j0+16+l]). The head of step k (I0, I1) requests row k+D and
     receives step k's values into r0, r1. At most 2D+1 words are outstanding (7 for D=3, within the limit of 8).
     The requested row stops at the last row (K-1) (umin), so nothing past the end of B is read.
   - Products are added one instruction later via r4: `fadd acc, acc, r4 ; fmul r4, r5, r_q`. Each instruction reads
     only one accumulator from the register file.
   One step = 34 instructions (head 2 + compute 32). One iteration = U steps + counter 1 + branch 1. The 3 branch
   delay slots carry the next step's head (I0, I1, C0). After the last iteration, I0 in the delay slots adds the last
   product, the remaining 2D requests are drained, and C is written.
   Tile info (A panel address, B column address, C address) is read from a table per workgroup. The table order
   groups the 8 concurrent workgroups as 4 panels × 2 column strips so they share A and B in L2T.

Constraints: M % 16 == 0, K % 16 == 0. N can be anything (the table holds the last strip's valid column count). B can
be row-major (K×N) or transposed (W is N×K, the Wᵀ of `linear`) (k stride and lane stride uniforms). kernels/matmul.py
pads M and K. The A panel buffer has PACK_PAD extra bytes at the end (the last `ldunifa` reads the word after the
panel end).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

# QE_CSD_SINGLE_SEG and QE_CSD_PROPAGATE_NANS from libqpu/include/qpu.h. This package also ships in the driver and runs
# without qpu_native.
QE_CSD_SINGLE_SEG = 1 << 1
QE_CSD_PROPAGATE_NANS = 1 << 2

U = 4                   # k steps unrolled per iteration
D = 3                   # B prefetch distance (steps)
ROWS, COLS = 16, 32     # output tile
ACC = 16                # accumulators rf16 to rf47
K_STEP = 16             # K multiple (the pack kernel uses 16-column chunks; sgemm itself only needs a multiple of U)
PACK_PAD = 4096
DESC_BYTES = 16         # one tile table row: A panel, B strip, C, valid column count
FLAGS = QE_CSD_SINGLE_SEG | QE_CSD_PROPAGATE_NANS
END = "nop ; nop ; thrsw\nnop ; nop\nnop ; nop\n"


def _acc(c: int) -> str:
    return f"rf{ACC + c}"


def _head() -> list[str]:
    """Step head: receive this step's two B values (r0, r1) and request row k+D. I0 adds the previous step's last
    product."""
    return [f"fadd {_acc(31)}, {_acc(31)}, r4 ; mov tmua, rf8 ; ldtmu.r0",
            "add tmua, rf8, r2 ; add rf8, rf8, r3 ; ldtmu.r1"]


def _compute(c: int) -> str:
    r, q = divmod(c, 2)
    add = "umin rf8, rf8, rf10" if c == 0 else f"fadd {_acc(c - 1)}, {_acc(c - 1)}, r4"
    line = f"{add} ; fmul r4, r5, r{q}"
    return line + (" ; ldunifa" if q == 1 else "")


def sgemm_source(u: int = U, d: int = D) -> str:
    """uniform: tile table, iteration count (K/u), B k stride (N·4 for row-major, 4 for transposed B), (K-1)·k stride,
    B lane stride (4 for row-major, W row bytes for transposed B), C row bytes, 64.

    The fourth field of a table row is the strip's valid column count (1 to 32). Lane column numbers are clamped to
    the last valid column so reads stay inside B, and C writes for invalid columns are masked by flags. So N need not
    be a multiple of 32."""
    if not 1 <= d <= 3:
        raise ValueError("prefetch distance must be 1 to 3 (2D+1 <= 8 words outstanding)")
    lines = [
        "nop ; nop ; ldunifrf.rf1", "nop ; nop ; ldunifrf.rf2", "nop ; nop ; ldunifrf.rf3",
        "nop ; nop ; ldunifrf.rf4", "nop ; nop ; ldunifrf.rf11", "nop ; nop ; ldunifrf.rf12",
        "nop ; nop ; ldunifrf.rf14",
        # workgroup number → tile table row (same address for all lanes)
        "shl r0, rf0, -16 ; nop", "shr r0, r0, -16 ; nop", "shl r0, r0, 4 ; nop", "add r0, rf1, r0 ; nop",
        "nop ; mov tmua, r0", "add tmua, r0, 4 ; nop", "add tmua, r0, 8 ; nop", "add tmua, r0, 12 ; nop",
        "eidx r1 ; nop",
        "nop ; nop ; ldtmu.rf5", "nop ; nop ; ldtmu.rf6", "nop ; nop ; ldtmu.rf7", "nop ; nop ; ldtmu.rf13",
        "sub r0, rf13, 1 ; nop",                    # last valid column
        "umin r2, r1, r0 ; nop", "sub r3, r1, -16 ; nop", "umin r3, r3, r0 ; nop",   # columns q=0, q=1 (clamped)
        "nop ; umul24 r2, r2, rf11", "nop ; umul24 r3, r3, rf11",
        "add rf8, rf6, r2 ; mov unifa, rf5",        # rf8 = B request pointer (lane column)
        "sub r2, r3, r2 ; nop",                     # r2 = distance to the q=1 column (per lane)
        "shl r1, r1, 2 ; nop",
        "add rf9, rf7, r1 ; mov r3, rf3",           # rf9 = C pointer, r3 = k stride
        "add rf10, rf8, rf4 ; nop",                 # rf10 = last row
    ]
    # zero the accumulators (this also fills the 3 delay slots after the unifa write)
    lines += [f"and {_acc(2 * i)}, r1, 0 ; mov {_acc(2 * i + 1)}, 0" for i in range(16)]
    lines.append("nop ; nop ; ldunifa")
    for _ in range(d):
        lines += ["nop ; mov tmua, rf8", "add tmua, rf8, r2 ; add rf8, rf8, r3", "umin rf8, rf8, rf10 ; nop"]
    lines.append("nop ; mov r4, 0")
    step_tail = [_compute(c) for c in range(1, 32)]
    lines += _head() + [_compute(0)]
    lines += ["loop:", "sub.pushz rf2, rf2, 1 ; nop"] + step_tail
    for _ in range(u - 1):
        lines += _head() + [_compute(0)] + step_tail
    lines += ["b.anyna loop"] + _head() + [_compute(0)]
    lines += ["nop ; nop ; ldtmu.r0"] * (2 * d)
    # column valid flags: after the 2nd push A = q=1 column valid, B = q=0 column valid
    lines += ["eidx r0 ; nop", "sub.pushn r1, r0, rf13 ; nop", "sub r0, r0, -16 ; nop",
              "sub.pushn r1, r0, rf13 ; mov r2, rf14", "nop ; mov r3, rf12"]
    for r in range(ROWS):
        lines += [f"nop ; mov tmud, {_acc(2 * r)}", "nop ; mov.ifb tmua, rf9",
                  f"nop ; mov tmud, {_acc(2 * r + 1)}", "add.ifa tmua, rf9, r2 ; add rf9, rf9, r3"]
    lines.append("tmuwt - ; nop")
    return "\n".join(lines) + "\n" + END


def pack_source() -> str:
    """uniform: A, Ap, A row bytes (K*4), panel bytes (K*64), 64. 2-D dispatch: X = 16-column chunk c, Y = panel p.

    Lane r reads the 16 words of row 16p+r (8 at a time, the outstanding limit) and writes Ap[p][16c+k][r] for each k.
    One write is 16 lanes × 64 contiguous bytes (one line). Earlier versions took 19.8 ms at 1024² (a different row
    per lane, 4 outstanding) and 6.2 ms (lanes owning columns, writes scattered over 16 lines, most of the time spent
    writing).
    """
    lines = [f"nop ; nop ; ldunifrf.rf{r}" for r in (1, 2, 3, 4, 9)]
    lines += [
        "shl r0, rf0, -16 ; nop", "shr r0, r0, -16 ; nop",       # r0 = c
        "shr r1, rf0, -16 ; nop",                                 # r1 = p
        "eidx rf8 ; mov r3, rf4",                                 # rf8 = r
        "nop ; umul24 r3, r1, r3",                                # r3 = p * panel bytes (A row 16p = Ap panel p)
        "shl r4, r0, 6 ; nop",
        "add r4, r4, r3 ; mov r1, rf3",                           # p*panel + 64c, r1 = row bytes
        "nop ; mov r2, rf8",
        "nop ; umul24 r2, r2, r1",                                # r * row bytes
        "add r4, r4, r2 ; nop",
        "add rf6, rf1, r4 ; nop",                                 # rf6 = A[16p+r][16c]
        "shl r4, r0, 10 ; nop", "add r4, r4, r3 ; nop",
        "shl r2, rf8, 2 ; nop", "add r4, r4, r2 ; nop",
        "add rf7, rf2, r4 ; mov r3, rf9",                         # rf7 = Ap[p][16c][r], r3 = 64
    ]
    for _ in range(2):
        lines += ["add rf6, rf6, 4 ; mov tmua, rf6"] * 8
        for _ in range(8):
            lines += ["nop ; nop ; ldtmu.r0", "nop ; mov tmud, r0", "add rf7, rf7, r3 ; mov tmua, rf7"]
    lines.append("tmuwt - ; nop")
    return "\n".join(lines) + "\n" + END


# ---- fp16 variant: B and C are fp16, A panels and accumulation are fp32 ----

D_H = 6                 # fp16 B prefetch distance: one word per step, so D+1 ≤ 8 outstanding


def _head_h() -> list[str]:
    """fp16 step head: receive this step's B word (the lane's two neighbouring columns, low half = first column) into
    r0 and request row k+D."""
    return [f"fadd {_acc(31)}, {_acc(31)}, r4 ; mov tmua, rf8 ; ldtmu.r0", "add rf8, rf8, r3 ; nop"]


def _compute_h(c: int) -> str:
    r, q = divmod(c, 2)
    add = "umin rf8, rf8, rf10" if c == 0 else f"fadd {_acc(c - 1)}, {_acc(c - 1)}, r4"
    line = f"{add} ; fmul r4, r5, r0.{'lh'[q]}"
    return line + (" ; ldunifa" if q == 1 else "")


def sgemm_h_source(u: int = U, d: int = D_H, c32: bool = False) -> str:
    """fp16 B (row-major, row bytes a multiple of 4), fp16 C (row bytes a multiple of 4), fp32 A panels. Uniforms match
    sgemm_source (the lane stride is unused). Lane l owns columns j0+2l (q=0) and j0+2l+1 (q=1), receives B as one word
    per step (one 32-bit read) and uses it through multiply input unpacking (.l/.h). C is written per row as one word
    by vfpack of the two accumulators. The table's valid column count must be even.
    With c32, C is fp32 (attention scores): the two accumulators of a row go to two neighbouring words (table C offset
    uses c_elem 4)."""
    if not 1 <= d <= WORDS_H - 1:
        raise ValueError(f"prefetch distance must be 1 to {WORDS_H - 1} (D+1 <= 8 words outstanding)")
    lines = [
        "nop ; nop ; ldunifrf.rf1", "nop ; nop ; ldunifrf.rf2", "nop ; nop ; ldunifrf.rf3",
        "nop ; nop ; ldunifrf.rf4", "nop ; nop ; ldunifrf.rf11", "nop ; nop ; ldunifrf.rf12",
        "nop ; nop ; ldunifrf.rf14",
        "shl r0, rf0, -16 ; nop", "shr r0, r0, -16 ; nop", "shl r0, r0, 4 ; nop", "add r0, rf1, r0 ; nop",
        "nop ; mov tmua, r0", "add tmua, r0, 4 ; nop", "add tmua, r0, 8 ; nop", "add tmua, r0, 12 ; nop",
        "eidx r1 ; nop",
        "nop ; nop ; ldtmu.rf5", "nop ; nop ; ldtmu.rf6", "nop ; nop ; ldtmu.rf7", "nop ; nop ; ldtmu.rf13",
        "shr r0, rf13, 1 ; nop", "sub r0, r0, 1 ; nop",           # last valid pair
        "umin r2, r1, r0 ; nop", "shl r2, r2, 2 ; nop",            # lane read pair (clamped) · 4
        "add rf8, rf6, r2 ; mov unifa, rf5",
        f"shl r1, r1, {3 if c32 else 2} ; nop",
        "add rf9, rf7, r1 ; mov r3, rf3",                           # rf9 = C ptr (lane word, 2 if c32), r3 = k stride
        "add rf10, rf8, rf4 ; nop",
    ]
    lines += [f"and {_acc(2 * i)}, r1, 0 ; mov {_acc(2 * i + 1)}, 0" for i in range(16)]
    lines.append("nop ; nop ; ldunifa")
    for _ in range(d):
        lines += ["nop ; mov tmua, rf8", "add rf8, rf8, r3 ; nop", "umin rf8, rf8, rf10 ; nop"]
    lines.append("nop ; mov r4, 0")
    step_tail = [_compute_h(c) for c in range(1, 32)]
    lines += _head_h() + [_compute_h(0)]
    lines += ["loop:", "sub.pushz rf2, rf2, 1 ; nop"] + step_tail
    for _ in range(u - 1):
        lines += _head_h() + [_compute_h(0)] + step_tail
    lines += ["b.anyna loop"] + _head_h() + [_compute_h(0)]
    lines += ["nop ; nop ; ldtmu.r0"] * d
    # pair valid flag: A = 2l < valid column count
    lines += ["eidx r0 ; nop", "shl r0, r0, 1 ; nop", "sub.pushn r1, r0, rf13 ; mov r3, rf12"]
    for r in range(ROWS):
        if c32:
            lines += [f"nop ; mov tmud, {_acc(2 * r)}", "nop ; mov.ifa tmua, rf9", f"nop ; mov tmud, {_acc(2 * r + 1)}",
                      "add.ifa tmua, rf9, 4 ; nop", "add rf9, rf9, r3 ; nop"]
        else:
            lines += [f"vfpack tmud, {_acc(2 * r)}, {_acc(2 * r + 1)} ; nop", "add rf9, rf9, r3 ; mov.ifa tmua, rf9"]
    lines.append("tmuwt - ; nop")
    return "\n".join(lines) + "\n" + END


WORDS_H = 8


def pack_h_source() -> str:
    """fp16 A → fp32 panels. uniform: A, Ap, A row bytes (K·2), A panel bytes (K·32), Ap panel bytes (K·64), 64.
    2-D dispatch as in pack_source. Lane r reads the 16 values (8 words) of row 16p+r, unpacks them with .l/.h and
    writes one per k."""
    lines = [f"nop ; nop ; ldunifrf.rf{r}" for r in (1, 2, 3, 4, 5, 9)]
    lines += [
        "shl r0, rf0, -16 ; nop", "shr r0, r0, -16 ; nop",       # r0 = c
        "shr r1, rf0, -16 ; nop",                                 # r1 = p
        "eidx rf8 ; mov r3, rf4",
        "nop ; umul24 r3, r1, r3",                                # r3 = p · A panel bytes
        "shl r4, r0, 5 ; nop",
        "add r4, r4, r3 ; mov r2, rf8",                           # p·A panel + 32c
        "nop ; umul24 r2, r2, rf3",                               # r · A row bytes
        "add r4, r4, r2 ; nop",
        "add rf6, rf1, r4 ; mov r3, rf5",                         # rf6 = A[16p+r][16c], r3 = Ap panel bytes
        "nop ; umul24 r3, r1, r3",
        "shl r4, r0, 10 ; nop", "add r4, r4, r3 ; nop",
        "shl r2, rf8, 2 ; nop", "add r4, r4, r2 ; nop",
        "add rf7, rf2, r4 ; mov r3, rf9",                         # rf7 = Ap[p][16c][r], r3 = 64
    ]
    lines += ["add rf6, rf6, 4 ; mov tmua, rf6"] * 8
    for _ in range(8):
        lines += ["nop ; nop ; ldtmu.r0", "nop ; fmov tmud, r0.l", "add rf7, rf7, r3 ; mov tmua, rf7",
                  "nop ; fmov tmud, r0.h", "add rf7, rf7, r3 ; mov tmua, rf7"]
    lines.append("tmuwt - ; nop")
    return "\n".join(lines) + "\n" + END


def pack_h_dispatch(m: int, k: int, a: int, ap: int) -> "Dispatch":
    check_shape(m, COLS, k)
    return Dispatch((k // 16, m // ROWS, 1), 16, 16, FLAGS, [a, ap, k * 2, k * 32, k * 64, 64])


@dataclass(frozen=True)
class Dispatch:
    """CSD config and uniforms. One workgroup = one batch of 16 lanes.
    refs are addresses of buffers the kernel reads or writes that are not in the uniforms (A, B, C held in the tile
    table, etc.). The executor picks the BO list to attach to the job from the uniform values and refs."""
    wg_count: tuple[int, int, int]
    wg_size: int
    wgs_per_sg: int
    flags: int
    uniforms: list[int]
    refs: tuple[int, ...] = ()


def check_shape(m: int, n: int, k: int) -> None:
    if m <= 0 or n <= 0 or k <= 0 or m % ROWS or n % COLS or k % K_STEP:
        raise ValueError(f"sgemm shape {m}x{n}x{k}: M%{ROWS}, N%{COLS}, K%{K_STEP} must be 0")


def packed_bytes(m: int, k: int) -> int:
    return m * k * 4 + PACK_PAD


GROUP = (4, 2)          # fp32: group the 8 concurrent workgroups as 4 panels × 2 strips (best in order experiments)


def tile_order(m: int, n: int, group: tuple[int, int] = GROUP) -> list[tuple[int, int]]:
    """(panel, column strip) order. Consecutive workgroups are grouped as group[0] panels × group[1] strips (panel
    innermost), and groups advance along panels within a strip group. Concurrent workgroups share A panels (uniform
    cache, slice sharing) and B strips (L2T)."""
    pg, sg = group
    panels, strips = m // ROWS, -(-n // COLS)
    order = []
    for sb in range(0, strips, sg):
        for pb in range(0, panels, pg):
            for s in range(sb, min(sb + sg, strips)):
                for p in range(pb, min(pb + pg, panels)):
                    order.append((p, s))
    return order


def table_bytes(m: int, n: int) -> int:
    return (m // ROWS) * -(-n // COLS) * DESC_BYTES


def tile_table(m: int, n: int, k: int, ap: int, b: int, c: int, b_elem: int = 4,
               group: tuple[int, int] = GROUP, b_strip: int | None = None, ldc: int | None = None,
               c_elem: int = 4) -> bytes:
    """Tile table. One row = A panel, B strip start, C tile start, strip's valid column count. A panels (32-bit
    elements) and C (32-bit) have the same format; only the B element size differs per kernel (fp32 4, int8 1). n need
    not be a multiple of 32 (the last strip uses the valid column count). b_strip is the B bytes per strip of 32
    columns (32·element for row-major, 32·W row bytes for transposed B), ldc is the C row bytes."""
    b_strip = COLS * b_elem if b_strip is None else b_strip
    ldc = n * c_elem if ldc is None else ldc
    rows = []
    for p, s in tile_order(m, n, group):
        rows.append(struct.pack("<4I", ap + p * k * ROWS * 4, b + s * b_strip,
                                c + p * ROWS * ldc + s * COLS * c_elem, min(COLS, n - s * COLS)))
    return b"".join(rows)


def pack_dispatch(m: int, k: int, a: int, ap: int) -> Dispatch:
    check_shape(m, COLS, k)
    return Dispatch((k // 16, m // ROWS, 1), 16, 16, FLAGS, [a, ap, k * 4, k * 64, 64])


def sgemm_dispatch(m: int, n: int, k: int, table: int, kstep: int | None = None, lane: int = 4,
                   ldc: int | None = None, first_tile: int = 0, tiles: int | None = None,
                   refs: tuple[int, ...] = ()) -> Dispatch:
    """Default is row-major B (K×N contiguous) and contiguous C. Transposed B (W is N×K, row bytes ldw) uses kstep=4,
    lane=ldw. first_tile and tiles run only part of the tile table (workgroup count limit 65535)."""
    check_shape(m, COLS, k)
    kstep = n * 4 if kstep is None else kstep
    ldc = n * 4 if ldc is None else ldc
    if tiles is None:
        tiles = (m // ROWS) * -(-n // COLS) - first_tile
    if not 0 < tiles <= 65535:
        raise ValueError(f"{tiles} tiles: one dispatch takes 1 to 65535")
    return Dispatch((tiles, 1, 1), 16, 16, FLAGS,
                    [table + first_tile * DESC_BYTES, k // U, kstep, (k - 1) * kstep, lane, ldc, 64], refs)


SOURCES = {"gemm/pack_a16.qasm": pack_source, "gemm/sgemm_f32.qasm": sgemm_source,
           "gemm/pack_a16_h.qasm": pack_h_source, "gemm/sgemm_h.qasm": sgemm_h_source,
           "gemm/sgemm_h_c32.qasm": lambda: sgemm_h_source(c32=True)}
