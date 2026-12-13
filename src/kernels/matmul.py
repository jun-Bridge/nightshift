"""Matmul plans: lower mm and addmm to sgemm (kernels/sgemm.py) and eltwise kernels.

C = alpha·(A @ B) + beta·bias. A is M×K, B is K×N, C is M×N, all fp32, with arbitrary strides.
- A: pack_a16 reads row-major contiguous [M16, K16] (rounded up to multiples of 16). Otherwise A is copied into a
  zero-filled temporary buffer (A is an activation, so it is small).
- B: sgemm reads row-major (column stride 4) and transposed (row stride 4, the Wᵀ view of `linear`) directly. N can be
  anything. If K is not a multiple of 16 or the strides are neither, B is copied into a zero-filled row-major buffer.
- C: written directly if M is a multiple of 16 and the column stride is 4. Otherwise written to a [M16, N] temporary
  buffer and the first M rows are moved. bias (broadcast strides) and alpha/beta are applied in that move step (or by
  an in-place eltwise op).
- More than 65535 tiles splits the dispatch (workgroup count limit). One tile is one workgroup.
- K above K_MAX is split: the first chunk writes C, the rest multiply into a temporary buffer that is added to C. Tile
  time is proportional to K, and with transposed B, 8 tiles running at once share L2T and take almost 8x as long
  (measured: K=8192, 1 tile 9 ms, 8 at once 91 to 118 ms). M above M_MAX splits the rows (pack dispatch dimension
  limit).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from . import eltwise as ew
from . import sgemm, tuning
from .sgemm import Dispatch

Step = tuple[str, list[Dispatch]]
# alloc(bytes, initial contents or None) -> device address
Alloc = Callable[[int, bytes | None], int]
MAX_TILES = 65535
K_MAX = 8192                  # K per tile (8 transposed-B tiles at once take about 100 ms)
M_MAX = 65535 * 16            # pack dispatch Y = M16/16 limit


@dataclass(frozen=True)
class Mat:
    """rows × cols fp32 matrix view. rs, cs are byte strides (0 for broadcast)."""
    addr: int
    rows: int
    cols: int
    rs: int
    cs: int

    def operand(self) -> ew.Operand:
        return ew.Operand(self.addr, (self.rs, self.cs))


def _up16(x: int) -> int:
    return -(-x // 16) * 16


def _stage(src: Mat, rows: int, cols: int, alloc: Alloc) -> tuple[int, list[Step]]:
    """Copy src into a zero-filled row-major contiguous [rows, cols] temporary buffer."""
    addr = alloc(rows * cols * 4, None)
    steps: list[Step] = []
    if rows != src.rows or cols != src.cols:
        steps.append((ew.source("fill"), ew.plan("fill", (rows, cols), ew.Operand(addr, (cols * 4, 4)), [], (0,))))
    if src.rows and src.cols:
        steps.append((ew.source("copy"), ew.plan("copy", (src.rows, src.cols), ew.Operand(addr, (cols * 4, 4)),
                                                 [src.operand()])))
    return addr, steps


def plan_mm(a: Mat, b: Mat, c: Mat, alloc: Alloc, bias: Mat | None = None, alpha: float = 1.0,
            beta: float = 1.0, k_max: int = K_MAX) -> list[Step]:
    """C = alpha·(A @ B) + beta·bias. bias is a view broadcast to C's shape (e.g. rs=0 for a row vector).
    A small k_max (multiple of 16) lets K splitting be tested on small shapes."""
    if k_max % 16:
        raise ValueError("k_max must be a multiple of 16")
    m, k, n = a.rows, a.cols, b.cols
    if b.rows != k or c.rows != m or c.cols != n or (bias and (bias.rows, bias.cols) != (m, n)):
        raise ValueError(f"mm shape mismatch: A {m}x{k}, B {b.rows}x{n}, C {c.rows}x{c.cols}")
    if m == 0 or n == 0:
        return []
    steps: list[Step] = []
    if m > M_MAX:                                   # each row chunk separately
        for r0 in range(0, m, M_MAX):
            r = min(M_MAX, m - r0)
            sub_bias = Mat(bias.addr + r0 * bias.rs, r, n, bias.rs, bias.cs) if bias else None
            steps += plan_mm(Mat(a.addr + r0 * a.rs, r, k, a.rs, a.cs), b, Mat(c.addr + r0 * c.rs, r, n, c.rs, c.cs),
                             alloc, sub_bias, alpha, beta, k_max)
        return steps
    if k > k_max:                                   # C = first chunk, then C += alpha·(chunk product)
        steps += plan_mm(Mat(a.addr, m, k_max, a.rs, a.cs), Mat(b.addr, k_max, n, b.rs, b.cs), c, alloc, bias,
                         alpha, beta, k_max)
        tmp = Mat(alloc(m * n * 4, None), m, n, n * 4, 4)
        for k0 in range(k_max, k, k_max):
            kc = min(k_max, k - k0)
            steps += plan_mm(Mat(a.addr + k0 * a.cs, m, kc, a.rs, a.cs), Mat(b.addr + k0 * b.rs, kc, n, b.rs, b.cs),
                             tmp, alloc, k_max=k_max)
            steps.append((ew.source("add"), ew.plan("add", (m, n), c.operand(), [c.operand(), tmp.operand()],
                                                    (ew.f32bits(alpha),))))
        return steps
    if k == 0:                                      # A @ B = 0
        steps.append((ew.source("fill"), ew.plan("fill", (m, n), c.operand(), [], (0,))))
        if bias:
            steps.append((ew.source("add"), ew.plan("add", (m, n), c.operand(), [c.operand(), bias.operand()],
                                                    (ew.f32bits(beta),))))
        return steps
    m16, k16 = _up16(m), _up16(k)

    # A → row-major contiguous [M16, K16]
    if a.cs == 4 and a.rs == k * 4 and m == m16 and k == k16:
        a_src = a.addr
    else:
        a_src, st = _stage(a, m16, k16, alloc)
        steps += st
    ap = alloc(sgemm.packed_bytes(m16, k16), None)
    steps.append((sgemm.pack_source(), [sgemm.pack_dispatch(m16, k16, a_src, ap)]))

    # B: row-major or transposed as is, otherwise copy to row-major [K16, N]
    if k == k16 and b.cs == 4:
        b_addr, kstep, lane = b.addr, b.rs, 4
    elif k == k16 and b.rs == 4 and b.cs > 0:
        b_addr, kstep, lane = b.addr, 4, b.cs
    else:
        b_addr, st = _stage(b, k16, n, alloc)
        steps += st
        kstep, lane = n * 4, 4
    if max(kstep, lane) * 32 >= 1 << 24 or k16 * kstep >= 1 << 32:
        raise ValueError("B stride too large (umul24 range)")

    # C: write directly or via a [M16, N] temporary buffer
    direct = m == m16 and c.cs == 4
    if direct:
        c_addr, ldc = c.addr, c.rs
    else:
        c_addr, ldc = alloc(m16 * n * 4, None), n * 4
    kind = "sgemm" if lane == 4 else "sgemm_t"     # transposed B has its own best tile order, tuned separately
    table = alloc(sgemm.table_bytes(m16, n), sgemm.tile_table(m16, n, k16, ap, b_addr, c_addr,
                                                               group=tuning.group(kind, (m16, k16, n)),
                                                               b_strip=32 * lane, ldc=ldc))
    tiles = (m16 // 16) * -(-n // 32)
    steps.append((sgemm.sgemm_source(), [sgemm.sgemm_dispatch(m16, n, k16, table, kstep, lane, ldc, t0,
                                                              min(MAX_TILES, tiles - t0), (ap, b_addr, c_addr))
                                         for t0 in range(0, tiles, MAX_TILES)]))

    # epilogue: alpha, bias, move out of temporary C
    prod = Mat(c_addr, m, n, ldc, 4)
    if alpha != 1.0:
        steps.append((ew.source("affine"), ew.plan("affine", (m, n), prod.operand(), [prod.operand()],
                                                   (ew.f32bits(alpha), 0))))
    if bias:
        steps.append((ew.source("add"), ew.plan("add", (m, n), c.operand(), [prod.operand(), bias.operand()],
                                                (ew.f32bits(beta),))))
    elif not direct:
        steps.append((ew.source("copy"), ew.plan("copy", (m, n), c.operand(), [prod.operand()])))
    return steps


# ---- fp16 variant: A, B, C, bias are fp16 (Mat strides in bytes), accumulation is fp32 ----

def _stage_h(src: Mat, rows: int, cols: int, alloc: Alloc) -> tuple[int, list[Step]]:
    """Copy src (fp16) into a zero-filled row-major contiguous fp16 [rows, cols] temporary buffer."""
    addr = alloc(max(rows * cols * 2, 4), None)
    steps: list[Step] = []
    if rows != src.rows or cols != src.cols:
        steps += ew.plan_half("fill", (rows, cols), ew.Operand(addr, (cols * 2, 2)), [], (0,))
    if src.rows and src.cols:
        steps += ew.plan_half("copy", (src.rows, src.cols), ew.Operand(addr, (cols * 2, 2)), [src.operand()])
    return addr, steps


def _ew_c(c32: bool, name: str, shape: tuple[int, ...], out: ew.Operand, ins: list[ew.Operand],
          consts: tuple[int, ...] = ()) -> list[Step]:
    """Eltwise step on the C side: fp32 kernel if C is fp32, otherwise the fp16 variant."""
    if c32:
        return [(ew.source(name), ew.plan(name, shape, out, ins, consts))]
    return ew.plan_half(name, shape, out, ins, consts)


def plan_mm_half(a: Mat, b: Mat, c: Mat, alloc: Alloc, bias: Mat | None = None, alpha: float = 1.0,
                 beta: float = 1.0, k_max: int = K_MAX, a32: bool = False, c32: bool = False) -> list[Step]:
    """fp16 variant of plan_mm. A is unpacked into fp32 panels (pack_a16_h), B is read as row-major fp16, two columns
    per word (sgemm_h). If B is not row-major contiguous (column stride 2, row bytes and address multiples of 4), K is
    not a multiple of 16, or N is odd, B is moved into a zero-filled [K16, N2] fp16 temporary buffer (transposed B also
    goes here). C likewise goes through a [M16, N2] temporary buffer if it fails the same conditions. With a32, A is
    fp32 (fp32 pack, attention probabilities P); with c32, C and bias are fp32 (sgemm_h_c32, attention scores). B is
    always fp16."""
    if k_max % 16:
        raise ValueError("k_max must be a multiple of 16")
    m, k, n = a.rows, a.cols, b.cols
    if b.rows != k or c.rows != m or c.cols != n or (bias and (bias.rows, bias.cols) != (m, n)):
        raise ValueError(f"mm shape mismatch: A {m}x{k}, B {b.rows}x{n}, C {c.rows}x{c.cols}")
    if m == 0 or n == 0:
        return []
    steps: list[Step] = []
    if m > M_MAX:
        for r0 in range(0, m, M_MAX):
            r = min(M_MAX, m - r0)
            sub_bias = Mat(bias.addr + r0 * bias.rs, r, n, bias.rs, bias.cs) if bias else None
            steps += plan_mm_half(Mat(a.addr + r0 * a.rs, r, k, a.rs, a.cs), b,
                                  Mat(c.addr + r0 * c.rs, r, n, c.rs, c.cs), alloc, sub_bias, alpha, beta, k_max,
                                  a32, c32)
        return steps
    ce = 4 if c32 else 2
    if k > k_max:
        steps += plan_mm_half(Mat(a.addr, m, k_max, a.rs, a.cs), Mat(b.addr, k_max, n, b.rs, b.cs), c, alloc, bias,
                              alpha, beta, k_max, a32, c32)
        tmp = Mat(alloc(m * n * ce, None), m, n, n * ce, ce)
        for k0 in range(k_max, k, k_max):
            kc = min(k_max, k - k0)
            steps += plan_mm_half(Mat(a.addr + k0 * a.cs, m, kc, a.rs, a.cs),
                                  Mat(b.addr + k0 * b.rs, kc, n, b.rs, b.cs), tmp, alloc, k_max=k_max, a32=a32,
                                  c32=c32)
            steps += _ew_c(c32, "add", (m, n), c.operand(), [c.operand(), tmp.operand()], (ew.f32bits(alpha),))
        return steps
    if k == 0:
        steps += _ew_c(c32, "fill", (m, n), c.operand(), [], (0,))
        if bias:
            steps += _ew_c(c32, "add", (m, n), c.operand(), [c.operand(), bias.operand()], (ew.f32bits(beta),))
        return steps
    m16, k16 = _up16(m), _up16(k)
    n2 = n + n % 2

    # A → row-major contiguous [M16, K16] (fp16, fp32 with a32) → fp32 panels
    ae = 4 if a32 else 2
    ap = alloc(sgemm.packed_bytes(m16, k16), None)
    if a.cs == ae and a.rs == k * ae and m == m16 and k == k16 and a.addr % 4 == 0:
        a_src = a.addr
    elif a32:
        a_src, st = _stage(a, m16, k16, alloc)
        steps += st
    else:
        a_src, st = _stage_h(a, m16, k16, alloc)
        steps += st
    if a32:
        steps.append((sgemm.pack_source(), [sgemm.pack_dispatch(m16, k16, a_src, ap)]))
    else:
        steps.append((sgemm.pack_h_source(), [sgemm.pack_h_dispatch(m16, k16, a_src, ap)]))

    # B: row-major fp16 [K16, N2] (row bytes a multiple of 4)
    if k == k16 and n == n2 and b.cs == 2 and b.rs % 4 == 0 and b.addr % 4 == 0:
        b_addr, kstep = b.addr, b.rs
    else:
        b_addr, st = _stage_h(b, k16, n2, alloc)
        steps += st
        kstep = n2 * 2
    if kstep * 32 >= 1 << 24 or k16 * kstep >= 1 << 32:
        raise ValueError("B stride too large (umul24 range)")

    direct = m == m16 and n == n2 and c.cs == ce and c.rs % 4 == 0 and c.addr % 4 == 0
    if direct:
        c_addr, ldc = c.addr, c.rs
    else:
        c_addr, ldc = alloc(m16 * n2 * ce, None), n2 * ce
    table = alloc(sgemm.table_bytes(m16, n2), sgemm.tile_table(m16, n2, k16, ap, b_addr, c_addr, b_elem=2,
                                                                group=tuning.group("sgemm", (m16, k16, n2)),
                                                                ldc=ldc, c_elem=ce))
    tiles = (m16 // 16) * -(-n2 // 32)
    steps.append((sgemm.sgemm_h_source(c32=c32), [sgemm.sgemm_dispatch(m16, n2, k16, table, kstep, 4, ldc, t0,
                                                                        min(MAX_TILES, tiles - t0),
                                                                        (ap, b_addr, c_addr))
                                                  for t0 in range(0, tiles, MAX_TILES)]))

    prod = Mat(c_addr, m, n, ldc, ce)
    if alpha != 1.0:
        steps += _ew_c(c32, "affine", (m, n), prod.operand(), [prod.operand()], (ew.f32bits(alpha), 0))
    if bias:
        steps += _ew_c(c32, "add", (m, n), c.operand(), [prod.operand(), bias.operand()], (ew.f32bits(beta),))
    elif not direct:
        steps += _ew_c(c32, "copy", (m, n), c.operand(), [prod.operand()])
    return steps
