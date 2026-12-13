"""Per-shape tuning values. Kernel plan parameters only, not code.

- Knob: tile order grouping group = (panel count, column strip count). Consecutive workgroups are grouped as g0 panels
  × g1 strips, which decides how concurrent workgroups share A and B in L2T (sgemm.tile_order). The kernel binary is
  unchanged, so this does not affect the SHA-256 match.
  - sgemm: fp32 matmul (matmul.plan_mm), row-major B. Shape key (M16, K16, N).
  - sgemm_t: same product, transposed B (Linear weight W is N×K, kstep 4). The best grouping depends heavily on the B
    layout, so it is measured separately (measured at 256x1024x1024: row-major groupings differ by under 15%,
    transposed (4,2) 97 ms, (2,4) 317 ms, (1,8) 710 ms).
  - igemm: int8 GEMM + dequantize (quant._gemm_dequant). Shape key (M, K16, N).
- Table: run/tuning.json (written by the management service tuner). The driver loads it with install and plan functions
  read it via group(). Table values are checked against the allowed range (two positive integers, each at most
  GROUP_MAX); out-of-range values fall back to the default.
- collect(): gathers shapes missing from the table while the compile path records (the driver sends them as
  tuning_request).
- workload(): the job the tuner measures. Builds the same kernel, shape and tile table as the GEMM job a plan function
  emits, with zero-filled buffers. sgemm uses row-major contiguous B, sgemm_t uses contiguous N×K W (row bytes K·4),
  and the output is row-major contiguous (timing can differ slightly from real jobs with other strides, such as
  sliced views).

tuning.json format: {"format": 1, "entries": {"sgemm:1024x1024x1024": {"group": [4, 2], ...}}}. Other entry fields
(measured time etc.) are for the record; the driver reads only group.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any

FORMAT = 1
GROUP_MAX = 64
KERNELS = {"sgemm": "f32", "sgemm_t": "f32", "igemm": "i8"}           # kernel → dtype in tuning_request
DEFAULT: dict[str, tuple[int, int]] = {"sgemm": (4, 2), "sgemm_t": (4, 2), "igemm": (1, 32)}
CANDIDATES: dict[str, tuple[tuple[int, int], ...]] = {   # candidates the tuner measures (default included)
    "sgemm": ((4, 2), (1, 1), (2, 1), (1, 2), (2, 2), (4, 1), (1, 4), (8, 1), (1, 8), (2, 4), (8, 2)),
    "sgemm_t": ((4, 2), (1, 1), (2, 1), (1, 2), (2, 2), (4, 1), (1, 4), (8, 1), (1, 8), (2, 4), (8, 2)),
    "igemm": ((1, 32), (1, 1), (1, 4), (1, 8), (1, 16), (2, 8), (2, 16), (4, 2), (4, 8), (8, 1)),
}

Shape = tuple[int, int, int]


def key(kernel: str, shape: Sequence[int]) -> str:
    return f"{kernel}:" + "x".join(str(int(d)) for d in shape)


def parse_key(text: str) -> tuple[str, Shape] | None:
    kernel, _, dims = text.partition(":")
    parts = dims.split("x")
    if kernel not in KERNELS or len(parts) != 3 or not all(p.isdigit() and int(p) > 0 for p in parts):
        return None
    return kernel, (int(parts[0]), int(parts[1]), int(parts[2]))


def valid_group(value: Any) -> tuple[int, int] | None:
    """(g0, g1) if the group is within the allowed range, otherwise None."""
    if (isinstance(value, (list, tuple)) and len(value) == 2
            and all(type(v) is int and 1 <= v <= GROUP_MAX for v in value)):
        return int(value[0]), int(value[1])
    return None


class Table:
    """Shape key → group. parse drops invalid entries and counts them in rejected."""

    def __init__(self, entries: dict[str, tuple[int, int]] | None = None, rejected: int = 0) -> None:
        self.entries = dict(entries or {})
        self.rejected = rejected

    @classmethod
    def parse(cls, raw: bytes) -> "Table":
        """tuning.json bytes. ValueError on a bad format; out-of-range entries are dropped (they run with defaults)."""
        try:
            data = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise ValueError(f"tuning.json is not JSON: {e}") from None
        if not isinstance(data, dict) or data.get("format") != FORMAT or not isinstance(data.get("entries"), dict):
            raise ValueError(f"tuning.json is not format {FORMAT}")
        entries, rejected = {}, 0
        for k, v in data["entries"].items():
            g = valid_group(v.get("group")) if isinstance(v, dict) else None
            if g is None or parse_key(k) is None:
                rejected += 1
                continue
            entries[k] = g
        return cls(entries, rejected)

    def group(self, kernel: str, shape: Sequence[int]) -> tuple[int, int] | None:
        return self.entries.get(key(kernel, shape))


_table = Table()
_misses: set[tuple[str, Shape]] | None = None


def install(table: Table) -> None:
    """Replace the table plan functions read (when the driver loads tuning.json)."""
    global _table
    _table = table


def installed() -> Table:
    return _table


def group(kernel: str, shape: Shape) -> tuple[int, int]:
    """group for a plan function to use. Default if not in the table; inside collect() the shape is recorded."""
    g = _table.group(kernel, shape)
    if g is None:
        if _misses is not None:
            _misses.add((kernel, tuple(int(d) for d in shape)))   # type: ignore[arg-type]
        return DEFAULT[kernel]
    return g


@contextmanager
def collect() -> Iterator[set[tuple[str, Shape]]]:
    """Collect (kernel, shape) of GEMMs planned inside that are missing from the table. When nested, the outer call
    receives everything."""
    global _misses
    if _misses is not None:
        yield _misses
        return
    _misses = set()
    try:
        yield _misses
    finally:
        _misses = None


Alloc = Callable[[int, bytes | None], int]


def workload_bytes(kernel: str, shape: Shape) -> int:
    """Device memory workload allocates (approximate, used when the tuner requests its share)."""
    m, k, n = shape
    m16, n32 = -(-m // 16) * 16, -(-n // 32) * 32
    if kernel in ("sgemm", "sgemm_t"):
        return m16 * k * 4 + k * n * 4 + m16 * n * 4 + (m16 // 16) * (n32 // 32) * 16 + 4096
    return m16 * k * 4 + k * n32 + m * n * 4 + m16 * 8 + (m16 // 16) * (n32 // 32) * 32 + 4096


def workload(kernel: str, shape: Shape, grp: tuple[int, int], alloc: Alloc) -> list[tuple[str, list[Any]]]:
    """The job the tuner measures: the GEMM job a plan function emits for this shape (without the pack and epilogue
    jobs around it; B and output row-major contiguous). Buffer values are assumed not to affect timing and are used
    as alloc returns them."""
    from . import igemm, sgemm   # imported late because the plan modules import this module
    m, k, n = shape
    if kernel in ("sgemm", "sgemm_t"):
        kstep, lane = (n * 4, 4) if kernel == "sgemm" else (4, k * 4)     # row-major B [K, N] / transposed W [N, K]
        ap = alloc(sgemm.packed_bytes(m, k), None)
        b, c = alloc(k * n * 4, None), alloc(m * n * 4, None)
        table = alloc(sgemm.table_bytes(m, n), sgemm.tile_table(m, n, k, ap, b, c, group=grp, b_strip=32 * lane))
        tiles = (m // 16) * -(-n // 32)
        return [(sgemm.sgemm_source(), [sgemm.sgemm_dispatch(m, n, k, table, kstep, lane, first_tile=t0,
                                                             tiles=min(65535, tiles - t0), refs=(ap, b, c))
                                        for t0 in range(0, tiles, 65535)])]
    if kernel == "igemm":
        m16, n32 = -(-m // 16) * 16, -(-n // 32) * 32
        ap = alloc(sgemm.packed_bytes(m16, k), None)
        b, out, sb = alloc(k * n32, None), alloc(m * n * 4, None), alloc(m16 * 8, None)
        table = alloc((m16 // 16) * (n32 // 32) * igemm.DQ_DESC_BYTES,
                      igemm.dq_table(m, n, k, ap, b, out, n * 4, 4, sb, group=grp))
        return [(igemm.igemm_dq_source(res=False),
                 [igemm.igemm_dq_dispatch(m16, n32, k, table, n * 4, 4, float("-inf"), float("inf"),
                                          refs=(ap, b, out, sb))])]
    raise ValueError(f"unknown tuning kernel {kernel}")
