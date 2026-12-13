"""Static memory planning. Each block has a lifetime [first step that uses it, last step that uses it]. Blocks with
overlapping lifetimes are placed in one region so their address ranges do not overlap; blocks whose lifetimes do not
overlap reuse the same space.

Placement order: largest block first, at the lowest offset that avoids already placed blocks with overlapping
lifetimes (first-fit). Not optimal, but on CNN chains much smaller than the plain sum, and deterministic.
"""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass

ALIGN = 256         # DRAM read unit (256 B). Block starts are aligned to it
PAD = 64            # slack after each block: vector reads run slightly past the end
TAIL = 4096         # slack at region end: keeps overreads of the last block inside the BO (MMU fault → reset)


@dataclass
class Block:
    key: Hashable
    size: int
    start: int          # lifetime (step numbers, inclusive)
    end: int


def _up(x: int, a: int = ALIGN) -> int:
    return -(-x // a) * a


def assign(blocks: list[Block]) -> tuple[dict[Hashable, int], int]:
    """Block → start offset, and region size (excluding TAIL)."""
    placed: list[tuple[int, int, Block]] = []        # (start, end (exclusive), block)
    offsets: dict[Hashable, int] = {}
    for b in sorted(blocks, key=lambda b: (-b.size, b.start, str(b.key))):
        need = _up(b.size + PAD)
        busy = sorted((s, e) for s, e, o in placed if o.start <= b.end and b.start <= o.end)
        at = 0
        for s, e in busy:
            if at + need <= s:
                break
            at = max(at, e)
        offsets[b.key] = at
        placed.append((at, at + need, b))
    return offsets, max((e for _, e, _ in placed), default=0)


def overlaps(blocks: list[Block], offsets: dict[Hashable, int]) -> list[tuple[Hashable, Hashable]]:
    """Pairs that overlap in both lifetime and address (any means the plan is wrong). Used as a post-record check."""
    bad = []
    for i, a in enumerate(blocks):
        for b in blocks[i + 1:]:
            if a.start <= b.end and b.start <= a.end:
                a0, b0 = offsets[a.key], offsets[b.key]
                if a0 < b0 + b.size and b0 < a0 + a.size:
                    bad.append((a.key, b.key))
    return bad
