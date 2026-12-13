"""Device memory allocation.

Splits the global budget into a share for each attached process. The sum of shares never exceeds the budget.
Shares are rounded down to a multiple of 4 KiB (the v3d buffer allocation unit). Call only from the event loop thread.
"""

from __future__ import annotations

from collections.abc import Hashable

PAGE = 4096


class MemoryPool:
    def __init__(self, total: int, align: int = PAGE) -> None:
        if total < 0 or align <= 0:
            raise ValueError(f"invalid budget: total={total} align={align}")
        self.align = align
        self.total = total - total % align
        self._shares: dict[Hashable, int] = {}

    @property
    def granted(self) -> int:
        return sum(self._shares.values())

    @property
    def free(self) -> int:
        return self.total - self.granted

    def share(self, key: Hashable) -> int | None:
        return self._shares.get(key)

    def grant(self, key: Hashable, request: int | None) -> int:
        """Grant the requested amount (capped at the remaining budget), or half of the remainder if none."""
        if key in self._shares:
            raise KeyError(f"share already exists: {key!r}")
        if request is not None and request < 0:
            raise ValueError(f"negative request: {request}")
        free = self.free
        want = free // 2 if request is None else min(request, free)
        share = want - want % self.align
        self._shares[key] = share
        return share

    def release(self, key: Hashable) -> int:
        """Take a share back. Unknown keys return 0 (safe to call twice)."""
        return self._shares.pop(key, 0)
