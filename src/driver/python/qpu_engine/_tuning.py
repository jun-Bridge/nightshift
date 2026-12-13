"""Driver-side tuning.

- refresh: if the tuning.json hash announced by the manager service (welcome, tuning_updated) differs from the last
  one read, re-read run/tuning.json and install it into the kernel planner (kernels/tuning.py). Called right before
  compile records a region (new values apply from the next compile; already recorded work lists stay as they are).
  Out-of-range entries are dropped (defaults are used) with a single warning.
- report: send GEMM shapes missing from the table during compile as tuning_request (once per shape per process).
"""

from __future__ import annotations

import threading
import warnings
from collections.abc import Iterable

from . import _ops, _runtime

tk = _ops.tk
_UNSET = object()
_lock = threading.Lock()
_loaded: object = _UNSET          # hash of the last installed table (None = no table)
_sent: set[tuple[str, tuple[int, ...]]] = set()


def refresh(driver: _runtime.Driver) -> None:
    global _loaded
    h = driver.tuning_hash()
    with _lock:
        if h == _loaded:
            return
        table = tk.Table()
        if h is not None:
            try:
                table = tk.Table.parse(_runtime.TUNING.read_bytes())
            except (OSError, ValueError) as e:
                warnings.warn(f"qpu could not read the tuning table, using default tiles: {e}", stacklevel=2)
            if table.rejected:
                warnings.warn(f"qpu tuning table: {table.rejected} entries out of range, using defaults", stacklevel=2)
        tk.install(table)
        _loaded = h


def report(driver: _runtime.Driver, misses: Iterable[tuple[str, tuple[int, ...]]]) -> int:
    """Send only shapes not reported before. Returns the count sent (0 if not attached; retried next compile)."""
    sent = 0
    for kernel, shape in sorted(misses):
        if (kernel, shape) in _sent:
            continue
        msg = {"type": "tuning_request", "kernel": kernel, "shape": list(shape), "dtype": tk.KERNELS[kernel]}
        if driver.send_quietly(msg):
            _sent.add((kernel, shape))
            sent += 1
    return sent
