"""Lets the manager service use the unfolded driver's planning code and kernel binaries (tuner, HTTP side path).

The manager service image has no PyTorch or qpu_engine; the kernel planner (`kernels`) and the graph layer (`graph`)
exist only in the unfolded driver's `current/python/qpu_engine/`. Without touching qpu_engine/__init__.py (plugin
loading), we create an empty package `qpu_deployed` whose path is that folder and import `qpu_deployed.kernels` and
`qpu_deployed.graph`. graph's `from .. import kernels` resolves to the same kernels, so there is one tuning table
(kernels.tuning).

Kernel binaries are looked up via SOURCES in the unfolded `kernels/` (source SHA-256 → file) and checked against
SHA256SUMS (same rule as the driver). A mismatch raises RuntimeError.
"""

from __future__ import annotations

import hashlib
import importlib
import sys
import threading
import types
from pathlib import Path
from types import ModuleType

PACKAGE = "qpu_deployed"
_lock = threading.Lock()


def package(current: Path) -> ModuleType:
    """`qpu_deployed` (path = current/python/qpu_engine). Fixed to the first current passed (one per process)."""
    with _lock:
        pkg = sys.modules.get(PACKAGE)
        if pkg is None:
            root = current / "python" / "qpu_engine"
            if not (root / "kernels" / "__init__.py").is_file():
                raise ImportError(f"unfolded kernel planner package not found: {root / 'kernels'}")
            pkg = types.ModuleType(PACKAGE)
            pkg.__path__ = [str(root)]                  # type: ignore[attr-defined]
            sys.modules[PACKAGE] = pkg
        return pkg


def kernels(current: Path) -> ModuleType:
    package(current)
    return importlib.import_module(f"{PACKAGE}.kernels")


def module(current: Path, name: str) -> ModuleType:
    """A submodule such as `kernels.tuning`, `graph`, `graph.native`."""
    package(current)
    return importlib.import_module(f"{PACKAGE}.{name}")


class Binaries:
    """Source → binary bytes checked against SHA-256 (cached). Safe to call from multiple threads."""

    def __init__(self, current: Path) -> None:
        self.K = kernels(current)
        self.dir = current / "kernels"
        self.index = {k: n for k, _, n in
                      (line.partition(" ") for line in (self.dir / "SOURCES").read_text().splitlines())}
        self.sums = {n: d for d, _, n in
                     (line.partition("  ") for line in (self.dir / "SHA256SUMS").read_text().splitlines())}
        self._cache: dict[str, bytes] = {}
        self._lock = threading.Lock()

    def __call__(self, source: str) -> bytes:
        key = self.K.source_key(source)
        with self._lock:
            blob = self._cache.get(key)
            if blob is None:
                name = self.index.get(key)
                if name is None:
                    raise RuntimeError(f"kernel binary not found (source key {key[:12]})")
                blob = (self.dir / name).read_bytes()
                if hashlib.sha256(blob).hexdigest() != self.sums.get(name):
                    raise RuntimeError(f"SHA-256 of kernel binary {name} does not match the list")
                self._cache[key] = blob
            return blob
