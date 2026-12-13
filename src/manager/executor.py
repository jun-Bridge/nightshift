"""Runs a converted G graph on the manager's render node fd (HTTP side path). Thin layer over graph.native.Loaded.

- Weights (param) and input buffers get one BO each. Inputs are written to their BO on every call; outputs are read
  from the arena.
- device_bytes(plan, built): estimated device memory (weights + inputs + arena + constants + kernel code/uniform slack).
  The manager service gets this much as a share from MemoryPool before building.
- Called from one thread only (the GPU worker).
"""

from __future__ import annotations

import importlib
import time
from collections.abc import Callable, Sequence
from types import ModuleType
from typing import Any

import numpy as np

PAGE = 4096
SLACK = 4 << 20             # slack for the kernel code BO and uniform BOs (two job lists)


def _page(n: int) -> int:
    return -(-max(n, 1) // PAGE) * PAGE


def device_bytes(plan: Any, built: Any) -> int:
    ext = sum(_page(st.nbytes + 64) for st in plan.externals)
    return ext + _page(plan.arena_bytes + 4096) + _page(plan.const_bytes + 4096) + SLACK


class Executable:
    def __init__(self, G: ModuleType, dev: Any, built: Any, plan: Any, binary: Callable[[str], bytes],
                 timeout_s: float = 10.0) -> None:
        import qpu_native as qn
        self.qn = qn
        native = importlib.import_module(f"{G.__name__}.native")
        self.dev, self.built = dev, built
        self.bos: list[Any] = []
        self.inputs: dict[Any, Any] = {}
        bind = {}
        try:
            for st in plan.externals:
                bo = dev.alloc(_page(st.nbytes + 64))
                self.bos.append(bo)
                bind[st] = bo
                if st.kind == "param":
                    a = built.params[st.name]
                    if a.nbytes != st.nbytes:
                        raise ValueError(f"weight {st.name}: {a.nbytes} B ≠ {st.nbytes} B")
                    qn.write_bytes(bo, a.tobytes())
                elif st.kind == "input":
                    self.inputs[st] = bo
                else:
                    raise ValueError(f"cannot bind external storage {st}")
            self.loaded = native.Loaded(dev, plan, bind, binary, timeout_s)
        except BaseException:
            self._free()
            raise
        self.GraphRunError = native.GraphRunError
        self.last_run_s = 0.0

    def _free(self) -> None:
        for bo in self.bos:
            self.dev.free(bo)
        self.bos = []

    def run(self, arrays: Sequence[np.ndarray], values: Sequence[Any] | None = None) -> list[np.ndarray]:
        """Write the input arrays (in model input order), run, then read values (default: model outputs)."""
        if len(arrays) != len(self.built.in_values):
            raise ValueError(f"{len(arrays)} inputs ≠ {len(self.built.in_values)}")
        for v, a in zip(self.built.in_values, arrays):
            if tuple(a.shape) != tuple(v.shape) or a.dtype != np.float32:
                raise ValueError(f"input {v.name}: {a.dtype}{list(a.shape)} ≠ float32{list(v.shape)}")
            bo = self.inputs.get(v.storage)
            if bo is not None:                       # unused inputs were removed by optimization
                self.qn.write_bytes(bo, np.ascontiguousarray(a).tobytes())
        t0 = time.monotonic()
        # Count only resets that happen during this run. Resets between requests (other models or processes) do not
        # affect this result; taking the baseline at build time would flag gpu_reset on another model's next request.
        self.loaded.resets = self.dev.reset_count()
        self.loaded.run()
        self.last_run_s = time.monotonic() - t0       # from submit to waiting for GPU completion
        out = []
        for v in (values if values is not None else self.built.out_values):
            dt = np.float32 if v.dtype == "f32" else np.int64
            out.append(np.frombuffer(self.loaded.read(v), dtype=dt).reshape(v.shape).copy())
        return out

    def close(self) -> None:
        loaded = getattr(self, "loaded", None)
        if loaded is not None:
            loaded.close()
            self.loaded = None
        self._free()
