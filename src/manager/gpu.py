"""The only thread that uses the manager service's device fd (HTTP side path).

All device calls (BO alloc and write, job list submit and wait, free) run on this thread. Work arrives on a priority
queue: inference (INFER) is taken before convert, calibrate, load, and unload (CONVERT), and FIFO within a priority.
Calibration is queued one input at a time, so even while a large model converts, inference waits at most one
calibration run. Work cancelled before it starts (inference past its deadline) is skipped.
"""

from __future__ import annotations

import concurrent.futures
import itertools
import queue
import threading
from collections.abc import Callable
from typing import Any, TypeVar

T = TypeVar("T")

INFER = 0
CONVERT = 1


class GpuThread:
    def __init__(self, name: str = "qpu-gpu") -> None:
        self._q: queue.PriorityQueue[tuple[int, int, Any, Any]] = queue.PriorityQueue()
        self._seq = itertools.count()
        self._closed = False
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._loop, name=name, daemon=True)
        self._thread.start()

    def submit(self, fn: Callable[[], T], prio: int) -> concurrent.futures.Future[T]:
        fut: concurrent.futures.Future[T] = concurrent.futures.Future()
        with self._lock:
            if self._closed:
                raise RuntimeError("GPU thread is closed")
            self._q.put((prio, next(self._seq), fn, fut))
        return fut

    def call(self, fn: Callable[[], T], prio: int = CONVERT) -> T:
        """Queue work and wait for it (called from outside the GPU thread, e.g. the convert worker)."""
        if threading.current_thread() is self._thread:
            return fn()                             # reentrant call on the GPU thread runs directly (avoids deadlock)
        return self.submit(fn, prio).result()

    def pending(self) -> int:
        return self._q.qsize()

    def close(self, timeout: float = 60.0) -> None:
        """Stop after running all work already queued."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._q.put((99, next(self._seq), None, None))
        self._thread.join(timeout)
        if self._thread.is_alive():
            raise RuntimeError(f"GPU thread did not stop within {timeout} s")

    def _loop(self) -> None:
        while True:
            _, _, fn, fut = self._q.get()
            if fn is None:
                return
            if not fut.set_running_or_notify_cancel():
                continue
            try:
                fut.set_result(fn())
            except BaseException as ex:         # the waiting side re-raises it
                fut.set_exception(ex)
