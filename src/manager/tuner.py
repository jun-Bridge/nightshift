"""Tuner.

Queues GEMM shapes reported by drivers (tuning_request), measures tile-order group candidates (kernels/tuning.py)
while the GPU is idle, and writes the result to run/tuning.json (temp file, then rename). After writing, it sends
tuning_updated (new hash) to all attached drivers. The persistent copy is data/cache/tuning/<device identity hash>.json
and is restored to run/ when the manager service comes back up.

- Idle: the cumulative CSD job count in v3d sysfs `gpu_stats` stays unchanged for IDLE_S. Without that file, only when
  no driver is attached.
- Pauses when another process uses the GPU: if the CSD job count difference across a measurement exceeds the jobs we
  submitted, that shape's measurement is discarded, and it waits for idle again and restarts from scratch.
- Measuring: default first, then for each candidate 1 warmup plus REPEAT runs, median wall time from submit to
  completion. A candidate whose warmup exceeds CUTOFF times the default is cut off there (transposed B has a group that
  is 7x slower, so this avoids holding the GPU long). If the fastest candidate beats the default by at least MARGIN,
  both are measured once more (confirmation) and it is picked only if it still wins by MARGIN. A single measured
  difference can be noise (observed: picked at 26 vs 32 ms, equal on re-measure). So after tuning, that GEMM is never
  slower than before.
- Kernel planner and binaries come from the unfolded driver (current/python/qpu_engine/kernels, current/kernels), and
  binaries are checked against the SHA-256 list (same rule as the driver).
- Device memory comes from a MemoryPool share ("tuner") and is returned when done. If short, the shape is dropped
  (retried on the next request).
"""

from __future__ import annotations

import asyncio
import collections
import ctypes
import hashlib
import json
import logging
import os
import statistics
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

from . import deployed
from .alloc import MemoryPool

log = logging.getLogger("manager.tuner")

IDLE_S = 2.0            # idle if no CSD jobs for this long
POLL_S = 0.25
REPEAT = 5
MARGIN = 0.03           # switch only if at least 3% faster than default (both first measure and confirmation)
CUTOFF = 1.5            # stop measuring a candidate whose warmup exceeds this multiple of the default
MAX_BYTES = 128 << 20   # max measurement buffer size for one shape
QUEUE_MAX = 256
RUN_TIMEOUT_S = 10.0
PAGE = 4096
POOL_KEY = "tuner"


class Busy(Exception):
    """Another process used the GPU during measurement."""


def gpu_stats_path(node: str) -> Path:
    """v3d sysfs gpu_stats of the render node (kernel 6.8+). On older kernels the path does not exist."""
    return Path("/sys/class/drm") / Path(node).name / "device" / "gpu_stats"


def csd_jobs(path: Path) -> int | None:
    """Cumulative CSD job count from gpu_stats. None if the file is missing or the format differs."""
    try:
        text = path.read_text()
    except OSError:
        return None
    for line in text.splitlines():
        f = line.split()
        if len(f) >= 3 and f[0] == "csd" and f[2].isdigit():
            return int(f[2])
    return None


def store_name(version_file: Path) -> str:
    """Persistent file name: first 16 hex chars of the SHA-256 of the unfolded VERSION's second line (device identity:
    v3d version, ident, board)."""
    try:
        identity = version_file.read_text().splitlines()[1]
    except (OSError, IndexError):
        identity = "unknown"
    return hashlib.sha256(identity.encode()).hexdigest()[:16] + ".json"


@dataclass(frozen=True)
class Paths:
    run_root: Path          # /run/qpu-engine (current/, run/)
    store: Path | None      # data/cache/tuning (None: no persistent copy)

    @property
    def table(self) -> Path:
        return self.run_root / "run" / "tuning.json"

    @property
    def current(self) -> Path:
        return self.run_root / "current"

    def store_file(self) -> Path | None:
        return self.store / store_name(self.current / "VERSION") if self.store is not None else None


def write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".qpu-{path.name}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def restore(paths: Paths) -> bool:
    """At manager startup: if run/tuning.json is missing and a persistent copy exists, restore it. True if restored."""
    src = paths.store_file()
    if src is None or paths.table.exists() or not src.is_file():
        return False
    write_atomic(paths.table, src.read_bytes())
    log.info("restored tuning results: %s → %s", src, paths.table)
    return True


class Bench:
    """Benchmark (blocking, used by the tuner thread only). Opens its own render node fd; kernel binaries are checked
    against the unfolded list."""

    def __init__(self, node: str, current: Path, stats: Path) -> None:
        import qpu_native as qn
        self.qn = qn
        self.tk = deployed.module(current, "kernels.tuning")
        self.binary = deployed.Binaries(current)
        self.stats = stats
        self.dev = qn.Device(qn.Lib(), node)
        self.code: dict[str, Any] = {}

    def close(self) -> None:
        self.dev.close()

    def _code(self, source: str) -> Any:
        key = self.binary.K.source_key(source)
        if key not in self.code:
            blob = self.binary(source)                  # SHA-256 check
            bo = self.dev.alloc(-(-len(blob) // PAGE) * PAGE)
            self.qn.write_bytes(bo, blob)
            self.code[key] = bo
        return self.code[key]

    def _job(self, code: Any, unif: Any, data: list[Any], d: Any) -> Any:
        qn = self.qn
        handles = (ctypes.c_uint32 * (2 + len(data)))(code.handle, unif.handle, *(b.handle for b in data))
        job = qn.CsdJob()
        job.wg_count[:] = list(d.wg_count)
        job.wg_size, job.wgs_per_sg = d.wg_size, d.wgs_per_sg
        job.shader_addr, job.uniforms_addr, job.flags = code.gpu_addr, unif.gpu_addr, d.flags
        job.bo_handles, job.bo_count = handles, len(handles)
        job.bo_handles_keep = handles  # type: ignore[attr-defined]  keep alive until submit
        return job

    def measure(self, kernel: str, shape: tuple[int, int, int], grp: tuple[int, int],
                cutoff: float | None = None) -> float:
        """Median time (s) of REPEAT runs of one GEMM with that group. If warmup exceeds cutoff s, returns the
        warmup time only. Busy if another process uses the GPU."""
        bos: list[Any] = []

        def alloc(n: int, data: bytes | None) -> int:
            bo = self.dev.alloc(-(-max(n, 1) // PAGE) * PAGE + PAGE)
            bos.append(bo)
            if data:
                self.qn.write_bytes(bo, data)
            return int(bo.gpu_addr)

        unifs: list[Any] = []
        try:
            jobs = []
            for src, dispatches in self.tk.workload(kernel, shape, grp, alloc):
                code = self._code(src)
                for d in dispatches:
                    raw = b"".join((v & 0xFFFFFFFF).to_bytes(4, "little") for v in d.uniforms)
                    unif = self.dev.alloc(-(-len(raw) // PAGE) * PAGE)
                    self.qn.write_bytes(unif, raw)
                    unifs.append(unif)
                    jobs.append(self._job(code, unif, bos, d))
            times = []
            resets = self.dev.reset_count()
            for i in range(REPEAT + 1):
                before = csd_jobs(self.stats)
                t0 = time.perf_counter()
                for job in jobs:
                    self.dev.submit_csd(job)
                status = self.dev.wait_idle(int(RUN_TIMEOUT_S * 1e9))
                elapsed = time.perf_counter() - t0
                after = csd_jobs(self.stats)
                if status != self.qn.QE_OK or self.dev.reset_count() != resets:
                    raise RuntimeError(f"tuning measurement failed ({kernel} {shape} {grp}: status {status})")
                if before is not None and after is not None and after - before > len(jobs):
                    raise Busy
                if i:
                    times.append(elapsed)
                elif cutoff is not None and elapsed > cutoff:
                    return elapsed
            return statistics.median(times)
        finally:
            for bo in unifs + bos:
                self.dev.free(bo)


Notify = Callable[[str], Awaitable[None]]


class Tuner:
    """One queue and one measurement task. submit is called by the control socket handler (same event loop)."""

    def __init__(self, paths: Paths, node: str, pool: MemoryPool | None, notify: Notify,
                 clients: Callable[[], int], idle_s: float = IDLE_S) -> None:
        self.paths = paths
        self.node = node
        self.pool = pool
        self.notify = notify
        self.clients = clients
        self.idle_s = idle_s
        self.stats = gpu_stats_path(node)
        self.queue: collections.deque[tuple[str, tuple[int, int, int]]] = collections.deque()
        self.wake = asyncio.Event()
        self.counts = {"requested": 0, "tuned": 0, "changed": 0, "paused": 0, "dropped": 0}
        self.entries: dict[str, dict[str, Any]] = self._read_entries()
        self._bench: Bench | None = None
        self._task: asyncio.Task[None] | None = None
        self._tk: ModuleType | None = None

    # ---- table ----

    def _read_entries(self) -> dict[str, dict[str, Any]]:
        try:
            data = json.loads(self.paths.table.read_bytes())
            return dict(data.get("entries") or {})
        except (OSError, ValueError, AttributeError):
            return {}

    def _write(self) -> str:
        raw = (json.dumps({"format": 1, "entries": self.entries}, ensure_ascii=False, indent=1, sort_keys=True)
               + "\n").encode()
        write_atomic(self.paths.table, raw)
        store = self.paths.store_file()
        if store is not None:
            try:
                store.parent.mkdir(mode=0o750, parents=True, exist_ok=True)
                write_atomic(store, raw)
            except OSError as e:
                log.warning("could not write persistent tuning copy (run/ was written): %s", e)
        return hashlib.sha256(raw).hexdigest()

    # ---- requests ----

    def tk(self) -> ModuleType:
        if self._tk is None:
            self._tk = deployed.module(self.paths.current, "kernels.tuning")
        return self._tk

    def submit(self, kernel: str, shape: list[int], dtype: str) -> bool:
        """True if accepted. Drops unknown kernel or dtype, shapes not of length 3, oversized shapes, and shapes already
        measured or queued."""
        self.counts["requested"] += 1
        try:
            tk = self.tk()
        except (ImportError, OSError, SyntaxError) as e:    # no unfolded planner package: use default tiles
            log.warning("dropping tuning request (could not load the kernel planner package): %s", e)
            self.counts["dropped"] += 1
            return False
        if tk.KERNELS.get(kernel) != dtype or len(shape) != 3:
            self.counts["dropped"] += 1
            return False
        item = (kernel, (int(shape[0]), int(shape[1]), int(shape[2])))
        k = tk.key(*item)
        if (k in self.entries or item in self.queue or len(self.queue) >= QUEUE_MAX
                or tk.workload_bytes(*item) > MAX_BYTES):
            self.counts["dropped"] += 1
            return False
        self.queue.append(item)
        self.wake.set()
        return True

    def view(self) -> dict[str, Any]:
        return {**self.counts, "queued": len(self.queue), "entries": len(self.entries)}

    # ---- run ----

    def start(self) -> None:
        self._task = asyncio.create_task(self._run(), name="tuner")

    async def close(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        if self._bench is not None:
            await asyncio.to_thread(self._bench.close)
            self._bench = None

    async def wait_idle(self) -> None:
        """Wait until the CSD job count is unchanged for idle_s (without the file, until no driver is attached)."""
        last, since = csd_jobs(self.stats), time.monotonic()
        while True:
            await asyncio.sleep(POLL_S)
            now = csd_jobs(self.stats)
            if now is None:
                if self.clients() == 0:
                    return
                since = time.monotonic()
                continue
            if now != last:
                last, since = now, time.monotonic()
            elif time.monotonic() - since >= self.idle_s:
                return

    async def _run(self) -> None:
        while True:
            if not self.queue:
                self.wake.clear()
                await self.wake.wait()
                continue
            kernel, shape = self.queue[0]
            await self.wait_idle()
            try:
                result = await self._tune(kernel, shape)
            except Busy:
                self.counts["paused"] += 1
                log.info("tuning paused: another process is using the GPU (%s %s, retry when idle)", kernel, shape)
                continue
            except Exception as e:   # drop only this shape and keep the tuner running (cause goes to the log)
                log.warning("tuning failed, dropped: %s %s: %s: %s", kernel, shape, type(e).__name__, e)
                self.counts["dropped"] += 1
                self.queue.popleft()
                continue
            self.queue.popleft()
            if result is None:
                self.counts["dropped"] += 1
                continue
            self.entries[self.tk().key(kernel, shape)] = result
            self.counts["tuned"] += 1
            self.counts["changed"] += result["group"] != list(self.tk().DEFAULT[kernel])
            h = self._write()
            log.info("tuned: %s %s → group %s (%.3f ms, default %.3f ms), hash %s", kernel, shape, result["group"],
                     result["ms"], result["default_ms"], h[:12])
            await self.notify(h)

    async def _tune(self, kernel: str, shape: tuple[int, int, int]) -> dict[str, Any] | None:
        tk = self.tk()
        need = tk.workload_bytes(kernel, shape) + (1 << 20)     # + kernel and uniform buffers
        if self.pool is not None:
            need = -(-need // self.pool.align) * self.pool.align    # shares round down to align, so round up
            got = self.pool.grant(POOL_KEY, need)
            if got < need:
                self.pool.release(POOL_KEY)
                log.info("tuning deferred: not enough device memory for %d B (%s %s)", need, kernel, shape)
                return None
        try:
            if self._bench is None:
                self._bench = await asyncio.to_thread(Bench, self.node, self.paths.current, self.stats)
            bench = self._bench
            default = tk.DEFAULT[kernel]
            base = await asyncio.to_thread(bench.measure, kernel, shape, default)
            best, best_t = default, base
            for grp in tk.CANDIDATES[kernel]:
                if grp == default:
                    continue
                t = await asyncio.to_thread(bench.measure, kernel, shape, grp, base * CUTOFF)
                if t < best_t:
                    best, best_t = grp, t
            if best != default and best_t <= base * (1 - MARGIN):       # confirm: measure both again
                base = await asyncio.to_thread(bench.measure, kernel, shape, default)
                best_t = await asyncio.to_thread(bench.measure, kernel, shape, best)
            if best_t > base * (1 - MARGIN):
                best, best_t = default, base
            return {"group": list(best), "ms": round(best_t * 1e3, 4), "default_ms": round(base * 1e3, 4),
                    "candidates": len(tk.CANDIDATES[kernel]), "date": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        finally:
            if self.pool is not None:
                self.pool.release(POOL_KEY)
