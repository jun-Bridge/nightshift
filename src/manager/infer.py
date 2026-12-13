"""`POST /v1/infer` (HTTP side path).

Flow of one request:
1. On the event loop, check the body, path strings, and model state, then take a wait slot. If 32 requests are
   already waiting, 503 `overloaded`. This step does not go through a thread, so concurrent requests count exactly.
2. Read the input `.npy` from the exchange folder, check it against the registered shape and dtype (400), and
   check the output path ahead of time (thread).
3. Queue on the GPU thread at inference priority. The wait slot is released when the GPU picks the job up.
4. Write the output fully under a temp name and rename it (thread). 507 if the disk is full.
If not done within 30 s of acceptance, 504 `timeout`. Requests the GPU has not picked up yet are cancelled; output of
requests that already ran is not written.
"""

from __future__ import annotations

import asyncio
import collections
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from .exchange import (MAX_HEADER, BadInput, Exchange, NoSpace, NotFound, PathError, check, npy_bytes, npy_header,
                       npy_load)
from .gpu import INFER
from .models import ApiError, Entry, Registry

MAX_WAITING = 32
DEADLINE_S = 30.0
LATENCY_KEEP = 1000             # latency distribution uses this many recent requests
FIELDS = {"model", "input", "output"}
THERMAL = Path("/sys/class/thermal/thermal_zone0/temp")


class _Slot:
    """One wait slot. Released once, when the GPU picks the job up or the request ends before that."""

    def __init__(self, service: InferService) -> None:
        self.service, self.held = service, True

    def release(self) -> None:
        with self.service.lock:
            if self.held:
                self.held = False
                self.service.waiting -= 1


class InferService:
    def __init__(self, registry: Registry, exchange: Exchange, deadline_s: float = DEADLINE_S,
                 max_waiting: int = MAX_WAITING) -> None:
        self.registry, self.exchange = registry, exchange
        self.deadline_s, self.max_waiting = deadline_s, max_waiting
        self.lock = threading.Lock()
        self.waiting = 0
        self.counts: collections.Counter[str] = collections.Counter()
        self.latency_ms: collections.deque[float] = collections.deque(maxlen=LATENCY_KEEP)

    # ---- requests --------------------------------------------------------------------------------------------------

    async def handle(self, body: Any) -> dict[str, Any]:
        t0 = time.monotonic()
        try:
            res = await self._handle(body, t0)
        except ApiError as e:
            self.counts[e.error] += 1
            raise
        self.counts["ok"] += 1
        self.latency_ms.append(res["latency_ms"])
        return res

    async def _handle(self, body: Any, t0: float) -> dict[str, Any]:
        name, inp, out = self._parse(body)
        e = self.registry.ready_entry(name)
        slot = self._take_slot()
        try:
            x = await self._before(asyncio.to_thread(self._read_input, e, inp, out), t0)

            def job() -> tuple[np.ndarray, float]:
                slot.release()
                return self.registry.infer_gpu(e, x)
            fut = self.registry.gpu.submit(job, INFER)
            try:
                y, gpu_s = await self._before(asyncio.wrap_future(fut), t0)
            except ApiError:
                fut.cancel()
                raise
        finally:
            slot.release()
        if time.monotonic() - t0 > self.deadline_s:
            raise ApiError(504, "timeout", f"not finished within {self.deadline_s:.0f} s of acceptance")
        await asyncio.to_thread(self._write_output, out, y)
        return {"latency_ms": round((time.monotonic() - t0) * 1e3, 3), "gpu_ms": round(gpu_s * 1e3, 3)}

    def _parse(self, body: Any) -> tuple[str, str, str]:
        if not isinstance(body, dict):
            raise ApiError(400, "bad_request", "body must be a JSON object")
        if set(body) != FIELDS:
            raise ApiError(400, "bad_request", f"fields must be {sorted(FIELDS)}")
        name, inp, out = body["model"], body["input"], body["output"]
        if not all(isinstance(v, str) for v in (name, inp, out)):
            raise ApiError(400, "bad_request", "model, input and output must be strings")
        for path in (inp, out):
            try:
                check(path)
            except PathError as ex:
                raise ApiError(400, "bad_path", str(ex)) from None
        return name, inp, out

    def _take_slot(self) -> _Slot:
        with self.lock:
            if self.waiting >= self.max_waiting:
                raise ApiError(503, "overloaded", f"already {self.max_waiting} requests waiting")
            self.waiting += 1
        return _Slot(self)

    async def _before(self, aw: Any, t0: float) -> Any:
        """The result if done before the deadline, otherwise 504."""
        left = self.deadline_s - (time.monotonic() - t0)
        try:
            return await asyncio.wait_for(aw, max(left, 0.0))
        except TimeoutError:
            raise ApiError(504, "timeout", f"not finished within {self.deadline_s:.0f} s of acceptance") from None

    # ---- exchange folder (runs in a thread) ------------------------------------------------------------------------

    def _read_input(self, e: Entry, inp: str, out: str) -> np.ndarray:
        """Read the input, check it against the registered shape and dtype, and check the output path ahead."""
        spec = e.inputs[0]
        shape, dtype = tuple(spec["shape"]), np.dtype(spec["dtype"])
        want = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
        try:
            raw = self.exchange.read_file(inp, want + 10 + MAX_HEADER)
            dt, got_shape, _ = npy_header(raw)
            if dt != dtype:
                raise ApiError(400, "bad_dtype", f"input dtype {dt} ≠ model {dtype}")
            if tuple(got_shape) != shape:
                raise ApiError(400, "bad_shape", f"input shape {list(got_shape)} ≠ model {list(shape)}")
            x = npy_load(raw)
            self.exchange.check_output(out)
        except NotFound as ex:
            raise ApiError(400, "not_found", str(ex)) from None
        except PathError as ex:
            raise ApiError(400, "bad_path", str(ex)) from None
        except BadInput as ex:
            raise ApiError(400, "bad_input", str(ex)) from None
        return x

    def _write_output(self, out: str, y: np.ndarray) -> None:
        try:
            self.exchange.write_file(out, npy_bytes(y))
        except NoSpace as ex:
            raise ApiError(507, "insufficient_storage", str(ex)) from None
        except NotFound as ex:
            raise ApiError(400, "not_found", str(ex)) from None
        except PathError as ex:
            raise ApiError(400, "bad_path", str(ex)) from None

    # ---- stats (/v1/stats) -----------------------------------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        lat = sorted(self.latency_ms)

        def pct(q: float) -> float | None:
            return lat[min(len(lat) - 1, int(q * len(lat)))] if lat else None
        with self.lock:
            waiting = self.waiting
        return {"requests": sum(self.counts.values()), "by_result": dict(sorted(self.counts.items())),
                "waiting": waiting,
                "latency_ms": {"count": len(lat), "p50": pct(0.5), "p90": pct(0.9), "p99": pct(0.99),
                               "max": lat[-1] if lat else None},
                "resets_in_window": len(self.registry.resets), "reset_storm": self.registry.storm}


def temperature_c(path: Path = THERMAL) -> float | None:
    try:
        return int(path.read_text().strip()) / 1000.0
    except (OSError, ValueError):
        return None
