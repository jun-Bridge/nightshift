"""Model registry for the HTTP side path.

Registration (POST /v1/models) checks the following within the request (ApiError on failure). If all pass, the ONNX
file (and external data) is copied to `data/models/<name>/`, marked converting, and handed to the GPU worker:
  body format → name format → precision value → path rules → files exist → duplicate name (409) → int8 without calib
  (422) → ONNX parsing and operator support (422 + unsupported_ops).
Conversion (one worker thread, one device fd): I/O checks → (int8) two-pass calibration (calib.py) → load the final
graph on the GPU → ready. On failure: failed + error (insufficient_memory, calib_shape_mismatch, conversion_error,
interrupted, artifact_corrupt).

Artifacts (model folder): model.json (state and spec), source.onnx and external data files (at the relative locations
the ONNX file names), scales.json (int8: per-layer kind, s_x, zp, SQNR), manifest.json (file → SHA-256). The G graph
and bound weights are rebuilt at load time from source.onnx + scales.json (not stored as files, so nothing can drift
out of sync). At startup: models that were converting become failed (interrupted); ready models are checked against
the manifest and become failed (artifact_corrupt) on mismatch, otherwise the worker reloads them (calibration data is
not read again).

Delete: removed from the list immediately (so the name can be reused at once), the folder is moved to `.trash-*`, then
the worker frees the GPU buffers and deletes it. A conversion in progress has its result discarded when it finishes.
"""

from __future__ import annotations

import collections
import concurrent.futures
import hashlib
import json
import logging
import os
import re
import secrets
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

from . import calib, deployed, onnx2g, onnxpb
from .alloc import MemoryPool
from .exchange import BadInput, Exchange, NotFound, PathError, npy_load
from .executor import Executable, device_bytes
from .gpu import CONVERT, GpuThread

log = logging.getLogger("qpu-engine.models")

NAME_RE = re.compile(r"[a-z0-9_-]{1,64}")
PRECISIONS = ("int8", "fp16", "fp32")
ONNX_MAX = 256 << 20            # main ONNX file (excluding external data)
EXTERNAL_MAX = 2 << 30          # one external data file
CALIB_MAX = 1024                # max number of calibration files (400 recommended)
NPY_MAX = 64 << 20
RESERVED = ("model.json", "manifest.json", "scales.json", "source.onnx")
FORMAT = 1
ERRORS = ("insufficient_memory", "calib_shape_mismatch", "conversion_error", "interrupted", "artifact_corrupt")
RESET_WINDOW_S = 600.0         # within this window,
RESET_STORM = 3                # this many resets means reset_storm


class ApiError(Exception):
    def __init__(self, status: int, error: str, detail: str = "", **extra: Any) -> None:
        super().__init__(detail or error)
        self.status, self.error, self.detail, self.extra = status, error, detail, extra

    def body(self) -> dict[str, Any]:
        return {"error": self.error, **({"detail": self.detail} if self.detail else {}), **self.extra}


class Failed(Exception):
    """Conversion failure (error code and description)."""

    def __init__(self, error: str, detail: str) -> None:
        super().__init__(detail)
        self.error, self.detail = error, detail


@dataclass
class Entry:
    name: str
    precision: str
    dir: Path
    status: str = "converting"
    error: str | None = None
    detail: str | None = None
    promoted_layers: list[str] = field(default_factory=list)
    inputs: list[dict[str, Any]] = field(default_factory=list)
    outputs: list[dict[str, Any]] = field(default_factory=list)
    created: str = ""
    externals: list[str] = field(default_factory=list)
    calib: str | None = None
    calib_files: list[str] = field(default_factory=list)
    cache_key: str = ""
    deleted: bool = False
    runtime: Executable | None = None
    built: Any = None

    def view(self) -> dict[str, Any]:
        return {"name": self.name, "status": self.status, "error": self.error, "detail": self.detail,
                "precision": self.precision, "promoted_layers": self.promoted_layers, "inputs": self.inputs,
                "outputs": self.outputs, "created": self.created, "loaded": self.runtime is not None}

    def record(self) -> dict[str, Any]:
        return {"format": FORMAT, "name": self.name, "precision": self.precision, "status": self.status,
                "error": self.error, "detail": self.detail, "promoted_layers": self.promoted_layers,
                "inputs": self.inputs, "outputs": self.outputs, "created": self.created, "externals": self.externals,
                "calib": self.calib, "calib_files": self.calib_files, "cache_key": self.cache_key}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".qpu-{secrets.token_hex(4)}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _json(path: Path, obj: Any) -> None:
    _write_atomic(path, (json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True) + "\n").encode())


class Registry:
    def __init__(self, root: Path, exchange: Exchange, current: Path, node: str, pool: MemoryPool | None,
                 driver_version: str, device_id: str, binary: Any = None, graph: ModuleType | None = None) -> None:
        self.root, self.exchange, self.current, self.node, self.pool = root, exchange, current, node, pool
        self.driver_version, self.device_id = driver_version, device_id
        self._binary, self._G = binary, graph
        self.entries: dict[str, Entry] = {}
        self.lock = threading.Lock()
        self.worker = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="qpu-m5")
        self.gpu = GpuThread()
        self.dev: Any = None
        self.closed = False
        self.resets: collections.deque[float] = collections.deque()
        self.storm = False

    # ---- unfolded code ---------------------------------------------------------------------------------------------

    @property
    def G(self) -> ModuleType:
        if self._G is None:
            self._G = deployed.module(self.current, "graph")
        return self._G

    @property
    def binary(self) -> Any:
        if self._binary is None:
            self._binary = deployed.Binaries(self.current)
        return self._binary

    # ---- start and stop --------------------------------------------------------------------------------------------

    def start(self) -> None:
        """Scan the folder and restore state. Leftover .trash-* folders are deleted."""
        self.root.mkdir(parents=True, exist_ok=True)
        for d in sorted(self.root.iterdir()):
            if d.name.startswith(".trash-"):
                shutil.rmtree(d, ignore_errors=True)
                continue
            if not d.is_dir() or not NAME_RE.fullmatch(d.name):
                continue
            try:
                rec = json.loads((d / "model.json").read_text())
                e = Entry(rec["name"], rec["precision"], d, rec["status"], rec.get("error"), rec.get("detail"),
                          rec.get("promoted_layers", []), rec.get("inputs", []), rec.get("outputs", []),
                          rec.get("created", ""), rec.get("externals", []), rec.get("calib"),
                          rec.get("calib_files", []), rec.get("cache_key", ""))
            except (OSError, ValueError, KeyError, TypeError) as ex:
                log.warning("skipping unreadable model folder %s: %s", d, ex)
                continue
            if e.name != d.name:
                continue
            self.entries[e.name] = e
            if e.status == "converting":
                self._fail(e, "interrupted", "manager service stopped during conversion")
            elif e.status == "ready":
                bad = self._verify(e)
                if bad:
                    self._fail(e, "artifact_corrupt", f"SHA-256 does not match the manifest: {', '.join(bad)}")
                else:
                    self.worker.submit(self._job, e, False)

    def close(self) -> None:
        """Stop the worker and release GPU buffers and the device (fold)."""
        self.closed = True
        self.worker.shutdown(wait=True, cancel_futures=True)
        with self.lock:
            entries = list(self.entries.values())
        for e in entries:
            self._unload(e)
        self.gpu.call(self._close_device)
        self.gpu.close()

    def _close_device(self) -> None:
        if self.dev is not None:
            self.dev.close()
            self.dev = None

    # ---- queries ---------------------------------------------------------------------------------------------------

    def list(self) -> list[dict[str, Any]]:
        with self.lock:
            return [e.view() for e in sorted(self.entries.values(), key=lambda e: e.name)]

    def get(self, name: str) -> dict[str, Any]:
        with self.lock:
            e = self.entries.get(name)
            if e is None:
                raise ApiError(404, "not_found", f"model {name} not found")
            return e.view()

    def loaded(self) -> list[str]:
        with self.lock:
            return sorted(e.name for e in self.entries.values() if e.runtime is not None)

    # ---- registration ----------------------------------------------------------------------------------------------

    def register(self, body: Any) -> dict[str, Any]:
        if not isinstance(body, dict):
            raise ApiError(400, "bad_request", "body must be a JSON object")
        extra = set(body) - {"name", "onnx", "precision", "calib"}
        if extra:
            raise ApiError(400, "bad_request", f"unknown fields: {sorted(extra)}")
        name, onnx_path = body.get("name"), body.get("onnx")
        precision = body.get("precision", "int8")
        calib_path = body.get("calib")
        if not isinstance(name, str) or not NAME_RE.fullmatch(name):
            raise ApiError(400, "bad_name", "name must match [a-z0-9_-]{1,64}")
        if precision not in PRECISIONS:
            raise ApiError(400, "bad_precision", f"precision must be one of {list(PRECISIONS)}")
        if not isinstance(onnx_path, str) or (calib_path is not None and not isinstance(calib_path, str)):
            raise ApiError(400, "bad_request", "onnx (string) is required and calib must be a string")
        try:
            raw = self.exchange.read_file(onnx_path, ONNX_MAX)
            calib_files = self.exchange.list_dir(calib_path) if calib_path is not None else []
        except NotFound as ex:
            raise ApiError(400, "not_found", str(ex)) from None
        except (PathError, BadInput) as ex:
            raise ApiError(400, "bad_path", str(ex)) from None
        calib_files = [f for f in calib_files if f.endswith(".npy")]
        with self.lock:
            if name in self.entries:
                raise ApiError(409, "name_exists", f"model {name} already exists. Delete it, then register again")
        if precision == "int8" and calib_path is None:
            raise ApiError(422, "calibration_required", "int8 registration needs calibration data (calib folder)",
                           hint="to use it without calibration data, register with precision \"fp16\"")
        if precision == "int8" and not calib_files:
            raise ApiError(422, "calibration_required", f"calib folder {calib_path} has no .npy files",
                           hint="to use it without calibration data, register with precision \"fp16\"")
        if len(calib_files) > CALIB_MAX:
            raise ApiError(400, "bad_request", f"more than {CALIB_MAX} calibration files")
        try:
            model = onnxpb.parse(raw)
        except onnxpb.OnnxError as ex:
            raise ApiError(422, "onnx_invalid", f"cannot read as ONNX: {ex}") from None
        bad = onnx2g.unsupported(model)
        if bad:
            raise ApiError(422, "unsupported_ops", "operators not in the translation table", unsupported_ops=bad)
        base = onnx_path.rpartition("/")[0]
        externals = sorted({t.external["location"] for t in model.graph.initializers.values()
                            if t.external is not None and "location" in t.external})
        for loc in externals:
            try:
                rel = (base + "/" if base else "") + loc
                if loc.split("/")[0] in RESERVED or not self.exchange.is_file(rel):
                    raise PathError(f"external data location {loc}")
            except NotFound:
                raise ApiError(400, "not_found", f"external data file not found: {loc}") from None
            except PathError as ex:
                raise ApiError(400, "bad_path", f"external data: {ex}") from None
        with self.lock:
            if name in self.entries:
                raise ApiError(409, "name_exists", f"model {name} already exists. Delete it, then register again")
            e = Entry(name, precision, self.root / name, created=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                      externals=externals, calib=calib_path, calib_files=calib_files)
            self.entries[name] = e
        try:
            self._copy_source(e, raw, base, externals)
        except (OSError, PathError, BadInput) as ex:
            with self.lock:
                self.entries.pop(name, None)
            shutil.rmtree(e.dir, ignore_errors=True)
            raise ApiError(400, "bad_path", f"could not copy the ONNX file: {ex}") from None
        e.cache_key = hashlib.sha256("\n".join([
            hashlib.sha256(raw).hexdigest(), precision,
            hashlib.sha256("\n".join(calib_files).encode()).hexdigest(), self.driver_version,
            self.device_id]).encode()).hexdigest()
        self._save(e)
        self.worker.submit(self._job, e, True)
        return {"name": name, "status": "converting"}

    def _copy_source(self, e: Entry, raw: bytes, base: str, externals: list[str]) -> None:
        e.dir.mkdir(mode=0o750)
        _write_atomic(e.dir / "source.onnx", raw)
        for loc in externals:
            dst = e.dir / loc
            dst.parent.mkdir(parents=True, exist_ok=True)
            fd = self.exchange.open((base + "/" if base else "") + loc)
            try:
                if os.fstat(fd).st_size > EXTERNAL_MAX:
                    raise BadInput(f"external data {loc} exceeds {EXTERNAL_MAX} B")
                tmp = dst.with_name(f".qpu-{secrets.token_hex(4)}.tmp")
                with open(fd, "rb", closefd=False) as src, open(tmp, "wb") as out:
                    shutil.copyfileobj(src, out, 1 << 20)
                os.replace(tmp, dst)
            finally:
                os.close(fd)

    # ---- deletion --------------------------------------------------------------------------------------------------

    def delete(self, name: str) -> None:
        with self.lock:
            e = self.entries.pop(name, None)
            if e is None:
                raise ApiError(404, "not_found", f"model {name} not found")
            e.deleted = True
            trash = self.root / f".trash-{name}-{secrets.token_hex(4)}"
            try:
                os.replace(e.dir, trash)
            except OSError as ex:
                log.warning("could not move model folder %s: %s", e.dir, ex)
                trash = e.dir
        if not self.closed:
            self.worker.submit(self._remove, e, trash)

    def _remove(self, e: Entry, trash: Path) -> None:
        self._unload(e)
        shutil.rmtree(trash, ignore_errors=True)

    # ---- worker ----------------------------------------------------------------------------------------------------

    def _device(self) -> Any:
        if self.dev is None:
            import qpu_native as qn
            self.dev = qn.Device(qn.Lib(), self.node)
        return self.dev

    def _job(self, e: Entry, convert: bool) -> None:
        if e.deleted or self.closed:
            return
        try:
            self._convert(e) if convert else self._load(e)
        except Failed as f:
            self._fail(e, f.error, f.detail)
        except Exception as ex:          # fail only this model, keep the worker running (cause in state and log)
            log.exception("model %s conversion failed", e.name)
            self._fail(e, "conversion_error", f"{type(ex).__name__}: {ex}")
        if e.deleted:
            self._unload(e)

    def _arrays(self, e: Entry, model: onnxpb.Model) -> Any:
        own = Exchange(e.dir)
        cache: dict[str, np.ndarray] = {}

        def read_external(loc: str, off: int, n: int) -> bytes:
            if loc not in e.externals:
                raise onnxpb.OnnxError(f"external data location {loc}")
            return own.read_range(loc, off, n)

        def arrays(name: str) -> np.ndarray:
            if name not in cache:
                cache[name] = model.graph.initializers[name].array(read_external)
            return cache[name]
        return arrays

    def _model(self, e: Entry) -> tuple[onnxpb.Model, Any]:
        try:
            model = onnxpb.parse((e.dir / "source.onnx").read_bytes())
            onnx2g.check_io(model)
        except (onnxpb.OnnxError, onnx2g.ConvertError) as ex:
            raise Failed("conversion_error", str(ex)) from None
        return model, self._arrays(e, model)

    def _grant(self, key: Any, need: int) -> None:
        if self.pool is None:
            return
        got = self.pool.grant(key, -(-need // self.pool.align) * self.pool.align)
        if got < need:
            self.pool.release(key)
            raise Failed("insufficient_memory", f"needs {need} B of device memory but only {got} B is left")

    def _executable(self, built: Any, key: Any) -> Executable:
        p = self.G.plan(built.graph)
        self._grant(key, device_bytes(p, built))
        try:
            return self._on_gpu(lambda: Executable(self.G, self._device(), built, p, self.binary))
        except BaseException:
            if self.pool is not None:
                self.pool.release(key)
            raise

    def _on_gpu(self, fn: Any, prio: int = CONVERT) -> Any:
        """Run on the GPU thread and wait. Resets and wait timeouts are counted."""
        def wrapped() -> Any:
            try:
                return fn()
            except Exception as ex:
                if type(ex).__name__ == "GraphRunError":
                    self._note_reset(str(ex))
                raise
        return self.gpu.call(wrapped, prio)

    def _note_reset(self, why: str) -> None:
        now = time.monotonic()
        with self.lock:
            self.resets.append(now)
            while self.resets and now - self.resets[0] > RESET_WINDOW_S:
                self.resets.popleft()
            if len(self.resets) >= RESET_STORM and not self.storm:
                self.storm = True
                log.error("reset_storm: within %.0f s, %d resets. Restart the container to clear it", RESET_WINDOW_S,
                          len(self.resets))
        log.warning("GPU reset or wait timeout: %s", why)

    def _build(self, model: onnxpb.Model, arrays: Any, precision: str, quant: Any = None, mode: str = "run") -> Any:
        try:
            return onnx2g.build(self.G, model, arrays, precision, quant, mode)
        except (onnx2g.ConvertError, onnxpb.OnnxError) as ex:
            raise Failed("conversion_error", str(ex)) from None

    def _calibrate(self, e: Entry, model: onnxpb.Model, arrays: Any) -> dict[str, dict[str, Any]]:
        specs, _ = onnx2g.check_io(model)
        if len(specs) != 1:
            raise Failed("conversion_error", "int8 calibration supports only single-input models")
        spec = specs[0]

        def load(f: str) -> np.ndarray:
            rel = f"{e.calib}/{f}"
            try:
                a = npy_load(self.exchange.read_file(rel, NPY_MAX))
            except (NotFound, PathError, BadInput, OSError) as ex:
                raise Failed("calib_shape_mismatch", f"{rel}: {ex}") from None
            if a.dtype != np.float32 or tuple(a.shape) != spec.shape:
                raise Failed("calib_shape_mismatch", f"{rel}: {a.dtype}{list(a.shape)} ≠ float32{list(spec.shape)}")
            return a

        load(e.calib_files[0])                       # check the shape on the first file before building GPU graphs
        inputs = calib.LazyInputs(e.calib_files, load)
        key = ("calib", e.name)

        def runner(built: Any) -> Any:
            ex = self._executable(built, key)
            names = list(built.taps)
            values = [v for n in names for v in built.taps[n]]
            widths = [len(built.taps[n]) for n in names]

            def run(x: np.ndarray) -> dict[str, list[np.ndarray]]:
                outs = self._on_gpu(lambda: ex.run([x], values))
                res, at = {}, 0
                for n, w in zip(names, widths):
                    res[n] = outs[at:at + w]
                    at += w
                return res
            return ex, run

        kinds = {layer.name: layer.kind for layer in onnx2g.layers(model)}
        b1 = self._build(model, arrays, "fp32", mode="taps")
        ex, run = runner(b1)
        try:
            scales = calib.collect_scales(run, inputs, list(b1.taps))
        finally:
            self._on_gpu(ex.close)
            if self.pool is not None:
                self.pool.release(key)
        quant = calib.plan(kinds, scales)
        b2 = self._build(model, arrays, "int8", quant, mode="sqnr")
        ex, run = runner(b2)
        try:
            dbs = calib.measure_sqnr(run, inputs, list(b2.taps))
        finally:
            self._on_gpu(ex.close)
            if self.pool is not None:
                self.pool.release(key)
        quant, promoted = calib.decide(quant, dbs)
        e.promoted_layers = promoted
        return quant

    def _convert(self, e: Entry) -> None:
        t0 = time.monotonic()
        model, arrays = self._model(e)
        quant = None
        if e.precision == "int8":
            quant = self._calibrate(e, model, arrays)
            _json(e.dir / "scales.json", {"format": FORMAT, "layers": quant})
        self._finish(e, model, arrays, quant)
        files = ["source.onnx", *e.externals] + (["scales.json"] if quant is not None else [])
        _json(e.dir / "manifest.json", {"format": FORMAT, "files": {f: _sha256_file(e.dir / f) for f in files}})
        with self.lock:
            if not e.deleted:
                e.status, e.error, e.detail = "ready", None, None
        self._save(e)
        log.info("model %s ready (%s, %.1f s, %d promoted)", e.name, e.precision, time.monotonic() - t0,
                 len(e.promoted_layers))

    def _load(self, e: Entry) -> None:
        model, arrays = self._model(e)
        quant = None
        if e.precision == "int8":
            try:
                quant = json.loads((e.dir / "scales.json").read_text())["layers"]
            except (OSError, ValueError, KeyError) as ex:
                raise Failed("artifact_corrupt", f"scales.json: {ex}") from None
        self._finish(e, model, arrays, quant)
        log.info("model %s reloaded", e.name)

    def _finish(self, e: Entry, model: onnxpb.Model, arrays: Any, quant: Any) -> None:
        built = self._build(model, arrays, e.precision, quant)
        e.inputs = [s.view() for s in built.inputs]
        e.outputs = [s.view() for s in built.outputs]
        rt = self._executable(built, ("model", e.name))
        with self.lock:
            e.runtime, e.built = rt, built

    def _unload(self, e: Entry) -> None:
        """Unload on the GPU thread. Same priority as conversion, so it runs after already queued inference (higher)."""
        def unload() -> bool:
            with self.lock:
                rt, e.runtime, e.built = e.runtime, None, None
            if rt is not None:
                rt.close()
            return rt is not None
        if self._on_gpu(unload) and self.pool is not None:
            self.pool.release(("model", e.name))

    def _verify(self, e: Entry) -> list[str]:
        try:
            files = json.loads((e.dir / "manifest.json").read_text())["files"]
        except (OSError, ValueError, KeyError):
            return ["manifest.json"]
        bad = []
        for f, digest in files.items():
            try:
                if _sha256_file(e.dir / f) != digest:
                    bad.append(f)
            except OSError:
                bad.append(f)
        return bad

    def _fail(self, e: Entry, error: str, detail: str) -> None:
        log.warning("model %s failed: %s: %s", e.name, error, detail)
        with self.lock:
            e.status, e.error, e.detail = "failed", error, detail
        if not e.deleted:
            self._save(e)

    def _save(self, e: Entry) -> None:
        if e.deleted:
            return
        try:
            _json(e.dir / "model.json", e.record())
        except OSError as ex:
            log.warning("could not write state of model %s: %s", e.name, ex)

    # ---- inference -------------------------------------------------------------------------------------------------

    def ready_entry(self, name: Any) -> Entry:
        """A model ready for inference (404 if missing, 409 if not ready, 503 on reset storm)."""
        if self.storm:
            raise ApiError(503, "reset_storm", "3 resets within 10 minutes. Restart the container to clear it")
        if not isinstance(name, str):
            raise ApiError(400, "bad_request", "model must be a string")
        with self.lock:
            e = self.entries.get(name)
            if e is None:
                raise ApiError(404, "not_found", f"model {name} not found")
            if e.status != "ready" or e.runtime is None:
                raise ApiError(409, "not_ready", f"model {name}: {e.status}")
        if len(e.inputs) != 1 or len(e.outputs) != 1:
            raise ApiError(400, "bad_request", "HTTP inference supports only models with one input and one output")
        return e

    def infer_gpu(self, e: Entry, x: np.ndarray) -> tuple[np.ndarray, float]:
        """Called on the GPU thread: one run, returns (output, GPU wait time s). Reset or timeout: 503 gpu_reset."""
        rt = e.runtime
        if rt is None:
            raise ApiError(409, "not_ready", f"model {e.name} was unloaded")
        try:
            y = rt.run([x])[0]
        except rt.GraphRunError as ex:
            self._note_reset(str(ex))
            raise ApiError(503, "gpu_reset", str(ex)) from None
        return y, rt.last_run_s
