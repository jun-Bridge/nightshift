"""Manager service M. Started by supervisor S with privileges dropped.

Takes S's detection result as an argument. In normal mode it opens the control socket and memory allocation, then
HTTP, and sends `ready` over the pipe; in unsupported mode it opens only HTTP and sends `unsupported:<reason code>`.
When S closes stdin, it sends withdraw to attached processes, waits up to 5 s, and exits.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from .alloc import MemoryPool
from .control import PROTOCOL_VERSION, ControlServer
from .exchange import Exchange
from .infer import InferService, temperature_c
from .models import ApiError, Registry
from .tuner import Paths, Tuner, restore

log = logging.getLogger("qpu-engine.manager")

PORT = 4377
DATA = Path("/data")
DATA_SUBDIRS = ("exchange", "models", "cache")
DATA_NOT_WRITABLE = "data_not_writable"
NO_V3D_RENDER_NODE = "no_v3d_render_node"
RUN_ROOT = Path("/run/qpu-engine")
CDI_FILE = Path("/run/cdi/qpu-engine.yaml")
CDI_DEVICE = "qpu-engine.local/gpu=0"
# Guide and client module: repository files served as is. In the image: /opt/qpu/app/{docs,client} (Dockerfile).
APP_ROOT = Path(__file__).resolve().parents[1]
GUIDE_PATHS = {"en": APP_ROOT / "docs" / "INTEGRATION.md", "ko": APP_ROOT / "docs" / "INTEGRATION.ko.md"}
CLIENT_PATH = APP_ROOT / "client" / "qpu_client.py"
COMPOSE_EXAMPLE = f"services:\n  app:\n    devices:\n      - {CDI_DEVICE}\n"
BODY_MAX = 64 << 10         # request body limit


def driver_status(reason: str | None, stopping: bool, run_root: Path = RUN_ROOT,
                  cdi_file: Path = CDI_FILE) -> str:
    """Read the unfold state from files S created, so there is no separate S → M notification path."""
    if reason is not None:
        return "unsupported"
    if stopping:
        return "folding"
    unfolded = (run_root / "current").exists()
    if unfolded and cdi_file.exists():
        return "unfolded"
    return "unfolding" if unfolded else "folded"


def plugin_combos(run_root: Path = RUN_ROOT) -> list[str]:
    """Names of the unfolded plugin combinations (`plugins/<python>-<torch>/`)."""
    d = run_root / "current/plugins"
    return sorted(p.name for p in d.iterdir() if p.is_dir()) if d.is_dir() else []


def tuning_hash(run_root: Path = RUN_ROOT) -> str | None:
    try:
        return hashlib.sha256((run_root / "run/tuning.json").read_bytes()).hexdigest()
    except FileNotFoundError:
        return None


def device_identity(run_root: Path = RUN_ROOT) -> str:
    """Second line of the unfolded VERSION (device identity: V3D version, ident, board)."""
    try:
        return (run_root / "current/VERSION").read_text().splitlines()[1]
    except (OSError, IndexError):
        return "unknown"


@dataclass
class State:
    detection: dict[str, Any]
    reason: str | None = None
    device: Any = None
    stopping: bool = False
    run_root: Path = RUN_ROOT
    cdi_file: Path = CDI_FILE
    pool: MemoryPool | None = None
    control: ControlServer | None = None
    tuner: Tuner | None = None
    registry: Registry | None = None
    infer: InferService | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def socket_path(self) -> Path:
        return self.run_root / "run/qpu.sock"

    def welcome_fields(self) -> dict[str, Any]:
        return {"features": self.detection["features"], "driver_version": self.detection["version"],
                "tuning_hash": tuning_hash(self.run_root)}

    def _driver_common(self) -> dict[str, Any]:
        return {"status": driver_status(self.reason, self.stopping, self.run_root, self.cdi_file),
                "version": self.detection["version"], "plugins": plugin_combos(self.run_root)}

    def _mem_budget(self) -> dict[str, Any]:
        budget = self.detection["budget"]
        pool = self.pool
        return {"container": budget["container_bytes"], "device": budget["device_bytes"],
                "device_granted": pool.granted if pool else 0,
                "device_free": pool.free if pool else 0}

    def healthz(self) -> dict[str, Any]:
        det = self.detection
        with self.lock:
            reset = self.device.reset_count() if self.device is not None else None
            global_reset = self.device.global_reset_count() if self.device is not None else None
        clients = len(self.control.clients) if self.control else 0
        return {
            "device": det["node"]["path"],
            "v3d_ident": det["ident"],
            "features": det["features"],
            "mem_budget": self._mem_budget(),
            "reset_count": reset,
            "global_reset_count": global_reset,
            "driver": {**self._driver_common(), "clients": clients},
            "models_loaded": self.registry.loaded() if self.registry else [],
            "warnings": det["warnings"],
        }

    def driver_info(self) -> dict[str, Any]:
        return {
            **self._driver_common(),
            "statuses": ["unfolding", "unfolded", "folding", "folded", "unsupported"],
            "cdi_device": CDI_DEVICE,
            "compose_example": COMPOSE_EXAMPLE,
            "env_sh": str(self.run_root / "env.sh"),
            "control_socket": str(self.socket_path),
            "protocol_version": PROTOCOL_VERSION,
            "mem_budget": self._mem_budget(),
            "clients": self.control.clients_view() if self.control else [],
            "tuning": self.tuner.view() if self.tuner else None,
        }

    @property
    def tuning_paths(self) -> Paths:
        return Paths(self.run_root, DATA / "cache" / "tuning")


async def json_body(request: Request) -> Any:
    """Parse the body (64 KiB limit) as JSON. 413 if too large, 400 if not JSON."""
    if int(request.headers.get("content-length") or 0) > BODY_MAX:
        raise ApiError(413, "body_too_large", f"body limit is {BODY_MAX} B")
    raw = await request.body()
    if len(raw) > BODY_MAX:
        raise ApiError(413, "body_too_large", f"body limit is {BODY_MAX} B")
    try:
        return json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        raise ApiError(400, "bad_request", "body is not JSON") from None


def build_app(state: State) -> FastAPI:
    app = FastAPI(title="qpu-engine", version=state.detection["version"])

    @app.middleware("http")
    async def unsupported_mode(request: Request, call_next: Any) -> Any:
        if state.reason is not None:
            return JSONResponse({"reason": state.reason}, status_code=503)
        return await call_next(request)

    # Kept async so the attached process list is read on the same event loop thread as the control socket.
    @app.get("/healthz")
    async def healthz() -> Any:
        if state.registry is not None and state.registry.storm:
            return JSONResponse({"reason": "reset_storm"}, status_code=503)
        return state.healthz()

    @app.get("/driver")
    async def driver() -> dict[str, Any]:
        return state.driver_info()

    @app.get("/guide")
    async def guide(lang: str = "en") -> Response:  # guide: docs/INTEGRATION.md (?lang=ko: .ko.md)
        path = GUIDE_PATHS.get(lang)
        if path is None:
            raise ApiError(400, "bad_request", "lang must be en or ko")
        return Response(path.read_bytes(), media_type="text/markdown; charset=utf-8")

    @app.get("/qpu_client.py")
    async def client_module() -> Response:  # HTTP side path client module (client/qpu_client.py, as is)
        return Response(CLIENT_PATH.read_bytes(), media_type="text/x-python; charset=utf-8")

    # HTTP side path: register, query, delete models. Registration checks read files, so they run in a thread.
    def registry() -> Registry:
        if state.registry is None:
            raise ApiError(503, "not_ready", "model registry is not ready yet")
        return state.registry

    @app.exception_handler(ApiError)
    async def api_error(_request: Request, e: ApiError) -> JSONResponse:
        return JSONResponse(e.body(), status_code=e.status)

    @app.post("/v1/models", status_code=202)
    async def register(request: Request) -> Any:
        body = await json_body(request)
        return JSONResponse(await asyncio.to_thread(registry().register, body), status_code=202)

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        return {"models": registry().list()}

    @app.get("/v1/models/{name}")
    async def model(name: str) -> dict[str, Any]:
        return registry().get(name)

    @app.delete("/v1/models/{name}", status_code=204)
    async def delete(name: str) -> Response:
        registry().delete(name)
        return Response(status_code=204)

    # Inference: wait slots on the event loop, files in a thread, GPU work on the GPU thread (manager/infer.py).
    @app.post("/v1/infer")
    async def infer(request: Request) -> dict[str, Any]:
        if state.infer is None:
            raise ApiError(503, "not_ready", "inference path is not ready yet")
        return await state.infer.handle(await json_body(request))

    @app.get("/v1/stats")
    async def stats() -> dict[str, Any]:
        with state.lock:
            global_reset = state.device.global_reset_count() if state.device is not None else None
        return {"http": state.infer.stats() if state.infer else None, "global_reset_count": global_reset,
                "tuning": state.tuner.view() if state.tuner else None, "temperature_c": temperature_c()}

    return app


def prepare(state: State) -> None:
    """Normal mode setup: /data subfolders, open the render node, memory budget. Sets state.reason on failure."""
    try:
        for name in DATA_SUBDIRS:
            (DATA / name).mkdir(mode=0o750, exist_ok=True)
        for tmp in DATA.glob("*/.qpu-*.tmp"):
            tmp.unlink()
    except OSError as e:
        log.error("%s: %s", DATA_NOT_WRITABLE, e)
        state.reason = DATA_NOT_WRITABLE
        return
    import qpu_native as qn

    try:
        state.device = qn.Device(qn.Lib(), state.detection["node"]["path"])
    except qn.QpuError as e:
        log.error("%s: %s", NO_V3D_RENDER_NODE, e)
        state.reason = NO_V3D_RENDER_NODE
        return
    state.pool = MemoryPool(state.detection["budget"]["device_bytes"])
    exchange = Exchange(DATA / "exchange")
    try:
        removed = exchange.clean_temp()             # clean up .qpu-*.tmp left by the service
        if removed:
            log.info("removed %d leftover temp files from the exchange folder", removed)
    except OSError as e:
        log.warning("could not remove all exchange folder temp files: %s", e)
    state.registry = Registry(DATA / "models", exchange, state.run_root / "current",
                              state.detection["node"]["path"], state.pool, state.detection["version"],
                              device_identity(state.run_root))
    state.infer = InferService(state.registry, exchange)
    try:
        restore(state.tuning_paths)                  # persistent tuning results into run/
    except OSError as e:
        log.warning("could not restore tuning results (running with default tiles): %s", e)


def notify(fd: int, message: str) -> None:
    os.write(fd, (message + "\n").encode())


async def fold(server: uvicorn.Server, state: State) -> None:
    """Fold step 2: withdraw attached processes, wait up to 5 s, then close HTTP."""
    state.stopping = True
    if state.tuner is not None:
        await state.tuner.close()
    if state.registry is not None:
        await asyncio.to_thread(state.registry.close)
    if state.control is not None:
        late = await state.control.withdraw_all()
        log.info("withdraw done (%d processes did not detach in time)", late)
    server.should_exit = True


def watch_supervisor(server: uvicorn.Server, state: State, tasks: set[asyncio.Task[None]]) -> None:
    """Fold when S closes stdin (stop request, or S exited)."""
    loop = asyncio.get_running_loop()
    stdin = sys.stdin.fileno()

    def on_readable() -> None:
        if not os.read(stdin, 4096):
            loop.remove_reader(stdin)
            log.info("stop request from the supervisor")
            tasks.add(loop.create_task(fold(server, state)))

    loop.add_reader(stdin, on_readable)


async def serve(state: State, fd: int) -> None:
    if state.reason is None:
        assert state.pool is not None
        state.control = ControlServer(state.socket_path, state.detection["node"]["gid"], state.pool,
                                      state.welcome_fields)
        control = state.control

        async def tuning_updated(h: str) -> None:
            await control.broadcast("tuning_updated", tuning_hash=h)

        state.tuner = Tuner(state.tuning_paths, state.detection["node"]["path"], state.pool, tuning_updated,
                            lambda: len(control.clients))
        control.on_tuning_request = state.tuner.submit
        await state.control.start()
        state.tuner.start()
        if state.registry is not None:
            await asyncio.to_thread(state.registry.start)      # restore and reload remaining models (async)
    config = uvicorn.Config(build_app(state), host="0.0.0.0", port=PORT, log_level="info", access_log=False)
    server = uvicorn.Server(config)
    tasks: set[asyncio.Task[None]] = set()
    watch_supervisor(server, state, tasks)
    task = asyncio.create_task(server.serve())
    while not server.started:
        if task.done():
            await task
            raise RuntimeError("HTTP server failed to start")
        await asyncio.sleep(0.05)
    notify(fd, "ready" if state.reason is None else f"unsupported:{state.reason}")
    await task


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(prog="manager")
    parser.add_argument("--detection", required=True)
    args = parser.parse_args()
    fd = int(os.environ["QPU_SUPERVISOR_FD"])
    state = State(json.loads(args.detection))
    state.reason = state.detection.get("reason")
    if state.reason is None:
        prepare(state)
    log.info("manager service started: uid=%d groups=%s state=%s", os.getuid(), os.getgroups(),
             state.reason or "normal")
    try:
        asyncio.run(serve(state, fd))
    finally:
        if state.device is not None:
            state.device.close()
    return 0
