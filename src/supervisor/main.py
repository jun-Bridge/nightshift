"""Supervisor process S (root). Detection → unsupported check → start manager M with dropped privileges → relay signals.

Handles startup and shutdown (fold). File operations live in unfold.py.
S opens no network sockets and only receives `ready` and `unsupported:<reason code>` over the pipe from M.
From S to M, closing M's stdin (EOF) is the only stop request. The container has no CAP_KILL, so S, though root,
cannot signal M running under another uid. If S exits first, M sees the same EOF and exits;
if M does not exit in time, S exits and the kernel cleans up the rest of the PID namespace.
"""

from __future__ import annotations

import json
import logging
import os
import re
import selectors
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

from . import reasons
from .unfold import (
    CDI_FILE, DRIVER_SRC, RUN_ROOT, Target, cdi_spec, cleanup, fold, remove_cdi, unfold, write_cdi,
)
from .detect import (
    NOBODY, Detection, Unsupported, User, board_warning, compute_budget,
    features_from_native, find_render_node, read_board, resolve_user,
)

log = logging.getLogger("qpu-engine.supervisor")

VERSION_FILE = Path("/opt/qpu/VERSION")
STOP_TIMEOUT_S = 8.0
_MESSAGE = re.compile(r"ready|unsupported:([a-z_]+)")


@dataclass(frozen=True)
class Roots:
    sys: Path = Path("/sys")
    dev: Path = Path("/dev")
    proc: Path = Path("/proc")
    cgroup: Path = Path("/sys/fs/cgroup")
    data: Path = Path("/data")


def _native_features(node_path: str) -> tuple[dict[str, int], dict[str, object]] | Unsupported:
    """Open the render node, read the V3D ident and feature table, then close it."""
    import qpu_native as qn

    try:
        with qn.Device(qn.Lib(), node_path) as dev:
            f = dev.features().as_dict()
    except qn.QpuError as e:
        code = {
            qn.QE_ERR_UNSUPPORTED_GPU: reasons.UNSUPPORTED_GPU,
            qn.QE_ERR_NO_CSD: reasons.KERNEL_TOO_OLD,
        }.get(e.status, reasons.NO_V3D_RENDER_NODE)
        return Unsupported(code, str(e))
    ident = {
        "ident0": int(f["ident0"]), "ident1": int(f["ident1"]),  # type: ignore[call-overload]
        "major": int(f["ver_major"]), "minor": int(f["ver_minor"]),  # type: ignore[call-overload]
    }
    return ident, features_from_native(f)


def detect_all(env: Mapping[str, str], roots: Roots, version: str,
               native: object = _native_features) -> Detection:
    """Startup detection. Stops at the first unsupported condition and records the reason."""
    det = Detection(version=version)

    def stop(u: Unsupported) -> Detection:
        det.reason, det.reason_detail = u.reason, u.detail
        log.error("unsupported mode: %s (%s)", u.reason, u.detail)
        return det

    node = find_render_node(roots.sys, roots.dev)
    if isinstance(node, Unsupported):
        return stop(node)
    det.node = node

    det.board = read_board(roots.proc)
    if (w := board_warning(det.board)) is not None:
        det.warn(*w)

    try:
        user = resolve_user(env, roots.data, det.warn)
    except ValueError as e:
        log.error("%s. Ignoring QPU_UID/QPU_GID and using the /data owner", e)
        user = resolve_user({}, roots.data, det.warn)
    if isinstance(user, Unsupported):
        return stop(user)
    det.user = user

    got = native(node.path)  # type: ignore[operator]
    if isinstance(got, Unsupported):
        return stop(got)
    det.ident, det.features = got
    if not det.features["csd"]:
        return stop(Unsupported(reasons.KERNEL_TOO_OLD, "no SUPPORTS_CSD"))

    det.budget = compute_budget(roots.cgroup, roots.proc, det.warn)
    return det


def detection_json(det: Detection) -> str:
    return json.dumps(asdict(det), ensure_ascii=False)


def manager_identity(det: Detection) -> tuple[User, list[int]]:
    """uid, gid and supplementary groups for M. No render group in unsupported mode; nobody if no user was resolved."""
    user = det.user or User(NOBODY, NOBODY)
    groups = [det.node.gid] if det.reason is None and det.node is not None else []
    return user, groups


def spawn_manager(det: Detection, write_fd: int) -> subprocess.Popen[bytes]:
    user, groups = manager_identity(det)
    env = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
        "QPU_SUPERVISOR_FD": str(write_fd),
    }
    log.info("starting manager service: uid=%d gid=%d groups=%s", user.uid, user.gid, groups)
    return subprocess.Popen(
        [sys.executable, "-m", "manager", "--detection", detection_json(det)],
        user=user.uid, group=user.gid, extra_groups=groups, umask=0o027,
        pass_fds=(write_fd,), env=env, close_fds=True, stdin=subprocess.PIPE,
    )


def parse_message(line: str) -> tuple[str, str | None] | None:
    """M → S message. None unless it is one of the two defined forms."""
    m = _MESSAGE.fullmatch(line.strip())
    if m is None:
        return None
    if m.group(1) is None:
        return "ready", None
    if m.group(1) not in reasons.MANAGER_REASONS:
        return None
    return "unsupported", m.group(1)


@dataclass
class Hooks:
    """Actions called by supervise. Defaults do nothing."""

    on_ready: Callable[[], None] = lambda: None
    on_unsupported: Callable[[str], None] = lambda _reason: None
    before_stop: Callable[[], None] = lambda: None


def supervise(child: subprocess.Popen[bytes], read_fd: int, hooks: Hooks | None = None) -> int:
    """Receive M's messages; on SIGTERM or SIGINT, run before_stop, then close M's stdin to request a stop."""
    hooks = hooks or Hooks()
    sel = selectors.DefaultSelector()
    wake_r, wake_w = os.pipe()
    os.set_blocking(wake_w, False)
    stopping = False
    ready_seen = False

    def on_signal(signum: int, _frame: object) -> None:
        try:
            os.write(wake_w, bytes([signum]))
        except BlockingIOError:
            pass

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    sel.register(read_fd, selectors.EVENT_READ, "manager")
    sel.register(wake_r, selectors.EVENT_READ, "signal")
    buf = b""
    deadline: float | None = None
    try:
        while True:
            if child.poll() is not None:
                break
            if deadline is not None and time.monotonic() > deadline:
                log.error("manager service did not exit within %.0f s. Supervisor exits first",
                          STOP_TIMEOUT_S)
                return 1
            for key, _ in sel.select(timeout=0.5):
                if key.data == "signal":
                    os.read(wake_r, 64)
                    if not stopping:
                        stopping = True
                        log.info("stop signal: starting fold")
                        hooks.before_stop()
                        if child.stdin is not None:
                            child.stdin.close()
                        deadline = time.monotonic() + STOP_TIMEOUT_S
                    continue
                chunk = os.read(read_fd, 4096)
                if not chunk:
                    sel.unregister(read_fd)
                    continue
                buf += chunk
                while b"\n" in buf:
                    raw, buf = buf.split(b"\n", 1)
                    msg = parse_message(raw.decode(errors="replace"))
                    if msg is None:
                        log.error("dropping unknown message from manager service: %r", raw[:80])
                    elif stopping:
                        log.info("folding, ignoring manager service message: %s", msg[0])
                    elif msg[0] == "ready" and not ready_seen:
                        ready_seen = True
                        log.info("manager service ready")
                        hooks.on_ready()
                    elif msg[0] == "unsupported":
                        log.error("manager service stayed in unsupported mode: %s", msg[1])
                        hooks.on_unsupported(msg[1] or "")
    finally:
        sel.close()
        os.close(wake_r)
        os.close(wake_w)
    code = child.returncode
    if stopping:
        log.info("manager service exited (code %s)", code)
        return 0
    log.error("manager service exited unexpectedly (code %s)", code)
    return 1


def make_target(det: Detection) -> Target:
    assert det.node is not None and det.user is not None and det.ident is not None
    rdev = os.stat(det.node.path).st_rdev
    board = det.board.model if det.board is not None else None
    identity = (f"v3d {det.ident['major']}.{det.ident['minor']} ident0=0x{det.ident['ident0']:08x} "
                f"ident1=0x{det.ident['ident1']:08x} board={board}")
    return Target(det.version, identity, det.node.path, os.major(rdev), os.minor(rdev),
                  det.node.gid, det.user.uid)


@dataclass(frozen=True)
class Paths:
    run_root: Path = RUN_ROOT
    cdi_file: Path = CDI_FILE
    driver_src: Path = DRIVER_SRC


Spawn = Callable[[Detection, int], "subprocess.Popen[bytes]"]


def run(det: Detection, paths: Paths, spawn: Spawn = spawn_manager) -> int:
    """Flow after detection: unfold → start M → CDI on ready → on stop, remove CDI first and stop M → clear unfold."""
    target: Target | None = None
    if det.reason is None:
        try:
            target = make_target(det)
            cdi_spec(target)  # check CDI content limits before unfolding
            unfold(paths.driver_src, paths.run_root, target)
        except (OSError, ValueError) as e:
            log.error("unfold failed: %s", e)
            cleanup(paths.run_root, paths.cdi_file)
            return 1

    def on_ready() -> None:
        if target is not None:
            write_cdi(paths.cdi_file, target)

    def on_unsupported(_reason: str) -> None:
        fold(paths.run_root, paths.cdi_file)

    read_fd, write_fd = os.pipe()
    try:
        child = spawn(det, write_fd)
    finally:
        os.close(write_fd)
    try:
        return supervise(child, read_fd,
                         Hooks(on_ready, on_unsupported, lambda: remove_cdi(paths.cdi_file)))
    finally:
        os.close(read_fd)
        fold(paths.run_root, paths.cdi_file)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    if os.geteuid() != 0:
        log.error("supervisor must run as root (to drop privileges)")
        return 1
    version = VERSION_FILE.read_text().strip() if VERSION_FILE.exists() else "0+unknown"
    paths = Paths()
    cleanup(paths.run_root, paths.cdi_file)
    det = detect_all(os.environ, Roots(), version)
    log.info("detection result: %s", detection_json(det))
    return run(det, paths)
