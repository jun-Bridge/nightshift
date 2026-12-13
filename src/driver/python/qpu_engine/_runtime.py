"""Connection lifecycle: control socket hello/welcome, opening the render node, watching for withdraw, reattaching.

The state itself (attached, withdrawn, forked child) lives in the C++ runtime. This module only handles the attach
procedure and reason codes. One attach at a time (_lock). C++ calls attach_quietly() on the first qpu tensor.
"""

from __future__ import annotations

import json
import os
import re
import socket
import sys
import threading
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

PROTOCOL_VERSION = 1
HELLO_TIMEOUT = 5.0
STATS_INTERVAL = 5.0
MAX_LINE = 64 * 1024

# Reasons that reattaching does not clear (the process must be restarted).
STICKY = frozenset({"driver_version_changed", "reset_storm", "forked_child", "plugin_unsupported",
                    "libc_unsupported", "memfd_exec_denied"})

PKG_ROOT = Path(__file__).resolve().parents[2]   # loaded version directory v<version>/
UNFOLD_ROOT = PKG_ROOT.parent                    # /run/qpu-engine
SOCKET = UNFOLD_ROOT / "run" / "qpu.sock"
TUNING = UNFOLD_ROOT / "run" / "tuning.json"     # written by the manager service tuner (read by qpu_engine._tuning)
CURRENT_VERSION = UNFOLD_ROOT / "current" / "VERSION"

_SIZE = re.compile(r"^\s*(\d+)\s*([kmg]?)i?b?\s*$", re.I)


def read_version(path: Path) -> str | None:
    try:
        return path.read_text().splitlines()[0].strip()
    except (OSError, IndexError):
        return None


def parse_size(text: str | None) -> int | None:
    """QPU_DEVICE_MEM value (bytes, k/m/g suffix allowed). None if empty or invalid."""
    if not text:
        return None
    m = _SIZE.match(text)
    if m is None:
        warnings.warn(f"could not parse QPU_DEVICE_MEM={text!r}, attaching without a request", stacklevel=3)
        return None
    return int(m.group(1)) * {"": 1, "k": 1 << 10, "m": 1 << 20, "g": 1 << 30}[m.group(2).lower()]


def group_hint(path: Path) -> str:
    """Permission-denied hint: how to add this process to the file's group."""
    try:
        gid = os.stat(path).st_gid
    except OSError:
        return "add the process to the render group (containers: CDI device qpu-engine.local/gpu=0; host: render group)"
    return (f"add this process to group {gid} (containers: CDI device qpu-engine.local/gpu=0 or "
            f"--group-add {gid}; host users: join that group and log in again)")


class AttachError(Exception):
    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


@dataclass
class Connection:
    sock: socket.socket
    welcome: dict[str, Any]
    pending: bytes = b""  # bytes received in the same read as welcome
    send_lock: threading.Lock = field(default_factory=threading.Lock)
    reader: threading.Thread | None = None

    def send(self, msg: dict[str, Any]) -> None:
        data = (json.dumps({"v": PROTOCOL_VERSION, **msg}) + "\n").encode()
        with self.send_lock:
            self.sock.sendall(data)


class Driver:
    """One per process. ext is the loaded plugin module (None if absent)."""

    def __init__(self, ext: ModuleType | None, version: str, reason: str | None = None,
                 detail: str = "") -> None:
        self.ext = ext
        self.version = version
        self._lock = threading.Lock()
        self._conn: Connection | None = None
        self._reason = reason
        self._detail = detail
        self._warned: set[str] = set()

    # ---- state ----

    def state(self) -> str:
        return self.ext._state() if self.ext is not None else "unsupported"

    def reason(self) -> str | None:
        if self.state() == "attached":
            return None
        if self.ext is not None:
            r = self.ext._reason()
            if r:
                return str(r)
        return self._reason or "driver_withdrawn"

    def detail(self) -> str:
        return self._detail

    def warn_once(self) -> None:
        """Report why the device is unavailable, with a hint, as a UserWarning once per reason."""
        reason = self.reason() or "driver_withdrawn"
        if reason in self._warned:
            return
        self._warned.add(reason)
        warnings.warn(f"qpu device is unavailable: {reason}: {self._detail or 'no details'}", stacklevel=3)

    def features(self) -> dict[str, Any]:
        conn = self._conn
        return dict(conn.welcome.get("features") or {}) if conn is not None else {}

    def tuning_hash(self) -> str | None:
        """SHA-256 of run/tuning.json as announced by the manager service (welcome, tuning_updated). None if absent."""
        conn = self._conn
        return conn.welcome.get("tuning_hash") if conn is not None else None

    def send_quietly(self, msg: dict[str, Any]) -> bool:
        """Send one message to the manager service if attached. False if not attached or on socket error
        (the read loop cleans up the connection)."""
        conn = self._conn
        if conn is None:
            return False
        try:
            conn.send(msg)
        except OSError:
            return False
        return True

    # ---- attach ----

    def ensure(self) -> bool:
        """True if attached. Otherwise tries to reattach and returns the result (never raises)."""
        if self.ext is None:
            return False
        st = self.state()
        if st == "attached":
            return True
        if st == "forked" or self.reason() in STICKY:
            return False
        self.attach_quietly()
        return self.state() == "attached"

    def attach_quietly(self) -> None:
        """Hook called from C++. On failure, records the reason and does not raise."""
        try:
            self.attach()
        except AttachError as e:
            self._fail(e.reason, e.detail)
        except Exception as e:  # unexpected attach failures also record a reason the user can see
            self._fail("driver_withdrawn", f"{type(e).__name__}: {e}")

    def _fail(self, reason: str, detail: str) -> None:
        self._reason, self._detail = reason, detail
        if self.ext is not None:
            self.ext._set_reason(reason, detail)

    def attach(self) -> None:
        assert self.ext is not None
        with self._lock:
            if self.state() == "attached":
                return
            current = read_version(CURRENT_VERSION)
            if current is not None and current != self.version:
                raise AttachError("driver_version_changed",
                                  f"unpacked driver {current} != this process's {self.version}; restart the process")
            node = os.environ.get("QPU_RENDER_NODE")
            if not node:
                raise AttachError("no_v3d_render_node", "QPU_RENDER_NODE is not set (is the CDI device attached?)")
            sock = self._connect()
            try:
                welcome, rest = self._handshake(sock)
                if welcome.get("driver_version") not in (None, self.version):
                    raise AttachError("driver_version_changed",
                                      f"manager driver {welcome.get('driver_version')} != {self.version}")
                try:
                    self.ext._open(node, int(welcome["mem_share"]))
                except RuntimeError as e:
                    reason, _, detail = str(e).partition(": ")
                    if reason == "render_permission_denied":
                        detail = f"{detail}. {group_hint(Path(node))}"
                    raise AttachError(reason, detail) from e
            except BaseException:
                sock.close()
                raise
            conn = Connection(sock, welcome, rest)
            conn.reader = threading.Thread(target=self._read_loop, args=(conn,), name="qpu-engine-control",
                                           daemon=True)
            self._conn = conn
            self._reason, self._detail = None, ""
            conn.reader.start()

    def _connect(self) -> socket.socket:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM | socket.SOCK_CLOEXEC)
        try:
            sock.settimeout(HELLO_TIMEOUT)
            sock.connect(str(SOCKET))
        except PermissionError as e:
            sock.close()
            raise AttachError("render_permission_denied", f"control socket {SOCKET}: {e}. {group_hint(SOCKET)}") from e
        except OSError as e:
            sock.close()
            raise AttachError("driver_withdrawn", f"control socket {SOCKET}: {e}") from e
        return sock

    def _handshake(self, sock: socket.socket) -> tuple[dict[str, Any], bytes]:
        import torch

        hello = {"v": PROTOCOL_VERSION, "type": "hello", "pid": os.getpid(), "driver_version": self.version,
                 "torch": str(torch.__version__), "python": "%d.%d.%d" % sys.version_info[:3],
                 "container": os.path.exists("/.dockerenv"),
                 "mem_request": parse_size(os.environ.get("QPU_DEVICE_MEM"))}
        try:
            sock.sendall((json.dumps(hello) + "\n").encode())
            line, rest = _read_line(sock)
        except (OSError, TimeoutError) as e:
            raise AttachError("driver_withdrawn", f"hello/welcome: {e}") from e
        if line is None:
            raise AttachError("driver_withdrawn", "manager service closed the connection without welcome")
        msg = json.loads(line)
        if msg.get("type") == "error":
            raise AttachError("driver_withdrawn", f"manager service refused: {msg.get('detail')}")
        if msg.get("type") != "welcome" or msg.get("v") != PROTOCOL_VERSION:
            raise AttachError("driver_withdrawn", f"reply is not welcome: {line[:200]!r}")
        return msg, rest

    def _read_loop(self, conn: Connection) -> None:
        """Wait for withdraw or disconnect, sending stats periodically."""
        sock = conn.sock
        sock.settimeout(STATS_INTERVAL)
        buf = conn.pending
        try:
            while True:
                while b"\n" in buf:
                    raw, buf = buf.split(b"\n", 1)
                    msg = json.loads(raw)
                    if msg.get("type") in ("withdraw", "error"):
                        raise _Withdraw
                    if msg.get("type") == "tuning_updated":
                        conn.welcome["tuning_hash"] = msg.get("tuning_hash")
                try:
                    chunk = sock.recv(4096)
                except TimeoutError:
                    conn.send(self._stats_msg())
                    continue
                if not chunk:
                    break
                buf += chunk
                if len(buf) > MAX_LINE:
                    break
        except (_Withdraw, OSError, ValueError):
            pass
        # Withdraw: close the device path first, then the socket (the manager treats the socket close as withdraw done).
        if self.ext is not None:
            self.ext._withdraw("driver_withdrawn")
        self._reason = "driver_withdrawn"
        self._detail = "driver withdrawn or connection lost; is_available() reattaches once it is unpacked again"
        sock.close()
        with self._lock:
            if self._conn is conn:
                self._conn = None

    def _stats_msg(self) -> dict[str, Any]:
        assert self.ext is not None
        _share, used, _reserved = self.ext._mem_info()
        fallback = sum(self.ext._stats()["fallback"].values())
        return {"type": "stats", "mem_used": int(used), "fallback": int(fallback)}

    def after_fork_child(self) -> None:
        """Forked child: do not use the parent's connection. Only close the socket fd (the parent is unaffected)."""
        self._lock = threading.Lock()
        conn, self._conn = self._conn, None
        if conn is not None:
            conn.sock.close()
        if self.state() == "forked":
            self._reason = "forked_child"
            self._detail = "the device cannot be used in a child forked from a process that was using it"


class _Withdraw(Exception):
    pass


def _read_line(sock: socket.socket) -> tuple[str | None, bytes]:
    """The first line and any bytes already received after it. (None, b"") if closed before a full line."""
    buf = b""
    while b"\n" not in buf:
        chunk = sock.recv(4096)
        if not chunk:
            return None, b""
        buf += chunk
        if len(buf) > MAX_LINE:
            raise OSError("welcome line exceeds 64 KiB")
    line, rest = buf.split(b"\n", 1)
    return line.decode(), rest
