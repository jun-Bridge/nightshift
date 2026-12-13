"""Control socket. Line-delimited JSON, protocol version `v` in every message.

Driver → manager: hello (first message, once), tuning_request, stats.
Manager → driver: welcome, tuning_updated, withdraw, error (the connection is closed after sending).
When a connection drops, that process's share is reclaimed. The peer is untrusted: on a malformed message, send an
error and disconnect.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import socket
import struct
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .alloc import MemoryPool

log = logging.getLogger("qpu-engine.manager")

PROTOCOL_VERSION = 1
MAX_LINE = 64 * 1024
MAX_CLIENTS = 64
HELLO_TIMEOUT_S = 5.0
WITHDRAW_TIMEOUT_S = 5.0
MAX_STR = 128
MAX_SHAPE = 8


class ProtocolError(Exception):
    """The peer broke the contract. The text goes into the detail of the error message."""


def _int(msg: dict[str, Any], name: str, *, nullable: bool = False) -> int | None:
    v = msg.get(name)
    if v is None and nullable:
        return None
    if type(v) is not int or v < 0:  # bool is a subtype of int, so check type exactly
        raise ProtocolError(f"{name}: must be an integer >= 0")
    return v


def _str(msg: dict[str, Any], name: str) -> str:
    v = msg.get(name)
    if not isinstance(v, str) or not v or len(v) > MAX_STR:
        raise ProtocolError(f"{name}: must be a string of 1 to {MAX_STR} characters")
    return v


def parse(line: bytes) -> dict[str, Any]:
    """Validate one line and return a dict with only the needed fields. Unknown fields are dropped (forward compat)."""
    try:
        msg = json.loads(line)
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ProtocolError(f"not JSON: {e}") from None
    if not isinstance(msg, dict):
        raise ProtocolError("not an object")
    if msg.get("v") != PROTOCOL_VERSION:
        raise ProtocolError(f"protocol version is not {PROTOCOL_VERSION}: {msg.get('v')!r}")
    kind = msg.get("type")
    if kind == "hello":
        container = msg.get("container")
        if not isinstance(container, bool):
            raise ProtocolError("container: must be a boolean")
        return {
            "type": kind, "pid": _int(msg, "pid"), "driver_version": _str(msg, "driver_version"),
            "torch": _str(msg, "torch"), "python": _str(msg, "python"), "container": container,
            "mem_request": _int(msg, "mem_request", nullable=True),
        }
    if kind == "stats":
        return {"type": kind, "mem_used": _int(msg, "mem_used"), "fallback": _int(msg, "fallback")}
    if kind == "tuning_request":
        shape = msg.get("shape")
        if (not isinstance(shape, list) or not 0 < len(shape) <= MAX_SHAPE
                or any(type(d) is not int or d <= 0 for d in shape)):
            raise ProtocolError(f"shape: must be 1 to {MAX_SHAPE} positive integers")
        return {"type": kind, "kernel": _str(msg, "kernel"), "shape": shape, "dtype": _str(msg, "dtype")}
    raise ProtocolError(f"unknown message: {kind!r}")


def encode(kind: str, **fields: Any) -> bytes:
    return (json.dumps({"v": PROTOCOL_VERSION, "type": kind, **fields}, separators=(",", ":")) + "\n").encode()


@dataclass
class Client:
    client_id: int
    pid: int
    uid: int
    container: bool
    driver_version: str
    torch: str
    python: str
    mem_share: int
    writer: asyncio.StreamWriter = field(repr=False)
    mem_used: int = 0
    fallback: int = 0
    connected_at: float = field(default_factory=time.time)

    def view(self) -> dict[str, Any]:
        return {
            "client_id": self.client_id, "pid": self.pid, "uid": self.uid, "container": self.container,
            "driver_version": self.driver_version, "torch": self.torch, "python": self.python,
            "mem_share": self.mem_share, "mem_used": self.mem_used, "fallback": self.fallback,
            "connected_at": round(self.connected_at, 3),
        }


def _peer_uid(writer: asyncio.StreamWriter) -> int:
    sock = writer.get_extra_info("socket")
    _pid, uid, _gid = struct.unpack("3i", sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED,
                                                          struct.calcsize("3i")))
    return uid


class ControlServer:
    """`welcome_fields()` returns the capability table, driver version, and tuning hash to put in welcome."""

    def __init__(self, path: Path, group: int | None, pool: MemoryPool,
                 welcome_fields: Callable[[], dict[str, Any]],
                 hello_timeout: float = HELLO_TIMEOUT_S, max_clients: int = MAX_CLIENTS,
                 on_tuning_request: Callable[[str, list[int], str], object] | None = None) -> None:
        self.path = path
        self.group = group
        self.pool = pool
        self.welcome_fields = welcome_fields
        self.hello_timeout = hello_timeout
        self.max_clients = max_clients
        self.clients: dict[int, Client] = {}
        self.tuning_requests = 0
        self.on_tuning_request = on_tuning_request   # submit of the tuner (manager/tuner.py)
        self.closing = False
        self._next_id = 1
        self._server: asyncio.Server | None = None
        self._tasks: set[asyncio.Task[None]] = set()
        self._empty = asyncio.Event()
        self._empty.set()

    async def start(self) -> None:
        """Open under a temp name, set mode (0660) and group, then rename into place. Nobody can connect before that."""
        tmp = self.path.with_name(f".{self.path.name}.tmp")
        for p in (tmp, self.path):
            if p.exists() or p.is_symlink():
                p.unlink()
        old = os.umask(0o177)
        try:
            self._server = await asyncio.start_unix_server(self._handle, path=str(tmp), limit=MAX_LINE)
        finally:
            os.umask(old)
        os.chmod(tmp, 0o660)
        if self.group is not None:
            os.chown(tmp, -1, self.group)
        os.replace(tmp, self.path)
        log.info("control socket: %s (group %s, 0660)", self.path, self.group)

    def clients_view(self) -> list[dict[str, Any]]:
        return [c.view() for c in self.clients.values()]

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        assert task is not None
        self._tasks.add(task)
        client: Client | None = None
        try:
            try:
                line = await asyncio.wait_for(reader.readline(), self.hello_timeout)
            except TimeoutError:
                raise ProtocolError(f"no hello within {self.hello_timeout:.0f} s") from None
            if not line:
                return
            msg = parse(line)
            if msg["type"] != "hello":
                raise ProtocolError("first message must be hello")
            if self.closing:
                raise ProtocolError("manager service is folding")
            if len(self.clients) >= self.max_clients:
                raise ProtocolError(f"client limit reached ({self.max_clients} attached processes)")
            client = self._register(msg, writer)
            writer.write(encode("welcome", client_id=client.client_id, mem_share=client.mem_share,
                                **self.welcome_fields()))
            await writer.drain()
            while line := await reader.readline():
                msg = parse(line)
                if msg["type"] == "hello":
                    raise ProtocolError("hello may be sent only once")
                if msg["type"] == "stats":
                    client.mem_used, client.fallback = msg["mem_used"], msg["fallback"]
                elif msg["type"] == "tuning_request":
                    self.tuning_requests += 1
                    if self.on_tuning_request is not None:
                        self.on_tuning_request(msg["kernel"], msg["shape"], msg["dtype"])
        except ProtocolError as e:
            log.warning("control socket contract violation (client %s): %s", client.client_id if client else "-", e)
            await self._send_quietly(writer, encode("error", detail=str(e)))
        except ValueError as e:  # StreamReader limit (MAX_LINE) exceeded
            log.warning("control socket: line too long: %s", e)
            await self._send_quietly(writer, encode("error", detail=f"line exceeds {MAX_LINE} B"))
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            if client is not None:
                self._unregister(client)
            writer.close()
            self._tasks.discard(task)

    def _register(self, msg: dict[str, Any], writer: asyncio.StreamWriter) -> Client:
        uid = _peer_uid(writer)  # do whatever can fail before granting a share
        cid = self._next_id
        self._next_id += 1
        share = self.pool.grant(cid, msg["mem_request"])
        client = Client(cid, msg["pid"], uid, msg["container"], msg["driver_version"],
                        msg["torch"], msg["python"], share, writer)
        self.clients[cid] = client
        self._empty.clear()
        log.info("attached: client %d pid %d uid %d share %d B (budget left %d B)", cid, client.pid, client.uid,
                 share, self.pool.free)
        return client

    def _unregister(self, client: Client) -> None:
        self.clients.pop(client.client_id, None)
        self.pool.release(client.client_id)
        if not self.clients:
            self._empty.set()
        log.info("detached: client %d, share reclaimed (budget left %d B)", client.client_id, self.pool.free)

    async def broadcast(self, kind: str, **fields: Any) -> None:
        """Send one message (tuning_updated etc.) to all drivers. Failed connections are cleaned up by their handler."""
        data = encode(kind, **fields)
        for c in list(self.clients.values()):
            await self._send_quietly(c.writer, data)

    @staticmethod
    async def _send_quietly(writer: asyncio.StreamWriter, data: bytes) -> None:
        try:
            writer.write(data)
            await asyncio.wait_for(writer.drain(), 1.0)
        except (ConnectionError, TimeoutError):
            pass

    async def withdraw_all(self, timeout: float = WITHDRAW_TIMEOUT_S) -> int:
        """Fold step 2: refuse new connections, send withdraw to all, wait up to timeout, then cut the rest.
        Returns the number of processes that did not detach in time."""
        self.closing = True
        if self._server is not None:
            self._server.close()
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass
        for c in list(self.clients.values()):
            await self._send_quietly(c.writer, encode("withdraw"))
        try:
            await asyncio.wait_for(self._empty.wait(), timeout)
            late = 0
        except TimeoutError:
            late = len(self.clients)
            log.warning("cutting off processes that did not detach within %.0f s of withdraw: %d", timeout, late)
            for c in list(self.clients.values()):
                c.writer.transport.abort()
        if self._tasks:
            await asyncio.wait(set(self._tasks), timeout=1.0)
        return late
