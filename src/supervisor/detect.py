"""Startup detection for the supervisor process.

All file system paths are passed in as arguments.
Each step returns Unsupported when unsupported, and records recoverable problems as warnings.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from . import reasons

log = logging.getLogger("qpu-engine.supervisor")

DEFAULT_UID = 1000
DEFAULT_GID = 1000
NOBODY = 65534
MIB = 1 << 20
GIB = 1 << 30
SUPPORTED_BOARD_PREFIX = "Raspberry Pi 4 Model B"
# cgroup v1 reports "unlimited" as a very large page-aligned number.
CGROUP_V1_UNLIMITED = 1 << 60


@dataclass(frozen=True)
class Unsupported:
    reason: str
    detail: str


@dataclass(frozen=True)
class RenderNode:
    path: str
    gid: int
    sysfs_name: str


@dataclass(frozen=True)
class Board:
    model: str | None
    source: str | None


@dataclass(frozen=True)
class User:
    uid: int
    gid: int


@dataclass(frozen=True)
class Budget:
    container_bytes: int
    container_source: str
    device_bytes: int
    mem_available_bytes: int


@dataclass
class Detection:
    """Detection result S passes to M as an argument. reason is set when unsupported."""

    version: str
    reason: str | None = None
    reason_detail: str | None = None
    node: RenderNode | None = None
    board: Board | None = None
    user: User | None = None
    ident: dict[str, int] | None = None
    features: dict[str, object] | None = None
    budget: Budget | None = None
    warnings: list[str] = field(default_factory=list)

    def warn(self, code: str, detail: str) -> None:
        if code not in self.warnings:
            self.warnings.append(code)
        log.warning("%s: %s", code, detail)


def find_render_node(sys_root: Path, dev_root: Path) -> RenderNode | Unsupported:
    """Find a renderD node whose driver is v3d in sysfs, and read the gid of the device file in the container.

    Whether the device file really is v3d is checked by qe_open (DRM_IOCTL_VERSION, ident) in the next step."""
    drm = sys_root / "class/drm"
    candidates = sorted(drm.glob("renderD*")) if drm.is_dir() else []
    for entry in candidates:
        driver = entry / "device/driver"
        try:
            name = Path(os.readlink(driver)).name
        except OSError:
            continue
        if name != "v3d":
            continue
        dev_path = dev_root / "dri" / entry.name
        try:
            st = dev_path.stat()
        except FileNotFoundError:
            return Unsupported(
                reasons.NO_V3D_RENDER_NODE,
                f"sysfs has {entry.name} (v3d) but {dev_path} is missing (/dev/dri not passed through)",
            )
        return RenderNode(str(dev_path), st.st_gid, entry.name)
    return Unsupported(reasons.NO_V3D_RENDER_NODE, f"no renderD node with driver v3d in {drm}")


def read_board(proc_root: Path) -> Board:
    """Board name. If device-tree is hidden, uses the Model line of /proc/cpuinfo."""
    dt = proc_root / "device-tree/model"
    try:
        return Board(dt.read_text(errors="replace").rstrip("\x00\n"), str(dt))
    except OSError:
        pass
    cpuinfo = proc_root / "cpuinfo"
    try:
        for line in cpuinfo.read_text(errors="replace").splitlines():
            if line.startswith("Model") and ":" in line:
                return Board(line.split(":", 1)[1].strip(), str(cpuinfo))
    except OSError:
        pass
    return Board(None, None)


def board_warning(board: Board) -> tuple[str, str] | None:
    if board.model is None:
        return reasons.BOARD_UNKNOWN, "could not read the board name"
    if not board.model.startswith(SUPPORTED_BOARD_PREFIX):
        return reasons.UNVERIFIED_BOARD, f"unverified board: {board.model}"
    return None


def _env_id(env: Mapping[str, str], name: str) -> int | None:
    raw = env.get(name, "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{name}={raw!r} is not a number") from None
    if value < 0:
        raise ValueError(f"{name}={raw!r} is negative")
    return value


def resolve_user(
    env: Mapping[str, str],
    data: Path,
    warn: Callable[[str, str], None],
    chown: Callable[[Path, int, int], None] = lambda p, u, g: os.chown(p, u, g),
) -> User | Unsupported:
    """uid and gid for the manager service. QPU_UID/QPU_GID → /data owner → 1000:1000 (if /data is empty and
    root-owned)."""
    uid = _env_id(env, "QPU_UID")
    gid = _env_id(env, "QPU_GID")
    if uid == 0:
        return Unsupported(reasons.ROOT_NOT_ALLOWED, "QPU_UID=0")
    if uid is not None:
        return User(uid, gid if gid is not None else uid)

    st = data.stat()
    if st.st_uid != 0:
        return User(st.st_uid, gid if gid is not None else st.st_gid)
    if any(data.iterdir()):
        return Unsupported(reasons.DATA_NOT_WRITABLE, f"{data} is owned by root and not empty")
    target_gid = gid if gid is not None else DEFAULT_GID
    chown(data, DEFAULT_UID, target_gid)
    warn(reasons.DATA_OWNER_ROOT, f"changed empty root-owned {data} to {DEFAULT_UID}:{target_gid}")
    return User(DEFAULT_UID, target_gid)


def _with_reset_detection(features: dict[str, object]) -> dict[str, object]:
    """Add the reset detection method (context or global counter, else WAIT_BO timeout) to the feature table."""
    out = dict(features)
    out["reset_detection"] = (
        "context" if out["context_reset_counter"]
        else "global" if out["global_reset_counter"]
        else "wait_timeout"
    )
    return out


def features_from_native(f: Mapping[str, object]) -> dict[str, object]:
    """libqpu feature table → feature table reported in /healthz and welcome."""
    return _with_reset_detection({
        "csd": bool(f["supports_csd"]),
        "perfmon": bool(f["supports_perfmon"]),
        "cpu_queue": bool(f["supports_cpu_queue"]),
        "multisync_ext": bool(f["supports_multisync_ext"]),
        "context_reset_counter": bool(f["has_context_reset_counter"]),
        "global_reset_counter": bool(f["has_global_reset_counter"]),
        "max_perf_counters": int(f["max_perf_counters"]),  # type: ignore[call-overload]
        "qpu_count": int(f["qpu_count"]),  # type: ignore[call-overload]
    })


def _read_int(path: Path) -> int | None:
    try:
        text = path.read_text().strip()
    except OSError:
        return None
    if text == "max":
        return None
    return int(text)


def mem_available(proc_root: Path) -> int:
    for line in (proc_root / "meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise ValueError("no MemAvailable in /proc/meminfo")


def compute_budget(cgroup_root: Path, proc_root: Path, warn: Callable[[str, str], None]) -> Budget:
    """Manager container budget (cgroup v2 → v1 → the smaller of MemAvailable/2 and 512 MiB) and device budget."""
    available = mem_available(proc_root)
    limit = _read_int(cgroup_root / "memory.max")
    source = "cgroup v2 memory.max"
    if limit is None:
        limit = _read_int(cgroup_root / "memory/memory.limit_in_bytes")
        source = "cgroup v1 memory.limit_in_bytes"
        if limit is not None and limit >= CGROUP_V1_UNLIMITED:
            limit = None
    if limit is None:
        limit = min(available // 2, 512 * MIB)
        source = "MemAvailable/2, capped at 512 MiB"
        warn(reasons.NO_MEMORY_LIMIT, "container has no memory limit")
    return Budget(limit, source, min(available // 2, 3 * GIB), available)
