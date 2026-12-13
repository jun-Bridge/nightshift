"""libqpu ctypes bindings (shared by supervisor and manager). Struct layouts must match libqpu/include/qpu.h."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

QE_OK = 0
QE_ERR_NO_NODE = -1
QE_ERR_PERM = -2
QE_ERR_NOT_V3D = -3
QE_ERR_UNSUPPORTED_GPU = -4
QE_ERR_NO_CSD = -5
QE_ERR_TIMEOUT = -8
QE_ERR_UNSUPPORTED = -10
QE_CSD_THREADING = 1 << 0
QE_CSD_SINGLE_SEG = 1 << 1
QE_CSD_PROPAGATE_NANS = 1 << 2


# libqpu location in the production image.
DEFAULT_LIB = "/opt/qpu/lib/libqpu.so"


class Features(ctypes.Structure):
    _fields_ = [
        ("ident0", ctypes.c_uint32), ("ident1", ctypes.c_uint32),
        ("ver_major", ctypes.c_uint32), ("ver_minor", ctypes.c_uint32),
        ("slices", ctypes.c_uint32), ("qpus_per_slice", ctypes.c_uint32),
        ("qpu_count", ctypes.c_uint32),
        ("supports_csd", ctypes.c_bool), ("supports_perfmon", ctypes.c_bool),
        ("supports_cpu_queue", ctypes.c_bool), ("supports_multisync_ext", ctypes.c_bool),
        ("has_context_reset_counter", ctypes.c_bool), ("has_global_reset_counter", ctypes.c_bool),
        ("max_perf_counters", ctypes.c_uint32),
    ]

    def as_dict(self) -> dict[str, int | bool]:
        return {name: getattr(self, name) for name, _ in self._fields_}


class Bo(ctypes.Structure):
    _fields_ = [
        ("handle", ctypes.c_uint32), ("gpu_addr", ctypes.c_uint32),
        ("size", ctypes.c_uint32), ("cpu_ptr", ctypes.c_void_p),
    ]


class CsdJob(ctypes.Structure):
    _fields_ = [
        ("wg_count", ctypes.c_uint32 * 3), ("wg_size", ctypes.c_uint32),
        ("wgs_per_sg", ctypes.c_uint32), ("shader_addr", ctypes.c_uint32),
        ("uniforms_addr", ctypes.c_uint32), ("flags", ctypes.c_uint32),
        ("bo_handles", ctypes.POINTER(ctypes.c_uint32)), ("bo_count", ctypes.c_uint32),
        ("perfmon_id", ctypes.c_uint32),
    ]


class QpuError(RuntimeError):
    def __init__(self, lib: "Lib", what: str, status: int) -> None:
        detail = lib.c.qe_strerror(status).decode()
        super().__init__(f"{what}: {status} ({detail}, errno {lib.c.qe_errno()})")
        self.status = status


class Lib:
    def __init__(self, path: str | None = None) -> None:
        self.c = ctypes.CDLL(path or DEFAULT_LIB)
        c = self.c
        c.qe_open.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
        c.qe_close.argtypes = [ctypes.c_void_p]
        c.qe_close.restype = None
        c.qe_get_features.argtypes = [ctypes.c_void_p]
        c.qe_get_features.restype = ctypes.POINTER(Features)
        c.qe_bo_alloc.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(Bo)]
        c.qe_bo_free.argtypes = [ctypes.c_void_p, ctypes.POINTER(Bo)]
        c.qe_bo_wait.argtypes = [ctypes.c_void_p, ctypes.POINTER(Bo), ctypes.c_uint64]
        c.qe_reset_count.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
        c.qe_global_reset_count.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
        c.qe_submit_csd.argtypes = [ctypes.c_void_p, ctypes.POINTER(CsdJob)]
        c.qe_wait_idle.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        c.qe_strerror.argtypes = [ctypes.c_int]
        c.qe_strerror.restype = ctypes.c_char_p
        c.qe_errno.argtypes = []
        c.qe_joblist_create.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        c.qe_joblist_destroy.argtypes = [ctypes.c_void_p]
        c.qe_joblist_destroy.restype = None
        c.qe_joblist_add.argtypes = [ctypes.c_void_p, ctypes.POINTER(CsdJob)]
        c.qe_joblist_count.argtypes = [ctypes.c_void_p]
        c.qe_joblist_count.restype = ctypes.c_uint32
        c.qe_joblist_submit.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
                                        ctypes.POINTER(ctypes.c_uint32)]

    def check(self, what: str, status: int) -> None:
        if status != QE_OK:
            raise QpuError(self, what, status)


class Device:
    """One open render node. Used in a with statement, it frees all buffers and closes the fd."""

    def __init__(self, lib: Lib, node: str) -> None:
        self.lib = lib
        self.handle = ctypes.c_void_p()
        lib.check(f"qe_open({node})", lib.c.qe_open(node.encode(), ctypes.byref(self.handle)))
        self.bos: list[Bo] = []

    def __enter__(self) -> "Device":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        for bo in self.bos:
            if bo.cpu_ptr:
                self.lib.c.qe_bo_free(self.handle, ctypes.byref(bo))
        self.bos.clear()
        if self.handle:
            self.lib.c.qe_close(self.handle)
            self.handle = ctypes.c_void_p()

    def features(self) -> Features:
        return self.lib.c.qe_get_features(self.handle).contents

    def reset_count(self) -> int:
        out = ctypes.c_uint64()
        self.lib.check("qe_reset_count", self.lib.c.qe_reset_count(self.handle, ctypes.byref(out)))
        return out.value

    def global_reset_count(self) -> int | None:
        """Global reset count. None if there is no counter."""
        out = ctypes.c_uint64()
        status = self.lib.c.qe_global_reset_count(self.handle, ctypes.byref(out))
        if status == QE_ERR_UNSUPPORTED:
            return None
        self.lib.check("qe_global_reset_count", status)
        return out.value

    def alloc(self, size: int) -> Bo:
        bo = Bo()
        self.lib.check(f"qe_bo_alloc({size})", self.lib.c.qe_bo_alloc(self.handle, size, ctypes.byref(bo)))
        self.bos.append(bo)
        return bo

    def free(self, bo: Bo) -> None:
        self.lib.check("qe_bo_free", self.lib.c.qe_bo_free(self.handle, ctypes.byref(bo)))
        self.bos.remove(bo)

    def wait(self, bo: Bo, timeout_ns: int) -> int:
        return self.lib.c.qe_bo_wait(self.handle, ctypes.byref(bo), timeout_ns)

    def submit_csd(self, job: CsdJob) -> None:
        self.lib.check("qe_submit_csd", self.lib.c.qe_submit_csd(self.handle, ctypes.byref(job)))

    def wait_idle(self, timeout_ns: int) -> int:
        """Wait until all submitted jobs finish. Returns the status code as is (QE_ERR_TIMEOUT etc.)."""
        return self.lib.c.qe_wait_idle(self.handle, timeout_ns)

    def submit_list(self, jl: "JobList", first: int = 0, count: int | None = None) -> None:
        """Submit count jobs (default: to the end) from the job list starting at first, without waiting in between."""
        n = len(jl) - first if count is None else count
        done = ctypes.c_uint32()
        status = self.lib.c.qe_joblist_submit(self.handle, jl.handle, first, n, ctypes.byref(done))
        self.lib.check(f"qe_joblist_submit({first}+{done.value}/{n})", status)


class JobList:
    """Recorded job list (libqpu qe_joblist). Each job's CSD setup and BO handles are copied to the C side."""

    def __init__(self, lib: Lib) -> None:
        self.lib = lib
        h = ctypes.c_void_p()
        lib.check("qe_joblist_create", lib.c.qe_joblist_create(ctypes.byref(h)))
        self.handle: int | None = h.value

    def add(self, job: CsdJob) -> None:
        self.lib.check("qe_joblist_add", self.lib.c.qe_joblist_add(self.handle, ctypes.byref(job)))

    def __len__(self) -> int:
        return self.lib.c.qe_joblist_count(self.handle)

    def close(self) -> None:
        if self.handle:
            self.lib.c.qe_joblist_destroy(self.handle)
            self.handle = None

    def __enter__(self) -> "JobList":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def write_bytes(bo: Bo, data: bytes, offset: int = 0) -> None:
    if offset + len(data) > bo.size:
        raise ValueError("write past the end of the buffer")
    ctypes.memmove(bo.cpu_ptr + offset, data, len(data))


def read_bytes(bo: Bo, count: int, offset: int = 0) -> bytes:
    if offset + count > bo.size:
        raise ValueError("read past the end of the buffer")
    return bytes((ctypes.c_char * count).from_address(bo.cpu_ptr + offset))


def find_render_node(driver: str = "v3d") -> str:
    """QPU_RENDER_NODE if set, otherwise the renderD node in sysfs whose driver is driver."""
    if env := os.environ.get("QPU_RENDER_NODE"):
        return env
    for entry in sorted(Path("/sys/class/drm").glob("renderD*")):
        drv = entry / "device" / "driver"
        if drv.exists() and drv.resolve().name == driver:
            return f"/dev/dri/{entry.name}"
    raise FileNotFoundError(f"{driver} render node not found")
