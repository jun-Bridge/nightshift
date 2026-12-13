"""Exchange folder (HTTP side path).

- Paths: only paths relative to the exchange folder. Empty paths, absolute paths, `.` or `..` components, and temp
  names (components that start with a dot or end in `.tmp`) raise PathError (400).
- Open: `openat2(RESOLVE_BENEATH | RESOLVE_NO_SYMLINKS | RESOLVE_NO_MAGICLINKS)` relative to the exchange folder fd. A
  symlink anywhere in the path fails with ELOOP or EXDEV and becomes PathError; there is no check-then-open race.
  glibc 2.36 has no wrapper, so it is called by syscall number (437 on aarch64, also 437 on x86_64).
- .npy: v1.0 header, C order, little endian only. The size is checked against the header shape and dtype to catch
  partially written files (BadInput).
- Output: create `.qpu-<random>.tmp` with O_EXCL inside an fd for the parent folder opened by the same rules, write it
  fully, then rename within that folder. Clients never see partial output, and if two requests write the same output,
  the one that finishes last wins whole. Parent folders are not created (NotFound). Mode 0644. A full disk raises
  NoSpace (507).
- Cleanup: `.qpu-*.tmp` files left by the service are removed at startup (links are not followed).
"""

from __future__ import annotations

import ast
import ctypes
import errno
import os
import secrets
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np

SYS_OPENAT2 = 437
RESOLVE_NO_MAGICLINKS = 0x02
RESOLVE_NO_SYMLINKS = 0x04
RESOLVE_BENEATH = 0x08
NPY_MAGIC = b"\x93NUMPY"
NPY_DTYPES = {"<f4": np.float32, "<i8": np.int64, "<i4": np.int32, "|u1": np.uint8, "|i1": np.int8}
MAX_HEADER = 4096


class PathError(ValueError):
    """Path that breaks the rules (400)."""


class NotFound(PathError):
    """Valid path, but the file or folder does not exist (400 not_found)."""


class BadInput(ValueError):
    """Partially written file or bad .npy format (400 bad_input)."""


class NoSpace(OSError):
    """Disk filled up while writing output (507 insufficient_storage)."""


TEMP_PREFIX, TEMP_SUFFIX = ".qpu-", ".tmp"


class _OpenHow(ctypes.Structure):
    _fields_ = [("flags", ctypes.c_uint64), ("mode", ctypes.c_uint64), ("resolve", ctypes.c_uint64)]


_libc = ctypes.CDLL(None, use_errno=True)
_libc.syscall.restype = ctypes.c_long


def is_temp_name(part: str) -> bool:
    return part.startswith(".") or part.endswith(".tmp")


def check(path: str) -> str:
    """Check a request path string against the rules and return it unchanged."""
    if not isinstance(path, str) or not path or "\0" in path:
        raise PathError("empty path")
    if path.startswith("/"):
        raise PathError(f"absolute paths are not accepted: {path}")
    parts = path.split("/")
    for p in parts:
        if p in ("", ".", ".."):
            raise PathError(f"empty, `.` or `..` components are not accepted: {path}")
        if is_temp_name(p):
            raise PathError(f"temp names (starting with a dot or ending in .tmp) are not accepted: {path}")
    return path


class Exchange:
    def __init__(self, root: Path) -> None:
        self.root = root

    @contextmanager
    def _root_fd(self) -> Iterator[int]:
        fd = os.open(self.root, os.O_PATH | os.O_DIRECTORY | os.O_CLOEXEC)
        try:
            yield fd
        finally:
            os.close(fd)

    def _openat2(self, dirfd: int, path: str, flags: int) -> int:
        how = _OpenHow(flags | os.O_CLOEXEC, 0, RESOLVE_BENEATH | RESOLVE_NO_SYMLINKS | RESOLVE_NO_MAGICLINKS)
        fd = _libc.syscall(SYS_OPENAT2, dirfd, path.encode(), ctypes.byref(how), ctypes.sizeof(how))
        if fd < 0:
            e = ctypes.get_errno()
            if e == errno.ENOENT:
                raise NotFound(f"not found: {path}")
            if e in (errno.ELOOP, errno.EXDEV, errno.ENOTDIR):
                raise PathError(f"contains a symlink or is outside the exchange folder: {path}")
            raise OSError(e, os.strerror(e), path)
        return int(fd)

    def open(self, path: str, flags: int = os.O_RDONLY) -> int:
        """Check the rules and return an open fd (the caller closes it)."""
        check(path)
        with self._root_fd() as root:
            return self._openat2(root, path, flags)

    def read_file(self, path: str, max_bytes: int) -> bytes:
        fd = self.open(path)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise PathError(f"not a regular file: {path}")
            if st.st_size > max_bytes:
                raise BadInput(f"{path}: {st.st_size} B exceeds the limit of {max_bytes} B")
            return _read_all(fd, st.st_size)
        finally:
            os.close(fd)

    def read_range(self, path: str, offset: int, length: int) -> bytes:
        fd = self.open(path)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise PathError(f"not a regular file: {path}")
            return os.pread(fd, length, offset) if length else b""
        finally:
            os.close(fd)

    def list_dir(self, path: str) -> list[str]:
        """Names in the folder (sorted). Hidden and temp names are excluded."""
        fd = self.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            return sorted(n for n in os.listdir(fd) if not is_temp_name(n))
        finally:
            os.close(fd)

    def is_file(self, path: str) -> bool:
        fd = self.open(path)
        try:
            return stat.S_ISREG(os.fstat(fd).st_mode)
        finally:
            os.close(fd)


    def _parent(self, root: int, path: str) -> tuple[int, str]:
        """(parent folder fd, last component). The caller closes the fd. NotFound if the parent does not exist."""
        parent, _, base = check(path).rpartition("/")
        if not parent:
            return os.dup(root), base
        return self._openat2(root, parent, os.O_PATH | os.O_DIRECTORY), base

    def check_output(self, path: str) -> None:
        """Check ahead that output can be written here: the parent exists and the name is not a folder or link."""
        with self._root_fd() as root:
            pfd, base = self._parent(root, path)
            try:
                st = os.stat(base, dir_fd=pfd, follow_symlinks=False)
            except FileNotFoundError:
                return
            finally:
                os.close(pfd)
        if not stat.S_ISREG(st.st_mode):
            raise PathError(f"output path holds something other than a regular file: {path}")

    def write_file(self, path: str, data: bytes) -> None:
        """Write fully under a temp name, then rename within the same folder (overwrites). Mode 0644."""
        with self._root_fd() as root:
            pfd, base = self._parent(root, path)
            try:
                tmp = f"{TEMP_PREFIX}{secrets.token_hex(8)}{TEMP_SUFFIX}"
                fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o644,
                             dir_fd=pfd)
                try:
                    try:
                        _write_all(fd, data)
                        os.fchmod(fd, 0o644)
                    finally:
                        os.close(fd)
                    os.rename(tmp, base, src_dir_fd=pfd, dst_dir_fd=pfd)
                except BaseException as ex:
                    try:
                        os.unlink(tmp, dir_fd=pfd)
                    except OSError:
                        pass
                    if isinstance(ex, OSError) and ex.errno in (errno.ENOSPC, errno.EDQUOT):
                        raise NoSpace(ex.errno, f"disk full while writing output: {path}") from None
                    if isinstance(ex, OSError) and ex.errno in (errno.EISDIR, errno.ENOTDIR, errno.ENOTEMPTY):
                        raise PathError(f"output path is a folder: {path}") from None
                    raise
            finally:
                os.close(pfd)

    def clean_temp(self, limit: int = 100_000) -> int:
        """Remove .qpu-*.tmp left by the service; return the count. Links are not followed; the scan is capped."""
        removed = seen = 0
        for dirpath, dirnames, filenames in os.walk(self.root, followlinks=False):
            seen += len(dirnames) + len(filenames)
            if seen > limit:
                raise OSError(f"cleanup stopped: exchange folder has more than {limit} entries")
            for n in filenames:
                if n.startswith(TEMP_PREFIX) and n.endswith(TEMP_SUFFIX):
                    os.unlink(os.path.join(dirpath, n))
                    removed += 1
        return removed


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        n = os.write(fd, view[:1 << 24])
        view = view[n:]


def _read_all(fd: int, n: int) -> bytes:
    chunks, got = [], 0
    while got < n:
        b = os.read(fd, min(n - got, 1 << 24))
        if not b:
            break
        chunks.append(b)
        got += len(b)
    return b"".join(chunks)


def npy_header(data: bytes) -> tuple[np.dtype, tuple[int, ...], int]:
    """(dtype, shape, data offset). v1.0 and C order only."""
    if len(data) < 10 or data[:6] != NPY_MAGIC:
        raise BadInput("not a .npy file")
    if data[6:8] != b"\x01\x00":
        raise BadInput(f".npy version {data[6]}.{data[7]} (only 1.0 is accepted)")
    hlen = int.from_bytes(data[8:10], "little")
    if hlen > MAX_HEADER or len(data) < 10 + hlen:
        raise BadInput(".npy header is truncated")
    try:
        h = ast.literal_eval(data[10:10 + hlen].decode("latin1"))
    except (ValueError, SyntaxError):
        raise BadInput("cannot parse .npy header") from None
    if not isinstance(h, dict) or h.get("fortran_order") is not False or h.get("descr") not in NPY_DTYPES:
        raise BadInput(f".npy header: {h!r} (C order, little endian {sorted(NPY_DTYPES)} only)")
    shape = h.get("shape")
    if not isinstance(shape, tuple) or not all(isinstance(d, int) and d >= 0 for d in shape):
        raise BadInput(f".npy shape: {shape!r}")
    return np.dtype(NPY_DTYPES[h["descr"]]), shape, 10 + hlen


def npy_load(data: bytes) -> np.ndarray:
    dt, shape, start = npy_header(data)
    n = int(np.prod(shape, dtype=np.int64)) * dt.itemsize
    if len(data) - start != n:
        raise BadInput(f".npy data {len(data) - start} B ≠ header {n} B (partially written file)")
    return np.frombuffer(data, dtype=dt, offset=start).reshape(shape)


def npy_bytes(a: np.ndarray) -> bytes:
    """v1.0 .npy bytes (C order)."""
    a = np.asarray(a, order="C")                                  # does not promote 0-d to 1-d
    key = next((k for k, v in NPY_DTYPES.items() if np.dtype(v) == a.dtype), None)
    if key is None:
        raise ValueError(f"dtype {a.dtype} is not written as .npy")
    header = f"{{'descr': '{key}', 'fortran_order': False, 'shape': {tuple(int(d) for d in a.shape)!r}, }}"
    pad = 64 - (10 + len(header) + 1) % 64
    header += " " * pad + "\n"
    return NPY_MAGIC + b"\x01\x00" + len(header).to_bytes(2, "little") + header.encode("latin1") + a.tobytes()
