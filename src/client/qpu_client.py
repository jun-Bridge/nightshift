"""qpu-engine HTTP side path client module. A single file using only the standard library (drop it into your project
as is).

Get it: `curl -fsS http://127.0.0.1:4377/qpu_client.py -o qpu_client.py`. Guide: `http://127.0.0.1:4377/guide`
(Korean: `?lang=ko`).

- Address: `QPU_URL` (default `http://127.0.0.1:4377`; other containers join `qpu_net`, `http://qpu-engine:4377`).
- Exchange folder: `QPU_EXCHANGE` (where this program sees `data/exchange` next to the manager compose file).
  Requests use only paths relative to the exchange folder. Inputs are written fully under a temp name, then renamed
  (`put` does this).
- Errors: when the manager service returns 4xx or 5xx, `QPUError(status, code, detail)`. Codes match the HTTP section
  of the guide.
- With numpy, `put_npy`, `get_npy` and `run` take and return arrays directly. Without it, handle `.npy` bytes yourself.
"""

from __future__ import annotations

import ast
import json
import os
import secrets
import struct
import time
import urllib.error
import urllib.request

from pathlib import Path
from typing import Any

VERSION = "0.1.0"
DEFAULT_URL = "http://127.0.0.1:4377"
NPY_MAGIC = b"\x93NUMPY\x01\x00"


class QPUError(RuntimeError):
    """Error from the manager service. status is the HTTP status, code the error code (e.g. overloaded, gpu_reset)."""

    def __init__(self, status: int, code: str, detail: str = "", body: Any = None) -> None:
        super().__init__(f"{status} {code}: {detail}" if detail else f"{status} {code}")
        self.status, self.code, self.detail, self.body = status, code, detail, body


def npy_bytes(descr: str, shape: tuple[int, ...], data: bytes) -> bytes:
    """.npy v1.0 bytes (C order). descr is a numpy dtype string such as '<f4'."""
    header = f"{{'descr': '{descr}', 'fortran_order': False, 'shape': {tuple(int(d) for d in shape)!r}, }}"
    pad = 64 - (len(NPY_MAGIC) + 2 + len(header) + 1) % 64
    header += " " * (pad % 64) + "\n"
    return NPY_MAGIC + struct.pack("<H", len(header)) + header.encode("latin1") + data


def npy_parse(raw: bytes) -> tuple[str, tuple[int, ...], bytes]:
    """.npy bytes → (descr, shape, data bytes). v1.0 and v2.0, C order only."""
    if raw[:6] != NPY_MAGIC[:6]:
        raise ValueError("not a .npy file")
    major = raw[6]
    if major == 1:
        n, start = struct.unpack("<H", raw[8:10])[0], 10
    elif major == 2:
        n, start = struct.unpack("<I", raw[8:12])[0], 12
    else:
        raise ValueError(f".npy version {major}")
    h = ast.literal_eval(raw[start:start + n].decode("latin1"))
    if h.get("fortran_order"):
        raise ValueError("only C order is supported")
    return h["descr"], tuple(h["shape"]), raw[start + n:]


class Client:
    def __init__(self, url: str | None = None, exchange: str | os.PathLike[str] | None = None,
                 timeout: float = 60.0) -> None:
        self.url = (url or os.environ.get("QPU_URL") or DEFAULT_URL).rstrip("/")
        ex = exchange if exchange is not None else os.environ.get("QPU_EXCHANGE")
        self.exchange = Path(ex) if ex is not None else None
        self.timeout = timeout

    # --- HTTP -------------------------------------------------------------------------------------------
    def call(self, method: str, path: str, body: Any = None) -> Any:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.url + path, data=data, method=method,
                                     headers={"content-type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                raw = r.read()
        except urllib.error.HTTPError as e:
            raw = e.read()
            try:
                err = json.loads(raw) if raw else {}
            except ValueError:
                err = {"detail": raw.decode("utf-8", "replace")}
            code = err.get("error") or err.get("reason") or str(e.code)
            raise QPUError(e.code, code, str(err.get("detail", "")), err) from None
        return json.loads(raw) if raw else None

    def healthz(self) -> dict[str, Any]:
        return self.call("GET", "/healthz")

    def driver(self) -> dict[str, Any]:
        return self.call("GET", "/driver")

    def stats(self) -> dict[str, Any]:
        return self.call("GET", "/v1/stats")

    def models(self) -> list[dict[str, Any]]:
        return self.call("GET", "/v1/models")["models"]

    def model(self, name: str) -> dict[str, Any]:
        return self.call("GET", f"/v1/models/{name}")

    def register(self, name: str, onnx: str, calib: str | None = None, precision: str = "int8") -> dict[str, Any]:
        """Register an ONNX file (path relative to the exchange folder). int8 needs calib (a folder of .npy files).
        Conversion is asynchronous."""
        body: dict[str, Any] = {"name": name, "onnx": onnx, "precision": precision}
        if calib is not None:
            body["calib"] = calib
        return self.call("POST", "/v1/models", body)

    def wait(self, name: str, timeout: float = 1800.0, poll: float = 1.0) -> dict[str, Any]:
        """Wait for conversion. Returns the state if ready; raises QPUError (with its error code) if failed."""
        end = time.monotonic() + timeout
        while True:
            view = self.model(name)
            if view["status"] == "ready":
                return view
            if view["status"] == "failed":
                raise QPUError(200, str(view.get("error")), str(view.get("detail", "")), view)
            if time.monotonic() > end:
                raise TimeoutError(f"{name}: conversion did not finish within {timeout} s")
            time.sleep(poll)

    def delete(self, name: str) -> None:
        self.call("DELETE", f"/v1/models/{name}")

    def infer(self, model: str, input: str, output: str) -> dict[str, Any]:
        """Run inference on an input .npy (exchange-relative path) and have the output .npy written. Returns
        {latency_ms, gpu_ms}."""
        return self.call("POST", "/v1/infer", {"model": model, "input": input, "output": output})

    # --- exchange folder ----------------------------------------------------------------------------------
    def _path(self, rel: str) -> Path:
        if self.exchange is None:
            raise ValueError("exchange folder unknown: pass Client(exchange=...) or set QPU_EXCHANGE")
        return self.exchange / rel

    def put(self, rel: str, data: bytes) -> str:
        """Write fully to the exchange folder under a temp name (.<name>.<random>.tmp), then rename. Creates parent
        folders."""
        dst = self._path(rel)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.parent / f".{dst.name}.{secrets.token_hex(4)}.tmp"
        try:
            with open(tmp, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.chmod(tmp, 0o644)
            os.replace(tmp, dst)
        finally:
            if tmp.exists():
                tmp.unlink()
        return rel

    def put_npy(self, rel: str, array: Any) -> str:
        """put a numpy array (or anything with dtype, shape and tobytes) as .npy."""
        a = array
        if hasattr(a, "flags") and not a.flags["C_CONTIGUOUS"]:
            a = a.copy(order="C")
        return self.put(rel, npy_bytes(a.dtype.str, tuple(a.shape), a.tobytes()))

    def get_npy(self, rel: str) -> Any:
        """Read a .npy file. Returns an array with numpy, otherwise (descr, shape, data bytes)."""
        raw = self._path(rel).read_bytes()
        try:
            import numpy as np
        except ImportError:
            return npy_parse(raw)
        descr, shape, data = npy_parse(raw)
        return np.frombuffer(data, dtype=np.dtype(descr)).reshape(shape).copy()

    def run(self, model: str, array: Any, folder: str = "qpu_client") -> Any:
        """Run inference on one array and return the output array (I/O files live briefly under folder in the
        exchange folder, then are deleted)."""
        tag = secrets.token_hex(6)
        src, dst = f"{folder}/in-{tag}.npy", f"{folder}/out-{tag}.npy"
        self.put_npy(src, array)
        try:
            self.infer(model, src, dst)
            return self.get_npy(dst)
        finally:
            for rel in (src, dst):
                p = self._path(rel)
                if p.exists():
                    p.unlink()
