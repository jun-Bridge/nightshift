"""qpu-engine driver. `import qpu_engine` registers the device `qpu` and `torch.qpu` with PyTorch.

Import succeeds even if the plugin cannot be loaded. In that case `torch.qpu.is_available()` is False and
`torch.qpu.unavailable_reason()` returns a reason code (plugin_unsupported, libc_unsupported, memfd_exec_denied).
The render node is opened on first use (is_available() or the first qpu tensor).
"""

from __future__ import annotations

import os
from pathlib import Path
from types import ModuleType
from typing import Any

import torch

from . import _device, _plugin, _quant, _runtime
from ._errors import QPUResetError, QPUUnavailableError

__all__ = ["QPUResetError", "QPUUnavailableError", "info", "quantize", "stats", "__version__"]

_VERSION_FILE = Path(__file__).resolve().parents[2] / "VERSION"
__version__ = _runtime.read_version(_VERSION_FILE) or "0+unknown"

GLIBC_MIN = (2, 36)


def _glibc_ok() -> tuple[bool, str]:
    try:
        text = os.confstr("CS_GNU_LIBC_VERSION") or ""
    except (ValueError, OSError):
        text = ""
    name, _, ver = text.partition(" ")
    if name != "glibc":
        return False, f"not glibc ({text or 'unknown'})"
    parts = tuple(int(x) for x in ver.split(".")[:2] if x.isdigit())
    if parts < GLIBC_MIN:
        return False, f"glibc {ver} < 2.36"
    return True, ""


def _load() -> tuple[ModuleType | None, str | None, str]:
    ok, why = _glibc_ok()
    if not ok:
        return None, "libc_unsupported", why
    try:
        return _plugin.load(str(torch.__version__)), None, ""
    except _plugin.PluginError as e:
        return None, e.reason, e.detail


_ext, _reason, _detail = _load()
_driver = _runtime.Driver(_ext, __version__, _reason, _detail)
_device._bind(_driver)

if _ext is not None:
    _ext._set_error_types(QPUUnavailableError, QPUResetError)
    _ext._set_attach_hook(_driver.attach_quietly)
    from . import _ops  # needs the kernel planning package; not imported without the plugin
    _ops.register(_ext)
    _quant.register(_ext)
    from . import _compile  # noqa: F401  compile backend (name registered via dist-info entry point, see _compile)

torch.utils.rename_privateuse1_backend("qpu")
torch._register_device_module("qpu", _device)
torch.utils.generate_methods_for_privateuse1_backend(for_tensor=True, for_module=True, for_storage=True)
os.register_at_fork(after_in_child=_driver.after_fork_child)


def stats() -> dict[str, Any]:
    """`{fallback: {op name: count}, resets: n}`."""
    if _ext is None:
        return {"fallback": {}, "resets": 0}
    return dict(_ext._stats())


def info() -> dict[str, Any]:
    """Driver state: version, availability and reason, feature table, device memory share, tuning hash
    (SHA-256 of run/tuning.json announced by the manager service, or None; a new value applies from the next compile).
    Does not attach if not already attached (only reads state)."""
    state = _driver.state()
    share = int(_ext._mem_info()[0]) if _ext is not None and state == "attached" else 0
    return {"version": __version__, "state": state, "reason": _driver.reason(), "features": _driver.features(),
            "mem_share": share, "tuning_hash": _driver.tuning_hash()}


quantize = _quant.quantize
