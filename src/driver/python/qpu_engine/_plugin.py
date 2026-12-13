"""Plugin loading.

The unpack directory (`/run`) is noexec, so the `.so` cannot be loaded in place. It is copied into a memfd
and loaded from `/proc/self/fd/<n>`. Once loaded, deleting or changing the unpacked files does not affect this process.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

EXT_NAME = "qpu_engine_ext"
PLUGINS = Path(__file__).resolve().parents[2] / "plugins"

PLUGIN_UNSUPPORTED = "plugin_unsupported"
MEMFD_EXEC_DENIED = "memfd_exec_denied"


class PluginError(ImportError):
    """The plugin cannot be loaded. `reason` is the reason code."""

    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


def combo(torch_version: str, python: tuple[int, int] | None = None) -> str:
    major, minor = python or sys.version_info[:2]
    return f"{major}.{minor}-{torch_version}"


def supported(plugins: Path = PLUGINS) -> list[str]:
    return sorted(p.name for p in plugins.iterdir() if (p / f"{EXT_NAME}.so").is_file()) \
        if plugins.is_dir() else []


def load(torch_version: str | None = None, plugins: Path = PLUGINS) -> ModuleType:
    """Load the plugin for the current Python and PyTorch via memfd and return the module. Imports PyTorch first."""
    if torch_version is None:
        import torch

        torch_version = str(torch.__version__)
    name = combo(torch_version)
    path = plugins / name / f"{EXT_NAME}.so"
    if not path.is_file():
        raise PluginError(PLUGIN_UNSUPPORTED, f"no plugin for {name}. Supported combos: {supported(plugins)}")
    loaded = sys.modules.get(f"qpu_engine.{EXT_NAME}")
    if loaded is not None and getattr(loaded, "_qpu_combo", None) == name:
        return loaded  # loading the same .so twice fails on duplicate PyTorch op registration
    data = path.read_bytes()
    try:
        fd = os.memfd_create(EXT_NAME, os.MFD_CLOEXEC)
    except OSError as e:
        raise PluginError(MEMFD_EXEC_DENIED, f"memfd_create: {e}") from e
    try:
        written = 0
        while written < len(data):
            written += os.write(fd, data[written:])
        mem_path = f"/proc/self/fd/{fd}"
        loader = importlib.machinery.ExtensionFileLoader(f"qpu_engine.{EXT_NAME}", mem_path)
        spec = importlib.util.spec_from_file_location(f"qpu_engine.{EXT_NAME}", mem_path, loader=loader)
        assert spec is not None
        try:
            module = importlib.util.module_from_spec(spec)
        except ImportError as e:
            if "failed to map segment" in str(e) or "Operation not permitted" in str(e):
                raise PluginError(MEMFD_EXEC_DENIED, str(e)) from e
            raise
        loader.exec_module(module)
    finally:
        os.close(fd)  # the loaded mapping survives closing the fd
    module._qpu_combo = name  # type: ignore[attr-defined]
    sys.modules[spec.name] = module
    return module
