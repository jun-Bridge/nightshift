"""The `torch.qpu` module. Registered with torch when `qpu_engine` is imported."""

from __future__ import annotations

from dataclasses import dataclass

from ._errors import QPUUnavailableError
from ._runtime import Driver

_driver: Driver | None = None


def _bind(driver: Driver) -> None:
    global _driver
    _driver = driver


def _require() -> Driver:
    d = _driver
    assert d is not None
    if not d.ensure():
        raise QPUUnavailableError(f"{d.reason()}: {d.detail() or 'qpu device is unavailable'}")
    return d


@dataclass(frozen=True)
class DeviceProperties:
    name: str
    total_memory: int   # share granted to this process by the manager service (bytes)
    qpu_count: int
    version: str


def is_available() -> bool:
    """True if usable. After a withdraw, tries to reattach (stays False if the version changed).
    When False, reports the reason and a hint as a UserWarning, once per reason."""
    if _driver is None:
        return False
    if _driver.ensure():
        return True
    _driver.warn_once()
    return False


def unavailable_reason() -> str | None:
    """Reason code for why the device is unavailable. None if usable."""
    if _driver is None:
        return "driver_withdrawn"
    return None if _driver.state() == "attached" else _driver.reason()


def device_count() -> int:
    return 1 if is_available() else 0


def current_device() -> int:
    return 0


def set_device(device: object) -> None:
    import torch

    d = torch.device(device) if not isinstance(device, int) else torch.device("qpu", device)
    if d.index not in (None, 0):
        raise ValueError(f"qpu has only one device, qpu:0: {d}")


def get_device_properties(device: object = None) -> DeviceProperties:
    d = _require()
    f = d.features()
    share, _, _ = d.ext._mem_info()
    # qe_open only opens V3D 4.2 (anything else is unsupported_gpu). The feature table (welcome) has no version.
    return DeviceProperties(name="V3D 4.2", total_memory=int(share), qpu_count=int(f.get("qpu_count", 8)),
                            version="4.2")


def get_device_name(device: object = None) -> str:
    return get_device_properties(device).name


def synchronize(device: object = None) -> None:
    """Wait until all submitted work finishes. Raises QPUResetError if a reset happened."""
    _require().ext._synchronize()


def mem_get_info(device: object = None) -> tuple[int, int]:
    """(free bytes, share). Free bytes is the share minus blocks used by tensors (cache is reusable, so excluded)."""
    share, used, _ = _require().ext._mem_info()
    return int(share - used), int(share)


def memory_allocated(device: object = None) -> int:
    d = _driver
    if d is None or d.ext is None:
        return 0
    return int(d.ext._mem_info()[1])


def memory_reserved(device: object = None) -> int:
    d = _driver
    if d is None or d.ext is None:
        return 0
    return int(d.ext._mem_info()[2])


def empty_cache() -> None:
    """Release all cached GPU buffers."""
    d = _driver
    if d is not None and d.ext is not None:
        d.ext._empty_cache()


# Random ops run on the CPU and share the CPU generator. torch.manual_seed looks up these functions.
def manual_seed(seed: int) -> None:
    pass


def manual_seed_all(seed: int) -> None:
    pass


def _is_in_bad_fork() -> bool:
    return _driver is not None and _driver.state() == "forked"


def is_initialized() -> bool:
    return _driver is not None and _driver.state() == "attached"
