"""Driver errors. Messages have the form `<reason code>: <description>`; `reason` holds the reason code."""

from __future__ import annotations


class _ReasonError(RuntimeError):
    def __init__(self, *args: object) -> None:
        super().__init__(*args)
        text = str(args[0]) if args else ""
        code, sep, _ = text.partition(":")
        self.reason: str | None = code if sep and code.replace("_", "").isalnum() else None


class QPUUnavailableError(_ReasonError):
    """The device cannot be used (folded, released, forked child, etc.). `reason` is the reason code."""


class QPUResetError(_ReasonError):
    """The GPU was reset; results of work submitted after the last sync were discarded. The device stays usable."""
