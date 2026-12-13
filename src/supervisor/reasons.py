"""Reason codes and warnings. The strings must match the reason code table in docs/INTEGRATION.md and
INTEGRATION.ko.md."""

from typing import Final

NO_V3D_RENDER_NODE: Final = "no_v3d_render_node"
UNSUPPORTED_GPU: Final = "unsupported_gpu"
KERNEL_TOO_OLD: Final = "kernel_too_old"
DATA_NOT_WRITABLE: Final = "data_not_writable"
ROOT_NOT_ALLOWED: Final = "root_not_allowed"
RESET_STORM: Final = "reset_storm"

# Codes used when the manager container starts in unsupported mode (codes M can send over the pipe are here too).
MANAGER_REASONS: Final = frozenset({
    NO_V3D_RENDER_NODE, UNSUPPORTED_GPU, KERNEL_TOO_OLD, DATA_NOT_WRITABLE, ROOT_NOT_ALLOWED,
    RESET_STORM,
})

UNVERIFIED_BOARD: Final = "unverified_board"
BOARD_UNKNOWN: Final = "board_unknown"
DATA_OWNER_ROOT: Final = "data_owner_root"
NO_MEMORY_LIMIT: Final = "no_memory_limit"
