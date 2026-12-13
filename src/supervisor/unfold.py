"""Unfold and fold.

S writes to the host only in the contents of run_root (/run/qpu-engine) and one CDI spec file.
What gets unfolded comes only from the image (/opt/qpu/driver) and S's own detection result.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger("qpu-engine.supervisor")

CDI_KIND = "qpu-engine.local/gpu"
CDI_DEVICE = "0"
CDI_VERSION = "0.7.0"
RUN_ROOT = Path("/run/qpu-engine")
CDI_FILE = Path("/run/cdi/qpu-engine.yaml")
DRIVER_SRC = Path("/opt/qpu/driver")
_RENDER_NODE = re.compile(r"/dev/dri/renderD[0-9]+")  # CDI content restriction


@dataclass(frozen=True)
class Target:
    """Detection result for the unfold target (S's own)."""

    version: str
    identity: str
    node_path: str
    node_major: int
    node_minor: int
    render_gid: int
    manager_uid: int


def clear_run_root(run_root: Path) -> None:
    """Delete the contents but keep the folder (so other containers' bind mounts keep pointing at it)."""
    for entry in run_root.iterdir():
        if entry.is_dir() and not entry.is_symlink():
            shutil.rmtree(entry)
        else:
            entry.unlink()


def remove_cdi(cdi_file: Path) -> None:
    try:
        cdi_file.unlink()
    except FileNotFoundError:
        pass


def cleanup(run_root: Path, cdi_file: Path) -> None:
    """Remove leftovers of a previous run (abnormal exit). CDI goes first to block new attachments."""
    remove_cdi(cdi_file)
    clear_run_root(run_root)


def _copy_tree(src: Path, dst: Path) -> None:
    """Copy as root-owned, folders 0755, files 0644. Symlinks are rejected, not followed."""
    dst.mkdir(mode=0o755)
    os.chmod(dst, 0o755)
    for entry in sorted(src.iterdir()):
        target = dst / entry.name
        if entry.is_symlink():
            raise ValueError(f"symlink in the driver source: {entry}")
        if entry.is_dir():
            _copy_tree(entry, target)
        else:
            shutil.copyfile(entry, target)
            os.chmod(target, 0o644)
        os.chown(target, 0, 0)
    os.chown(dst, 0, 0)


def _write_root_file(path: Path, text: str, mode: int = 0o644) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text)
    os.chown(tmp, 0, 0)
    os.chmod(tmp, mode)
    os.replace(tmp, path)


def env_sh(t: Target) -> str:
    return (
        "# qpu-engine driver environment (for the host): . /run/qpu-engine/env.sh\n"
        f'export PYTHONPATH="{RUN_ROOT}/current/python${{PYTHONPATH:+:$PYTHONPATH}}"\n'
        f"export QPU_RENDER_NODE={t.node_path}\n"
        "# interactive shell convenience (scripts use python3 -B -m qpu_smi)\n"
        "alias qpu-smi='python3 -B -m qpu_smi'\n"
    )


def unfold(src: Path, run_root: Path, t: Target) -> Path:
    """Copy version folder → VERSION → atomic swap of current → env.sh → run/. Returns the unfolded version folder."""
    vdir = run_root / f"v{t.version}"
    if vdir.exists():
        shutil.rmtree(vdir)
    _copy_tree(src, vdir)
    _write_root_file(vdir / "VERSION", f"{t.version}\n{t.identity}\n")

    tmp_link = run_root / ".current.tmp"
    if tmp_link.is_symlink() or tmp_link.exists():
        tmp_link.unlink()
    os.symlink(vdir.name, tmp_link)
    os.lchown(tmp_link, 0, 0)
    os.replace(tmp_link, run_root / "current")

    _write_root_file(run_root / "env.sh", env_sh(t))

    # No CAP_FOWNER in the container, so even root cannot chmod others' files: set the mode as root, then chown.
    run_dir = run_root / "run"
    run_dir.mkdir(mode=0o750, exist_ok=True)
    os.chown(run_dir, 0, 0)
    os.chmod(run_dir, 0o750)
    os.chown(run_dir, t.manager_uid, t.render_gid)
    log.info("unfolded: %s (current -> %s)", vdir, vdir.name)
    return vdir


def cdi_spec(t: Target) -> dict[str, object]:
    """CDI spec. Contains only one render node, a read-only /run/qpu-engine mount, two env vars, and an extra group."""
    if not _RENDER_NODE.fullmatch(t.node_path):
        raise ValueError(f"device path not allowed in CDI: {t.node_path}")
    return {
        "cdiVersion": CDI_VERSION,
        "kind": CDI_KIND,
        "devices": [{
            "name": CDI_DEVICE,
            "containerEdits": {
                "deviceNodes": [{
                    "path": t.node_path,
                    "type": "c",
                    "major": t.node_major,
                    "minor": t.node_minor,
                    "fileMode": 0o660,
                    "permissions": "rw",
                    "gid": t.render_gid,
                }],
                "additionalGids": [t.render_gid],
                "mounts": [{
                    "hostPath": str(RUN_ROOT),
                    "containerPath": str(RUN_ROOT),
                    "options": ["ro", "nosuid", "nodev", "noexec", "rbind"],
                }],
                "env": [
                    f"PYTHONPATH={RUN_ROOT}/current/python",
                    f"QPU_RENDER_NODE={t.node_path}",
                ],
            },
        }],
    }


def write_cdi(cdi_file: Path, t: Target) -> None:
    """Write the CDI spec atomically. JSON is a subset of YAML, so it goes into the .yaml file as is."""
    text = "# Written by the qpu-engine manager container. Do not edit.\n" + json.dumps(cdi_spec(t), indent=2) + "\n"
    _write_root_file(cdi_file, text)
    log.info("CDI spec: %s (%s=%s)", cdi_file, CDI_KIND, CDI_DEVICE)


def fold(run_root: Path, cdi_file: Path) -> None:
    """File part of fold: CDI first, then the unfolded contents. The caller stops the manager service in between."""
    remove_cdi(cdi_file)
    clear_run_root(run_root)
    log.info("folded: cleared %s, removed %s", run_root, cdi_file)
