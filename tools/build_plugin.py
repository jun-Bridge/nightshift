"""Plugin build (Dockerfile plugin-build stage).

Image build: for each supported combination (pinned PyTorch x Python), downloads the PyTorch wheel into the work dir
(tmpfs), unpacks only the headers and shared libraries, and links src/driver/csrc/*.cpp with the libqpu static library
into `<out>/<python>-<torch>/qpu_engine_ext.so`. Wheels are verified against the lock file hashes. Picking a version
not in the lock file downloads without hashes and warns. The work dir is emptied after each combination, so memory use
is bounded by one combination.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

INDEX = "https://download.pytorch.org/whl/cpu"
PLATFORM = "manylinux_2_28_aarch64"
EXT_NAME = "qpu_engine_ext"
LIBS = ("c10", "torch", "torch_cpu", "torch_python")
# Number of parallel compiles. One translation unit including PyTorch headers uses up to 1.6 GB (qpu_engine_ext.cpp,
# pybind/jit headers). That overlaps with the unpacked wheel (tmpfs, about 1 GB), so the default is 1
# (Dockerfile ARG QPU_PLUGIN_JOBS).
JOBS = int(os.environ.get("QPU_PLUGIN_JOBS", "1"))


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def lock_version(lock: Path) -> str:
    m = re.search(r"^torch==(\S+)", lock.read_text(), re.M)
    if m is None:
        raise SystemExit(f"{lock}: no torch== line")
    return m.group(1)


def fetch_wheel(torch: str, py: str, lock: Path, dest: Path) -> Path:
    tag = "cp" + py.replace(".", "")
    cmd = [sys.executable, "-m", "pip", "download", "--no-deps", "--only-binary=:all:",
           "--platform", PLATFORM, "--implementation", "cp", "--python-version", py, "--abi", tag,
           "--index-url", INDEX, "-d", str(dest)]
    if torch == lock_version(lock):
        cmd += ["--require-hashes", "-r", str(lock)]
    else:
        print(f"warning: torch {torch} is not in {lock}, downloading without hash check", file=sys.stderr)
        cmd.append(f"torch=={torch}")
    run(cmd)
    wheels = list(dest.glob(f"torch-*-{tag}-{tag}-{PLATFORM}.whl"))
    if len(wheels) != 1:
        raise SystemExit(f"expected exactly one {tag} wheel: {wheels}")
    return wheels[0]


def extract(wheel: Path, dest: Path) -> Path:
    """Unpacks all of torch/include and only the shared libraries from torch/lib."""
    with zipfile.ZipFile(wheel) as z:
        for name in z.namelist():
            if name.startswith("torch/include/") or (name.startswith("torch/lib/") and ".so" in name):
                z.extract(name, dest)
    return dest / "torch"


def cxx_flags(torch_dir: Path, py_include: Path, qpu_include: Path) -> list[str]:
    inc = torch_dir / "include"
    return [
        "-O2", "-std=c++20", "-fPIC", "-fvisibility=hidden", "-march=armv8-a+crc", "-mtune=cortex-a72",
        "-Wall", "-Wextra", "-Werror",
        "-D_GLIBCXX_USE_CXX11_ABI=1", f"-DTORCH_EXTENSION_NAME={EXT_NAME}", "-DTORCH_API_INCLUDE_EXTENSION_H",
        "-isystem", str(inc), "-isystem", str(inc / "torch/csrc/api/include"), "-isystem", str(py_include),
        f"-I{qpu_include}",
    ]


def compile_one(src: Path, obj: Path, flags: list[str]) -> Path:
    obj.parent.mkdir(parents=True, exist_ok=True)
    run(["g++", *flags, "-c", str(src), "-o", str(obj)])
    return obj


def build(src_dir: Path, torch_dir: Path, py_include: Path, libqpu: Path, qpu_include: Path, out: Path,
          obj_dir: Path) -> None:
    sources = sorted(src_dir.glob("*.cpp"))
    flags = cxx_flags(torch_dir, py_include, qpu_include)
    with ThreadPoolExecutor(JOBS) as ex:
        objs = list(ex.map(lambda s: compile_one(s, obj_dir / (s.stem + ".o"), flags), sources))
    out.parent.mkdir(parents=True, exist_ok=True)
    run([
        "g++", "-shared", "-pthread", *(str(o) for o in objs), str(libqpu),
        f"-L{torch_dir / 'lib'}", *(f"-l{lib}" for lib in LIBS),
        "-Wl,-z,relro,-z,now", "-Wl,--exclude-libs,ALL", "-o", str(out),
    ])
    print(f"plugin: {out} ({out.stat().st_size} B)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--torch", required=True, help="PyTorch version (e.g. 2.15.0+cpu)")
    ap.add_argument("--lock", type=Path, required=True, help="wheel hash lock file")
    ap.add_argument("--python", action="append", required=True, metavar="VER=INCLUDE",
                    help="Python version and its header dir (e.g. 3.13=/opt/pyinc/3.13)")
    ap.add_argument("--src", type=Path, required=True, help="src/driver/csrc dir")
    ap.add_argument("--libqpu", type=Path, required=True, help="libqpu.a")
    ap.add_argument("--libqpu-include", type=Path, required=True, help="dir containing qpu.h")
    ap.add_argument("--work", type=Path, required=True, help="work dir (tmpfs)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    for spec in args.python:
        py, _, include = spec.partition("=")
        if not (Path(include) / "Python.h").exists():
            raise SystemExit(f"{include}/Python.h not found")
        out = args.out / f"{py}-{args.torch}" / f"{EXT_NAME}.so"
        work = args.work / py
        work.mkdir(parents=True)
        try:
            wheel = fetch_wheel(args.torch, py, args.lock, work / "wheel")
            torch_dir = extract(wheel, work / "x")
            wheel.unlink()
            build(args.src, torch_dir, Path(include), args.libqpu, args.libqpu_include, out, work / "obj")
        finally:
            shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
