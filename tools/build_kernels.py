"""Assembles kernel sources (src/kernels/**/*.qasm) into binaries and writes a SHA-256 list.

python tools/build_kernels.py <kernels dir> <output dir>
Output: <name>.bin (little-endian 64-bit instructions), SHA256SUMS (`sha256sum` format), SOURCES (one
"<source key> <name>.bin" per line; the source key is kernels.source_key, the SHA-256 of the source text a plan emits.
The driver uses a plan's source to find the binary). With no kernels, writes empty lists.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

from asm import assemble, to_bytes
from kernels import source_key, strip_header


def main(src: Path, out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    lines, index = [], []
    for path in sorted(src.rglob("*.qasm")):
        rel = path.relative_to(src)
        name = "_".join(rel.with_suffix("").parts) + ".bin"
        text = path.read_text()
        blob = to_bytes(assemble(text))
        (out / name).write_bytes(blob)
        lines.append(f"{hashlib.sha256(blob).hexdigest()}  {name}\n")
        index.append(f"{source_key(strip_header(text))} {name}\n")
    (out / "SHA256SUMS").write_text("".join(lines))
    (out / "SOURCES").write_text("".join(index))
    print(f"{len(lines)} kernels -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
