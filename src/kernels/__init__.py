

def source_key(source: str) -> str:
    """SHA-256 of the kernel source text a plan emits (the generated file minus its header comment). Binaries built at
    build time are looked up by this value (SOURCES index in tools/build_kernels.py, driver qpu_engine._launch)."""
    import hashlib
    return hashlib.sha256(source.encode()).hexdigest()


def strip_header(text: str) -> str:
    """Strip the leading `#` comment lines of a generated file (file = header + plan source)."""
    lines = text.splitlines(keepends=True)
    i = 0
    while i < len(lines) and lines[i].startswith("#"):
        i += 1
    return "".join(lines[i:])
