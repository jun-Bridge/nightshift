"""qpu-engine's own QPU assembler (V3D 4.2).

    from asm import assemble, to_bytes
    words = assemble(source_text)      # list of 64-bit instructions
    blob = to_bytes(words)             # little-endian bytes (the form uploaded to a BO)
"""

from __future__ import annotations

from dataclasses import replace

from .encode import Alu, AluOp, AsmError, Branch, Dst, Src, encode_alu, encode_branch
from .parse import LabelRef, parse_line

# Branch offsets (in bytes) are relative to the instruction after the 3 delay slots.
# This is the Mesa compiler's convention.
BRANCH_DELAY_SLOTS = 3

__all__ = [
    "Alu", "AluOp", "AsmError", "Branch", "Dst", "Src",
    "assemble", "assemble_line", "encode", "to_bytes", "BRANCH_DELAY_SLOTS",
]


def encode(instr: Alu | Branch) -> int:
    if isinstance(instr, Branch):
        return encode_branch(instr)
    return encode_alu(instr)


def assemble_line(line: str) -> int:
    """Encodes a single instruction line without labels."""
    labels, instr = parse_line(line)
    if labels or instr is None:
        raise AsmError(f"not a single instruction: '{line}'")
    if isinstance(instr, LabelRef):
        raise AsmError(f"branches to labels must go through assemble(): '{line}'")
    return encode(instr)


def assemble(source: str) -> list[int]:
    """Assembles multi-line source. Errors are raised as AsmError prefixed with the line number."""
    parsed: list[tuple[int, Alu | Branch | LabelRef]] = []
    labels: dict[str, int] = {}
    for lineno, line in enumerate(source.splitlines(), 1):
        try:
            names, instr = parse_line(line)
        except AsmError as e:
            raise AsmError(f"line {lineno}: {e}") from None
        for name in names:
            if name in labels:
                raise AsmError(f"line {lineno}: label '{name}' defined twice")
            labels[name] = len(parsed)
        if instr is not None:
            parsed.append((lineno, instr))

    words: list[int] = []
    for pc, (lineno, instr) in enumerate(parsed):
        try:
            if isinstance(instr, LabelRef):
                if instr.label not in labels:
                    raise AsmError(f"undefined label '{instr.label}'")
                offset = (labels[instr.label] - (pc + 1 + BRANCH_DELAY_SLOTS)) * 8
                instr = replace(instr.branch, offset=offset)
            words.append(encode(instr))
        except AsmError as e:
            raise AsmError(f"line {lineno}: {e}") from None
    return words


def to_bytes(words: list[int]) -> bytes:
    return b"".join(w.to_bytes(8, "little") for w in words)
