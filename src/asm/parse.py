"""Parses assembly text into structured instructions.

The syntax is the notation the Mesa disassembler prints, so assembled instructions can be
disassembled again and compared with the original text.

    # comment
    loop:                                       label
    add.pushz rf1, r0, rf2 ; fmul r1, r0, r1 ; thrsw ; ldtmu.r4
    nop ; nop ; ldunifrf.rf3
    b.na0 loop                                  branch (label or byte offset)
    bu.anya rf35, a:unif

ALU lines are split on `;`. The first field is the add op; the next is the mul op if it starts with
a mul op name; the rest are signals. Without a mul field, mul is nop.
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass

from . import tables as t
from .encode import Alu, AluOp, AsmError, Branch, Dst, Src

_RF = re.compile(r"rf(\d+)")
_ACC = re.compile(r"r([0-5])")
_LABEL = re.compile(r"([A-Za-z_][A-Za-z0-9_]*):")
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_BRANCH_HEAD = re.compile(r"b(u)?(?:\.(a0|na0|alla|anyna|anya|allna))?([pq])?")
_ZERO_ADDR = re.compile(r"zero_addr\+(0x[0-9a-fA-F]+|\d+)")


@dataclass(frozen=True)
class LabelRef:
    """Relative branch to a label. assemble replaces it with an offset."""

    branch: Branch
    label: str


def _parse_int(text: str) -> int | None:
    try:
        return int(text, 0)
    except ValueError:
        return None


def _imm_value(text: str) -> int | None:
    """Small immediate notation (integer, hex, float) to a 32-bit value. None if not a number."""
    value = _parse_int(text)
    if value is not None:
        if not -(1 << 31) <= value < (1 << 32):
            raise AsmError(f"constant {text} does not fit in 32 bits")
        return value & 0xFFFFFFFF
    try:
        f = float(text)
    except ValueError:
        return None
    return int.from_bytes(struct.pack("<f", f), "little")


def parse_dst(text: str, allow_pack: bool = True) -> Dst:
    base, pack = text, ""
    if allow_pack and "." in text:
        head, tail = text.rsplit(".", 1)
        if tail in ("l", "h"):
            base, pack = head, tail
    if m := _RF.fullmatch(base):
        return Dst(False, int(m.group(1)), pack)
    if m := _ACC.fullmatch(base):
        return Dst(True, int(m.group(1)), pack)
    if base in t.MAGIC_WADDR:
        return Dst(True, t.MAGIC_WADDR[base], pack)
    if base in t.MAGIC_WADDR_ALIASES:
        return Dst(True, t.MAGIC_WADDR_ALIASES[base], pack)
    raise AsmError(f"not a valid destination: '{text}'")


def parse_src(text: str) -> Src:
    base, unpack = text, ""
    if "." in text:
        head, tail = text.rsplit(".", 1)
        if tail in t.UNPACK_NAMES:
            base, unpack = head, tail
    if m := _RF.fullmatch(base):
        return Src("rf", int(m.group(1)), unpack)
    if m := _ACC.fullmatch(base):
        return Src("acc", int(m.group(1)), unpack)
    value = _imm_value(base)
    if value is None:
        raise AsmError(f"not a valid source: '{text}'")
    return Src("imm", value, unpack)


def _operands(text: str) -> list[str]:
    text = text.strip()
    return [p.strip() for p in text.split(",")] if text else []


def _parse_alu_op(text: str, table: dict[str, t.OpDesc], side: str) -> AluOp:
    head, _, rest = text.strip().partition(" ")
    name, *suffixes = head.split(".")
    if name not in table:
        raise AsmError(f"no op '{name}' on the {side} ALU")
    cond = pf = uf = ""
    for s in suffixes:
        if s in t.COND and not cond:
            cond = s
        elif s in t.PF and not pf:
            pf = s
        elif s in t.UF and not uf:
            uf = s
        else:
            raise AsmError(f"{side} {name}: invalid suffix '.{s}'")
    ops = _operands(rest)
    desc = table[name]
    dst = None
    if desc.has_dst:
        if not ops:
            raise AsmError(f"{side} {name}: missing destination")
        dst = parse_dst(ops.pop(0))
    return AluOp(name, dst, tuple(parse_src(o) for o in ops), cond, pf, uf)


def _parse_alu(parts: list[str]) -> Alu:
    add = _parse_alu_op(parts[0], t.ADD_OPS, "add")
    mul = AluOp("nop")
    sigs: set[str] = set()
    sig_dst: Dst | None = None
    rest = parts[1:]
    if rest and rest[0].split(" ")[0].split(".")[0] in t.MUL_OPS:
        mul = _parse_alu_op(rest.pop(0), t.MUL_OPS, "mul")
    for part in rest:
        name, dot, addr = part.partition(".")
        if name not in t.SIG_NAMES:
            raise AsmError(f"unknown signal '{part}'")
        if name in sigs:
            raise AsmError(f"signal '{name}' appears twice")
        sigs.add(name)
        if name in t.SIG_WITH_ADDR:
            if not dot:
                raise AsmError(f"{name} needs a destination (e.g. {name}.r4)")
            if sig_dst is not None:
                raise AsmError("only one signal with a destination is allowed per instruction")
            sig_dst = parse_dst(addr, allow_pack=False)
        elif dot:
            raise AsmError(f"{name} does not take a destination")
    return Alu(add, mul, frozenset(sigs), sig_dst)


def _parse_branch_dest(text: str) -> tuple[int, int | None]:
    """bdu field notation → (kind, raddr_a)."""
    if text == "a:unif":
        return t.BDEST_ABS, None
    if text == "r:unif":
        return t.BDEST_REL, None
    if text == "lri":
        return t.BDEST_LINK_REG, None
    if m := _RF.fullmatch(text):
        return t.BDEST_REGFILE, int(m.group(1))
    raise AsmError(f"not a valid branch uniform destination: '{text}'")


def _parse_branch(head: str, rest: str) -> Branch | LabelRef:
    m = _BRANCH_HEAD.fullmatch(head)
    if m is None:
        raise AsmError(f"not a valid branch: '{head}'")
    ub = m.group(1) is not None
    cond, msfign = m.group(2) or "", m.group(3) or ""
    ops = _operands(rest)
    if len(ops) != (2 if ub else 1):
        raise AsmError(f"{head}: needs {'two destinations' if ub else 'one destination'}")
    target = ops[0]
    raddr: int | None = None
    label = None
    offset = 0
    if target == "lri":
        bdi = t.BDEST_LINK_REG
    elif rf := _RF.fullmatch(target):
        bdi, raddr = t.BDEST_REGFILE, int(rf.group(1))
    elif za := _ZERO_ADDR.fullmatch(target):
        bdi, offset = t.BDEST_ABS, int(za.group(1), 0)
    elif (value := _parse_int(target)) is not None:
        bdi, offset = t.BDEST_REL, value
    elif _IDENT.fullmatch(target):
        bdi, label = t.BDEST_REL, target
    else:
        raise AsmError(f"not a valid branch destination: '{target}'")
    bdu = t.BDEST_ABS
    if ub:
        bdu, raddr_u = _parse_branch_dest(ops[1])
        if raddr_u is not None:
            if raddr is not None and raddr != raddr_u:
                raise AsmError("the two branch destinations cannot read different register file entries")
            raddr = raddr_u
    br = Branch(cond, msfign, bdi, offset, raddr or 0, ub, bdu)
    return LabelRef(br, label) if label is not None else br


def parse_line(line: str) -> tuple[list[str], Alu | Branch | LabelRef | None]:
    """One line → (list of labels, instruction or None)."""
    text = line.split("#", 1)[0].strip()
    labels: list[str] = []
    while m := _LABEL.match(text):
        labels.append(m.group(1))
        text = text[m.end():].strip()
    if not text:
        return labels, None
    head, _, rest = text.partition(" ")
    if _BRANCH_HEAD.fullmatch(head):
        return labels, _parse_branch(head, rest)
    return labels, _parse_alu([p.strip() for p in text.split(";")])
