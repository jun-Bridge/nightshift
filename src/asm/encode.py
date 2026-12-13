"""Encodes structured instructions into 64-bit V3D 4.2 QPU instructions.

The rules follow the v3d42 path in Mesa `qpu_pack.c` (v3d_qpu_instr_pack_alu, v3d42_qpu_add_pack,
v3d42_qpu_mul_pack, v3d_qpu_flags_pack, v3d_qpu_instr_pack_branch).
Combinations that cannot be encoded are rejected with AsmError, never silently changed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import tables as t


class AsmError(ValueError):
    """Input that cannot be assembled."""


@dataclass(frozen=True)
class Dst:
    """Write destination. If magic, addr is the magic waddr number, otherwise the register file index."""

    magic: bool
    addr: int
    pack: str = ""


@dataclass(frozen=True)
class Src:
    """Read source. kind is acc (r0..r5), rf (register file) or imm (32-bit value of a small immediate)."""

    kind: str
    value: int
    unpack: str = ""


@dataclass(frozen=True)
class AluOp:
    name: str
    dst: Dst | None = None
    srcs: tuple[Src, ...] = ()
    cond: str = ""
    pf: str = ""
    uf: str = ""


@dataclass(frozen=True)
class Alu:
    add: AluOp = AluOp("nop")
    mul: AluOp = AluOp("nop")
    sigs: frozenset[str] = frozenset()
    sig_dst: Dst | None = None


@dataclass(frozen=True)
class Branch:
    cond: str = ""
    msfign: str = ""
    bdi: int = t.BDEST_REL
    offset: int = 0
    raddr_a: int = 0
    ub: bool = False
    bdu: int = t.BDEST_ABS


def _field(value: int, bits: tuple[int, int], what: str) -> int:
    hi, lo = bits
    width = hi - lo + 1
    if not 0 <= value < (1 << width):
        raise AsmError(f"{what} value {value} does not fit in a {width}-bit field")
    return value << lo


@dataclass
class _Muxes:
    """Register file and small immediate read assignment for one instruction."""

    raddr_a: int | None = None
    raddr_b: int | None = None
    small_imm: bool = False
    rfs: list[int] = field(default_factory=list)


def _allocate(alu: Alu) -> tuple[_Muxes, dict[int, int]]:
    """Assigns register file reads to raddr_a/raddr_b and returns an rf index → mux table."""
    m = _Muxes()
    imm_values: set[int] = set()
    for op in (alu.add, alu.mul):
        for s in op.srcs:
            if s.kind == "rf":
                if not 0 <= s.value < 64:
                    raise AsmError(f"rf{s.value}: register file is rf0..rf63")
                if s.value not in m.rfs:
                    m.rfs.append(s.value)
            elif s.kind == "imm":
                imm_values.add(s.value & 0xFFFFFFFF)
            elif s.kind == "acc":
                if not 0 <= s.value <= 5:
                    raise AsmError(f"r{s.value}: accumulators are r0..r5")
            else:
                raise AsmError(f"unknown source kind {s.kind}")
    if len(imm_values) > 1:
        raise AsmError("only one small immediate per instruction")
    if imm_values:
        value = imm_values.pop()
        if value not in t.SMALL_IMMEDIATES:
            raise AsmError(f"0x{value:08x} is not in the small immediate table")
        m.small_imm = True
        m.raddr_b = t.SMALL_IMMEDIATES.index(value)
        if len(m.rfs) > 1:
            raise AsmError("with a small immediate only one register file read is allowed")
        if m.rfs:
            m.raddr_a = m.rfs[0]
        return m, ({m.rfs[0]: t.MUX_A} if m.rfs else {})
    if len(m.rfs) > 2:
        raise AsmError(f"reads three or more register file entries: {m.rfs}")
    rf_mux: dict[int, int] = {}
    if m.rfs:
        m.raddr_a = m.rfs[0]
        rf_mux[m.rfs[0]] = t.MUX_A
    if len(m.rfs) == 2:
        m.raddr_b = m.rfs[1]
        rf_mux[m.rfs[1]] = t.MUX_B
    return m, rf_mux


def _mux(src: Src, rf_mux: dict[int, int]) -> int:
    if src.kind == "acc":
        return src.value
    if src.kind == "rf":
        return rf_mux[src.value]
    return t.MUX_B


def _lookup(table: dict[str, int], key: str, what: str) -> int:
    try:
        return table[key]
    except KeyError:
        raise AsmError(f"invalid value for {what}: '{key}'") from None


def _check_shape(op: AluOp, desc: t.OpDesc, side: str) -> None:
    if len(op.srcs) != desc.nsrc:
        raise AsmError(f"{side} {op.name}: needs {desc.nsrc} sources, got {len(op.srcs)}")
    if desc.has_dst != (op.dst is not None):
        need = "required" if desc.has_dst else "not allowed"
        raise AsmError(f"{side} {op.name}: destination {need}")
    if op.dst is not None and not op.dst.magic and not 0 <= op.dst.addr < 64:
        raise AsmError(f"rf{op.dst.addr}: register file is rf0..rf63")


def _no_pack(op: AluOp, side: str) -> None:
    if (op.dst is not None and op.dst.pack) or any(s.unpack for s in op.srcs):
        raise AsmError(f"{side} {op.name}: op does not take pack/unpack")


def _encode_add(op: AluOp, rf_mux: dict[int, int]) -> int:
    desc = t.ADD_OPS.get(op.name)
    if desc is None:
        raise AsmError(f"no op '{op.name}' on the add ALU")
    _check_shape(op, desc, "add")
    opcode = desc.opcode
    mux_a = _mux(op.srcs[0], rf_mux) if desc.nsrc >= 1 else desc.a_mux[0]
    mux_b = _mux(op.srcs[1], rf_mux) if desc.nsrc >= 2 else desc.b_mux[0]
    pack = op.dst.pack if op.dst is not None else ""
    a_unpack = op.srcs[0].unpack if desc.nsrc >= 1 else ""
    b_unpack = op.srcs[1].unpack if desc.nsrc >= 2 else ""
    if op.dst is None:
        waddr, magic = t.WADDR_NOP, True
    else:
        waddr, magic = op.dst.addr, op.dst.magic
    word = 0

    if op.name in t.STVPM_WADDR:
        waddr, magic = t.STVPM_WADDR[op.name], False
    elif op.name in t.LDVPM_IN | t.LDVPM_OUT:
        if magic:
            raise AsmError(f"{op.name}: destination must be a register file entry")
        if op.name in t.LDVPM_OUT:
            word |= 1 << t.BIT_MA

    if op.name in t.ADD_FLOAT_BINARY:
        opcode |= _lookup(t.PACK, pack, "output pack") << 4
        ua = _lookup(t.FLOAT32_UNPACK, a_unpack, "float32 unpack")
        ub = _lookup(t.FLOAT32_UNPACK, b_unpack, "float32 unpack")
        ordering = ua * 8 + mux_a > ub * 8 + mux_b
        if op.name in t.ADD_ORDER_HIGH and ua * 8 + mux_a == ub * 8 + mux_b:
            raise AsmError(f"{op.name}: cannot encode {op.name} when both sources are the same")
        if (op.name in t.ADD_ORDER_LOW and ordering) or (
            op.name in t.ADD_ORDER_HIGH and not ordering
        ):
            ua, ub, mux_a, mux_b = ub, ua, mux_b, mux_a
        opcode |= ua << 2 | ub
    elif op.name == "vfpack":
        if pack:
            raise AsmError("vfpack: output pack not allowed")
        if a_unpack == "abs" or b_unpack == "abs":
            raise AsmError("vfpack: abs unpack not allowed")
        ua = _lookup(t.FLOAT32_UNPACK, a_unpack, "float32 unpack")
        ub = _lookup(t.FLOAT32_UNPACK, b_unpack, "float32 unpack")
        opcode = (opcode & ~0xC) | ua << 2
        opcode = (opcode & ~0x3) | ub
    elif op.name in t.ADD_FLOAT_ROUND:
        mux_b |= _lookup(t.PACK, pack, "output pack")
        ua = _lookup(t.FLOAT32_UNPACK, a_unpack, "float32 unpack")
        if ua == 0:
            raise AsmError(f"{op.name}: abs unpack not allowed")
        opcode = (opcode & ~0xC) | ua << 2
    elif op.name in t.ADD_FLOAT_TO_INT:
        if pack:
            raise AsmError(f"{op.name}: output pack not allowed")
        ua = _lookup(t.FLOAT32_UNPACK, a_unpack, "float32 unpack")
        if ua == 0:
            raise AsmError(f"{op.name}: abs unpack not allowed")
        opcode |= ua << 2
    elif op.name in t.ADD_INT_TO_FLOAT:
        if a_unpack:
            raise AsmError(f"{op.name}: input unpack not allowed")
        mux_b |= _lookup(t.PACK, pack, "output pack")
    elif op.name in t.ADD_F16_MINMAX:
        if pack or b_unpack:
            raise AsmError(f"{op.name}: output pack and second-source unpack not allowed")
        opcode |= _lookup(t.FLOAT16_UNPACK, a_unpack, "float16 unpack")
    elif op.name != "nop":
        _no_pack(op, "add")

    if magic and op.name not in t.STVPM_WADDR:
        word |= 1 << t.BIT_MA
    word |= _field(mux_a, t.FIELD_ADD_A, "add mux a")
    word |= _field(mux_b, t.FIELD_ADD_B, "add mux b")
    word |= _field(opcode, t.FIELD_OP_ADD, "add opcode")
    word |= _field(waddr, t.FIELD_WADDR_A, "add waddr")
    return word


def _encode_mul(op: AluOp, rf_mux: dict[int, int]) -> int:
    desc = t.MUL_OPS.get(op.name)
    if desc is None:
        raise AsmError(f"no op '{op.name}' on the mul ALU")
    _check_shape(op, desc, "mul")
    opcode = desc.opcode
    mux_a = _mux(op.srcs[0], rf_mux) if desc.nsrc >= 1 else desc.a_mux[0]
    mux_b = _mux(op.srcs[1], rf_mux) if desc.nsrc >= 2 else desc.b_mux[0]
    pack = op.dst.pack if op.dst is not None else ""
    a_unpack = op.srcs[0].unpack if desc.nsrc >= 1 else ""
    b_unpack = op.srcs[1].unpack if desc.nsrc >= 2 else ""

    if op.name == "fmul":
        opcode += _lookup(t.PACK, pack, "output pack") << 4
        opcode |= _lookup(t.FLOAT32_UNPACK, a_unpack, "float32 unpack") << 2
        opcode |= _lookup(t.FLOAT32_UNPACK, b_unpack, "float32 unpack")
    elif op.name == "fmov":
        packed = _lookup(t.PACK, pack, "output pack")
        opcode |= (packed >> 1) & 1
        mux_b = (packed & 1) << 2
        mux_b |= _lookup(t.FLOAT32_UNPACK, a_unpack, "float32 unpack")
    elif op.name == "vfmul":
        if pack or b_unpack:
            raise AsmError("vfmul: output pack and second-source unpack not allowed")
        packed = _lookup(t.FLOAT16_UNPACK, a_unpack, "float16 unpack")
        opcode = 8 if a_unpack == "swp" else opcode | ((packed + 4) & 7)
    elif op.name != "nop":
        _no_pack(op, "mul")

    if op.dst is None:
        waddr, magic = t.WADDR_NOP, True
    else:
        waddr, magic = op.dst.addr, op.dst.magic
    word = 0
    word |= _field(mux_a, t.FIELD_MUL_A, "mul mux a")
    word |= _field(mux_b, t.FIELD_MUL_B, "mul mux b")
    word |= _field(opcode, t.FIELD_OP_MUL, "mul opcode")
    word |= _field(waddr, t.FIELD_WADDR_M, "mul waddr")
    if magic:
        word |= 1 << t.BIT_MM
    return word


def _encode_flags(add: AluOp, mul: AluOp) -> int:
    ac = _lookup(t.COND, add.cond, "condition") if add.cond else 0
    mc = _lookup(t.COND, mul.cond, "condition") if mul.cond else 0
    apf = _lookup(t.PF, add.pf, "flag push") if add.pf else 0
    mpf = _lookup(t.PF, mul.pf, "flag push") if mul.pf else 0
    auf = _lookup(t.UF, add.uf, "flag update") if add.uf else 0
    muf = _lookup(t.UF, mul.uf, "flag update") if mul.uf else 0
    present = (
        (t.FLAG_AC if ac else 0) | (t.FLAG_MC if mc else 0)
        | (t.FLAG_APF if apf else 0) | (t.FLAG_MPF if mpf else 0)
        | (t.FLAG_AUF if auf else 0) | (t.FLAG_MUF if muf else 0)
    )
    if present not in t.FLAGS_TABLE:
        raise AsmError("this combination of conditions and flags cannot share one instruction")
    bits = t.FLAGS_TABLE[present] | apf | mpf
    if auf:
        bits |= auf - 1 + 4
    if muf:
        bits |= muf - 1 + 4
    if ac:
        bits |= (ac - 1) if bits & (1 << 6) else (ac - 1) << 2
    if mc:
        bits |= (mc - 1) << 4 if bits & (1 << 6) else (mc - 1) << 2
    return bits


def encode_alu(alu: Alu) -> int:
    for s in alu.sigs:
        if s not in t.SIG_NAMES:
            raise AsmError(f"unknown signal '{s}'")
    muxes, rf_mux = _allocate(alu)
    sigs = set(alu.sigs)
    if muxes.small_imm:
        sigs.add("small_imm_b")
    sig = t.SIG_MAP.get(frozenset(sigs))
    if sig is None:
        raise AsmError(f"this signal combination cannot be encoded: {sorted(sigs)}")

    word = _field(sig, t.FIELD_SIG, "sig")
    word |= _field(muxes.raddr_a or 0, t.FIELD_RADDR_A, "raddr_a")
    word |= _field(muxes.raddr_b or 0, t.FIELD_RADDR_B, "raddr_b")
    word |= _encode_add(alu.add, rf_mux)
    word |= _encode_mul(alu.mul, rf_mux)

    addr_sigs = sigs & t.SIG_WITH_ADDR
    if addr_sigs:
        if any((op.cond, op.pf, op.uf) != ("", "", "") for op in (alu.add, alu.mul)):
            raise AsmError(f"conditions and flags not allowed with signal {sorted(addr_sigs)}")
        if alu.sig_dst is None:
            raise AsmError(f"signal {sorted(addr_sigs)} needs a destination")
        if alu.sig_dst.pack:
            raise AsmError("pack not allowed on a signal destination")
        cond = _field(alu.sig_dst.addr, (5, 0), "signal write address")
        if alu.sig_dst.magic:
            cond |= t.COND_SIG_MAGIC_ADDR
    else:
        if alu.sig_dst is not None:
            raise AsmError("signal destination given but no signal takes a destination")
        cond = _encode_flags(alu.add, alu.mul)
    word |= _field(cond, t.FIELD_COND, "cond")
    return word


def encode_branch(br: Branch) -> int:
    cond = _lookup(t.BRANCH_COND, br.cond, "branch condition")
    word = _field(t.BRANCH_SIG, t.FIELD_SIG, "sig")
    if cond:
        word |= _field(2 + (cond - 1), t.FIELD_BRANCH_COND, "branch condition")
    word |= _field(_lookup(t.MSFIGN, br.msfign, "msfign"), t.FIELD_BRANCH_MSFIGN, "msfign")
    word |= _field(br.bdi, t.FIELD_BRANCH_BDI, "bdi")
    if br.ub:
        word |= 1 << t.BIT_BRANCH_UB
        word |= _field(br.bdu, t.FIELD_BRANCH_BDU, "bdu")
    if br.bdi in (t.BDEST_ABS, t.BDEST_REL):
        if not -(1 << 31) <= br.offset < (1 << 32):
            raise AsmError(f"branch offset {br.offset} does not fit in 32 bits")
        offset = br.offset & 0xFFFFFFFF
        if offset & 7:
            raise AsmError(f"branch offset {br.offset} must be a multiple of 8 bytes")
        word |= _field((offset & 0x00FFFFFF) >> 3, t.FIELD_BRANCH_ADDR_LOW, "branch address low")
        word |= _field(offset >> 24, t.FIELD_BRANCH_ADDR_HIGH, "branch address high")
    if br.bdi == t.BDEST_REGFILE or (br.ub and br.bdu == t.BDEST_REGFILE):
        word |= _field(br.raddr_a, t.FIELD_RADDR_A, "raddr_a")
    return word
