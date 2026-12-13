"""V3D 4.2 QPU instruction encoding tables.

Values are taken from Mesa `src/broadcom/qpu/qpu_pack.c`, `qpu_instr.c` and `qpu_instr.h`
(commit cd5f847eca27b2fcca6e736835230616652e987f). Copyright notice of those files:
Copyright (c) 2016 Broadcom, MIT license. No code was copied, only the table values.
"""

from __future__ import annotations

from typing import Final, NamedTuple

# Bit fields of a 64-bit ALU instruction (high bit, low bit).
FIELD_OP_MUL: Final = (63, 58)
FIELD_SIG: Final = (57, 53)
FIELD_COND: Final = (52, 46)
BIT_MM: Final = 45
BIT_MA: Final = 44
FIELD_WADDR_M: Final = (43, 38)
FIELD_WADDR_A: Final = (37, 32)
FIELD_OP_ADD: Final = (31, 24)
FIELD_MUL_B: Final = (23, 21)
FIELD_MUL_A: Final = (20, 18)
FIELD_ADD_B: Final = (17, 15)
FIELD_ADD_A: Final = (14, 12)
FIELD_RADDR_A: Final = (11, 6)
FIELD_RADDR_B: Final = (5, 0)

# Bit fields of a branch instruction.
FIELD_BRANCH_ADDR_LOW: Final = (55, 35)
FIELD_BRANCH_COND: Final = (34, 32)
FIELD_BRANCH_ADDR_HIGH: Final = (31, 24)
FIELD_BRANCH_MSFIGN: Final = (22, 21)
FIELD_BRANCH_BDU: Final = (17, 15)
BIT_BRANCH_UB: Final = 14
FIELD_BRANCH_BDI: Final = (13, 12)
BRANCH_SIG: Final = 16

COND_SIG_MAGIC_ADDR: Final = 1 << 6

# Input mux: r0..r5 are accumulators, A is raddr_a, B is raddr_b (or a small immediate).
MUX_A: Final = 6
MUX_B: Final = 7

# Magic write addresses. Names are spelled exactly as the Mesa disassembler prints them.
# Mesa also prints 44 (TMUHSCM) as "tmuscm", so 44 has no name here, only an alias.
MAGIC_WADDR: Final[dict[str, int]] = {
    "r0": 0, "r1": 1, "r2": 2, "r3": 3, "r4": 4, "r5": 5,
    "-": 6, "tlb": 7, "tlbu": 8, "unifa": 9,
    "tmul": 10, "tmud": 11, "tmua": 12, "tmuau": 13, "vpm": 14, "vpmu": 15,
    "sync": 16, "syncu": 17, "syncb": 18,
    "recip": 19, "rsqrt": 20, "exp": 21, "log": 22, "sin": 23, "rsqrt2": 24,
    "tmuc": 32, "tmus": 33, "tmut": 34, "tmur": 35, "tmui": 36, "tmub": 37,
    "tmudref": 38, "tmuoff": 39, "tmuscm": 40, "tmusf": 41, "tmuslod": 42,
    "tmuhs": 43, "tmuhsf": 45, "tmuhslod": 46, "r5rep": 55,
}
MAGIC_WADDR_ALIASES: Final[dict[str, int]] = {"nop": 6, "tmuhscm": 44}
WADDR_NOP: Final = 6

# Signal set → sig field value (v42 table). rotate and ucb are not accepted: the Mesa v42 disassembler
# does not print them, so they cannot be cross-checked.
SIG_MAP: Final[dict[frozenset[str], int]] = {
    frozenset(): 0,
    frozenset({"thrsw"}): 1,
    frozenset({"ldunif"}): 2,
    frozenset({"thrsw", "ldunif"}): 3,
    frozenset({"ldtmu"}): 4,
    frozenset({"thrsw", "ldtmu"}): 5,
    frozenset({"ldtmu", "ldunif"}): 6,
    frozenset({"thrsw", "ldtmu", "ldunif"}): 7,
    frozenset({"ldvary"}): 8,
    frozenset({"thrsw", "ldvary"}): 9,
    frozenset({"ldvary", "ldunif"}): 10,
    frozenset({"thrsw", "ldvary", "ldunif"}): 11,
    frozenset({"ldunifrf"}): 12,
    frozenset({"thrsw", "ldunifrf"}): 13,
    frozenset({"small_imm_b", "ldvary"}): 14,
    frozenset({"small_imm_b"}): 15,
    frozenset({"ldtlb"}): 16,
    frozenset({"ldtlbu"}): 17,
    frozenset({"wrtmuc"}): 18,
    frozenset({"thrsw", "wrtmuc"}): 19,
    frozenset({"ldvary", "wrtmuc"}): 20,
    frozenset({"thrsw", "ldvary", "wrtmuc"}): 21,
    frozenset({"ldunifa"}): 24,
    frozenset({"ldunifarf"}): 25,
    frozenset({"small_imm_b", "ldtmu"}): 31,
}
# Signals with a write address (Mesa v3d_qpu_sig_writes_address). With such a signal the cond field
# holds the signal address, so no condition or flags can be set.
SIG_WITH_ADDR: Final = frozenset({"ldunifrf", "ldunifarf", "ldvary", "ldtmu", "ldtlb", "ldtlbu"})
SIG_NAMES: Final = frozenset({"thrsw", "ldunif", "ldunifa", "wrtmuc"}) | SIG_WITH_ADDR

# Small immediates: the index goes into raddr_b. 0..15, -16..-1, 2^-8..2^7 (float32 bits).
SMALL_IMMEDIATES: Final[tuple[int, ...]] = (
    tuple(range(16))
    + tuple(v & 0xFFFFFFFF for v in range(-16, 0))
    + tuple(0x3B800000 + i * 0x00800000 for i in range(16))
)

# Conditions (ac/mc): name → enum value (IFA=1).
COND: Final[dict[str, int]] = {"ifa": 1, "ifb": 2, "ifna": 3, "ifnb": 4}
# Flag push (apf/mpf): name → enum value, which is also the encoded value.
PF: Final[dict[str, int]] = {"pushz": 1, "pushn": 2, "pushc": 3}
# Flag update (auf/muf): name → enum value. Order follows the enum in qpu_instr.h (not the name table order).
UF: Final[dict[str, int]] = {
    "andz": 1, "andnz": 2, "nornz": 3, "norz": 4,
    "andn": 5, "andnn": 6, "nornn": 7, "norn": 8,
    "andc": 9, "andnc": 10, "nornc": 11, "norc": 12,
}

# Flag combination → base bits of the cond field (flags_table in v3d_qpu_flags_pack).
FLAG_AC, FLAG_MC, FLAG_APF, FLAG_MPF, FLAG_AUF, FLAG_MUF = 1, 2, 4, 8, 16, 32
FLAGS_TABLE: Final[dict[int, int]] = {
    0: 0,
    FLAG_APF: 0,
    FLAG_AUF: 0,
    FLAG_MPF: 1 << 4,
    FLAG_MUF: 1 << 4,
    FLAG_AC: 1 << 5,
    FLAG_AC | FLAG_MPF: 1 << 5,
    FLAG_MC: (1 << 5) | (1 << 4),
    FLAG_MC | FLAG_APF: (1 << 5) | (1 << 4),
    FLAG_MC | FLAG_AC: 1 << 6,
    FLAG_MC | FLAG_AUF: 1 << 6,
}

# Output pack, input unpack.
PACK: Final[dict[str, int]] = {"": 0, "l": 1, "h": 2}
FLOAT32_UNPACK: Final[dict[str, int]] = {"abs": 0, "": 1, "l": 2, "h": 3}
FLOAT16_UNPACK: Final[dict[str, int]] = {"": 0, "ff": 1, "ll": 2, "hh": 3, "swp": 4}
UNPACK_NAMES: Final = frozenset(FLOAT32_UNPACK) | frozenset(FLOAT16_UNPACK)

# Branches.
BRANCH_COND: Final[dict[str, int]] = {
    "": 0, "a0": 1, "na0": 2, "alla": 3, "anyna": 4, "anya": 5, "allna": 6,
}
MSFIGN: Final[dict[str, int]] = {"": 0, "p": 1, "q": 2}
BDEST_ABS, BDEST_REL, BDEST_LINK_REG, BDEST_REGFILE = 0, 1, 2, 3


class OpDesc(NamedTuple):
    """First value of the opcode field range, and the allowed mux sets for ops distinguished by mux."""

    opcode: int
    b_mux: tuple[int, ...]
    a_mux: tuple[int, ...]
    has_dst: bool
    nsrc: int


_ANY: Final = tuple(range(8))


def _op(opcode: int, dst: bool, nsrc: int, b: tuple[int, ...] = _ANY,
        a: tuple[int, ...] = _ANY) -> OpDesc:
    return OpDesc(opcode, b, a, dst, nsrc)


# add ALU ops (v42_add_ops). opcode is the first value of the range; pack/unpack fill the remaining
# bits. For iid (187, b2, a2), vdwwt in the same Mesa table slot (v3.3+, no end version) matches first,
# so the v42 disassembler reads it back as vdwwt. It cannot pass the mnemonic check, so both are left out.
ADD_OPS: Final[dict[str, OpDesc]] = {
    "fadd": _op(0, True, 2),
    "faddnf": _op(0, True, 2),
    "vfpack": _op(53, True, 2),
    "add": _op(56, True, 2),
    "sub": _op(60, True, 2),
    "fsub": _op(64, True, 2),
    "min": _op(120, True, 2),
    "max": _op(121, True, 2),
    "umin": _op(122, True, 2),
    "umax": _op(123, True, 2),
    "shl": _op(124, True, 2),
    "shr": _op(125, True, 2),
    "asr": _op(126, True, 2),
    "ror": _op(127, True, 2),
    "fmin": _op(128, True, 2),
    "fmax": _op(128, True, 2),
    "vfmin": _op(176, True, 2),
    "and": _op(181, True, 2),
    "or": _op(182, True, 2),
    "xor": _op(183, True, 2),
    "vadd": _op(184, True, 2),
    "vsub": _op(185, True, 2),
    "not": _op(186, True, 1, b=(0,)),
    "neg": _op(186, True, 1, b=(1,)),
    "flapush": _op(186, True, 1, b=(2,)),
    "flbpush": _op(186, True, 1, b=(3,)),
    "flpop": _op(186, True, 1, b=(4,)),
    "recip": _op(186, True, 1, b=(5,)),
    "setmsf": _op(186, True, 1, b=(6,)),
    "setrevf": _op(186, True, 1, b=(7,)),
    "nop": _op(187, False, 0, b=(0,), a=(0,)),
    "tidx": _op(187, True, 0, b=(0,), a=(1,)),
    "eidx": _op(187, True, 0, b=(0,), a=(2,)),
    "lr": _op(187, True, 0, b=(0,), a=(3,)),
    "vfla": _op(187, True, 0, b=(0,), a=(4,)),
    "vflna": _op(187, True, 0, b=(0,), a=(5,)),
    "vflb": _op(187, True, 0, b=(0,), a=(6,)),
    "vflnb": _op(187, True, 0, b=(0,), a=(7,)),
    "fxcd": _op(187, True, 0, b=(1,), a=(0, 1, 2)),
    "xcd": _op(187, True, 0, b=(1,), a=(3,)),
    "fycd": _op(187, True, 0, b=(1,), a=(4, 5, 6)),
    "ycd": _op(187, True, 0, b=(1,), a=(7,)),
    "msf": _op(187, True, 0, b=(2,), a=(0,)),
    "revf": _op(187, True, 0, b=(2,), a=(1,)),
    "sampid": _op(187, True, 0, b=(2,), a=(3,)),
    "barrierid": _op(187, True, 0, b=(2,), a=(4,)),
    "tmuwt": _op(187, True, 0, b=(2,), a=(5,)),
    "vpmwt": _op(187, True, 0, b=(2,), a=(6,)),
    "flafirst": _op(187, True, 0, b=(2,), a=(7,)),
    "flnafirst": _op(187, True, 0, b=(3,), a=(0,)),
    "vpmsetup": _op(187, True, 1, b=(3,)),
    "ldvpmv_in": _op(188, True, 1, b=(0,)),
    "ldvpmv_out": _op(188, True, 1, b=(0,)),
    "ldvpmd_in": _op(188, True, 1, b=(1,)),
    "ldvpmd_out": _op(188, True, 1, b=(1,)),
    "ldvpmp": _op(188, True, 1, b=(2,)),
    "rsqrt": _op(188, True, 1, b=(3,)),
    "exp": _op(188, True, 1, b=(4,)),
    "log": _op(188, True, 1, b=(5,)),
    "sin": _op(188, True, 1, b=(6,)),
    "rsqrt2": _op(188, True, 1, b=(7,)),
    "ldvpmg_in": _op(189, True, 2),
    "ldvpmg_out": _op(189, True, 2),
    "fcmp": _op(192, True, 2),
    "vfmax": _op(240, True, 2),
    "fround": _op(245, True, 1, b=(0, 1, 2)),
    "ftoin": _op(245, True, 1, b=(3,)),
    "ftrunc": _op(245, True, 1, b=(4, 5, 6)),
    "ftoiz": _op(245, True, 1, b=(7,)),
    "ffloor": _op(246, True, 1, b=(0, 1, 2)),
    "ftouz": _op(246, True, 1, b=(3,)),
    "fceil": _op(246, True, 1, b=(4, 5, 6)),
    "ftoc": _op(246, True, 1, b=(7,)),
    "fdx": _op(247, True, 1, b=(0, 1, 2)),
    "fdy": _op(247, True, 1, b=(4, 5, 6)),
    "stvpmv": _op(248, False, 2),
    "stvpmd": _op(248, False, 2),
    "stvpmp": _op(248, False, 2),
    "itof": _op(252, True, 1, b=(0, 1, 2)),
    "clz": _op(252, True, 1, b=(3,)),
    "utof": _op(252, True, 1, b=(4, 5, 6)),
}

# stvpm* are distinguished by the waddr field, ldvpm*_out by the MA bit.
STVPM_WADDR: Final[dict[str, int]] = {"stvpmv": 0, "stvpmd": 1, "stvpmp": 2}
LDVPM_OUT: Final = frozenset({"ldvpmv_out", "ldvpmd_out", "ldvpmg_out"})
LDVPM_IN: Final = frozenset({"ldvpmv_in", "ldvpmd_in", "ldvpmp", "ldvpmg_in"})

# mul ALU ops (v42_mul_ops).
MUL_OPS: Final[dict[str, OpDesc]] = {
    "add": _op(1, True, 2),
    "sub": _op(2, True, 2),
    "umul24": _op(3, True, 2),
    "vfmul": _op(4, True, 2),
    "smul24": _op(9, True, 2),
    "multop": _op(10, True, 2),
    "fmov": _op(14, True, 1),
    "nop": _op(15, False, 0, b=(4,), a=(0,)),
    "mov": _op(15, True, 1, b=(7,)),
    "fmul": _op(16, True, 2),
}

# add ops that take float32 pack/unpack, grouped by how they are handled.
ADD_FLOAT_BINARY: Final = frozenset({"fadd", "faddnf", "fsub", "fmin", "fmax", "fcmp"})
ADD_FLOAT_ROUND: Final = frozenset({"ffloor", "fround", "ftrunc", "fceil", "fdx", "fdy"})
ADD_FLOAT_TO_INT: Final = frozenset({"ftoin", "ftoiz", "ftouz", "ftoc"})
ADD_INT_TO_FLOAT: Final = frozenset({"itof", "utof"})
ADD_F16_MINMAX: Final = frozenset({"vfmin", "vfmax"})
# Op pairs told apart by operand order: the first is encoded with a <= b, the second with a > b.
ADD_ORDER_LOW: Final = frozenset({"fadd", "fmin"})
ADD_ORDER_HIGH: Final = frozenset({"faddnf", "fmax"})
