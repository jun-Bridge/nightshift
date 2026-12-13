"""Elementwise kernels: out = f(in_0, ..., in_{n-1}). Output is fp32.

One template builds every kernel; only the body changes per op. The same kernel handles any shape, broadcast and stride.
- The index space is 3-D (Z, Y, X) with X innermost. Each operand gets byte strides (sz, sy, xs) as uniforms.
  Broadcast is stride 0, so equal shapes, scalar tensors, row/column vectors and transposed inputs all use one kernel.
  The host (plan) collapses the shape to at most 3 dims and splits any remaining leading dims across dispatches.
- Dispatch is (X chunks, Y, Z); the workgroup id is read from the payload rf0 (x | y << 16) and rf2 (z).
  One workgroup covers 16·V·L elements along X. Each iteration loads, computes and stores V vectors (16 lanes each).
  Outstanding loads are V × input count <= 8 words.
- Lanes past the end of X have their TMU address write predicated off (`mov.ifna tmua`, as Mesa handles non-uniform
  flow). Masked lanes still get a value from `ldtmu` (it is not used).
- 1-byte inputs ("u8" for bool/uint8, "s8" for int8) load the 32-bit word holding the byte and extract it by shifting
  (s8 is sign-extended).
- fp16 inputs ("h16") extract the half word the same way and convert to fp32 with `fmov .l`. fp16 output is converted
  with `fmov r3.l` and stored as 16 bits (tmuau plus one config uniform per store) (fp16 mode: math is fp32).
- The body reads the input registers and leaves the result in r3. r0-r2 are body scratch and r4 is the SFU result.
"""

from __future__ import annotations

import math
import struct
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace

from .sgemm import END, FLAGS, Dispatch

WORDS = 8               # outstanding load limit
MAX_X = 1 << 23         # max X per dispatch (lane index × stride is computed with umul24)
MAX_YZ = 65535          # dispatch dimension limit
MAX_L = 64              # max iterations per workgroup
TARGET_WGS = 256        # target workgroup count (8 QPUs × generous margin)
OUT = "r3"


def f32bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


@dataclass(frozen=True)
class Op:
    """inputs: element format per input ("f32" is any 32-bit, "u8"/"s8" are 1 byte, "h16" is fp16, "i64" is two words).
    consts: number of constant uniforms.
    body(input registers, constant registers) -> instruction lines. An i64 input arrives as two registers (low, high).
    With index, the lane's X index is appended. Result goes in r3 (for i64 output the high word is r2).
    out: output format ("f32", "u8", "h16", "i64").
    With single, each iteration loads only one vector (for ops whose body issues more TMU loads, which return in
    order)."""
    inputs: tuple[str, ...]
    consts: int
    body: Callable[[list[str], list[str]], list[str]]
    gather: bool = False    # read input 0's y position from an index tensor (embedding)
    scatter: bool = False   # read the output's y position from an index tensor (index_copy)
    out: str = "f32"
    index: bool = False
    single: bool = False

    @property
    def words(self) -> int:
        return sum(2 if k == "i64" else 1 for k in self.inputs)

    @property
    def vectors(self) -> int:
        return 1 if self.single else WORDS // max(1, self.words)


# 8-bit store config (Mesa nir_to_vir.c: 0xffffff00 | general op 15 << 3 | per-lane | 8BIT_UI). tmuau consumes one each.
CFG_U8_STORE = 0xFFFFFF00 | (15 << 3) | 0x80 | 5
CFG_U16_STORE = 0xFFFFFF00 | (15 << 3) | 0x80 | 6         # 16BIT_UI (fp16 store)
STORE_CFG = {"u8": CFG_U8_STORE, "h16": CFG_U16_STORE}     # narrow stores: tmuau consumes one per store


def _sfu(unit: str, src: str) -> list[str]:
    """Writes to the SFU and waits for the result in r4 (2 instructions between write and r4 read, Mesa qpu_schedule)."""
    return [f"nop ; mov {unit}, {src}", "nop ; nop", "nop ; nop"]


def _sincos(cos: bool) -> Callable[[list[str], list[str]], list[str]]:
    """Same as Mesa ntq_fsincos: y = x/π (+0.5), period p = round(y), flip the sign of sin(π(y-p)) if p is odd.
    Constants: 1/π, 0.5."""
    def body(i: list[str], c: list[str]) -> list[str]:
        lines = [f"nop ; fmul r0, {i[0]}, {c[0]}"]
        if cos:
            lines.append(f"fadd r0, r0, {c[1]} ; nop")
        lines += ["fround r1, r0 ; nop", "fsub r0, r0, r1 ; nop", "nop ; mov sin, r0",
                  "ftoin r1, r1 ; nop", "shl r1, r1, -1 ; nop", "nop ; nop", "xor r3, r4, r1 ; nop"]
        return lines
    return body


GELU_A = (0.254829592, -0.284496736, 1.421413741, -1.453152027, 1.061405429)   # A&S 7.1.26 a1..a5
GELU_P = 0.3275911


def gelu_consts() -> tuple[int, ...]:
    """gelu constant uniforms: 1/√2, p, a1..a5, -log2 e, 1, 0.5, abs mask."""
    return (f32bits(1 / math.sqrt(2)), f32bits(GELU_P), *(f32bits(a) for a in GELU_A),
            f32bits(-math.log2(math.e)), f32bits(1.0), f32bits(0.5), 0x7FFFFFFF)


def _gelu(x: str, c: list[str]) -> list[str]:
    """z = x/√2, a = |z|, t = 1/(1 + p·a), erf(a) = 1 - t·(a1 + t·(a2 + … + t·a5))·2^(-a²·log2 e), sign taken from z."""
    isq2, p, a1, a2, a3, a4, a5, nl2e, one, half, absm = c
    lines = [f"nop ; fmul r0, {x}, {isq2}", f"and r1, r0, {absm} ; nop", f"nop ; fmul r2, r1, {p}",
             f"fadd r2, r2, {one} ; nop"] + _sfu("recip", "r2") + ["nop ; mov r2, r4", f"nop ; fmul r3, r2, {a5}"]
    for a in (a4, a3, a2, a1):
        lines += [f"fadd r3, r3, {a} ; nop", "nop ; fmul r3, r3, r2"]
    lines += ["nop ; fmul r1, r1, r1", f"nop ; fmul r1, r1, {nl2e}"] + _sfu("exp", "r1")
    lines += ["nop ; fmul r3, r3, r4", f"fsub r3, {one}, r3 ; nop",              # erf(|z|)
              f"and r1, r0, {absm} ; nop", "xor r1, r0, r1 ; nop", "xor r3, r3, r1 ; nop",   # sign of z
              f"fadd r3, r3, {one} ; nop", f"nop ; fmul r3, r3, {x}", f"nop ; fmul r3, r3, {half}"]
    return lines


OPS: dict[str, Op] = {
    "copy": Op(("f32",), 0, lambda i, c: [f"nop ; mov r3, {i[0]}"]),
    # fill with one constant (0 for padding, -inf for the max-pool border)
    "fill": Op((), 1, lambda i, c: [f"nop ; mov r3, {c[0]}"]),
    # row gather: out[z, y, :] = W[idx[y], :]. The index is the low word of the int64, clamped to [0, rows - 1]
    # (the device cannot report an out-of-range index as an error, so this only prevents a read fault).
    "embedding": Op(("f32",), 0, lambda i, c: [f"nop ; mov r3, {i[0]}"], gather=True),
    # out[z, idx[y], x] = in[z, y, x] (index_copy's scatter)
    "index_copy": Op(("f32",), 0, lambda i, c: [f"nop ; mov r3, {i[0]}"], scatter=True),
    # flip the sign bit (constant 0x80000000). Unlike fsub(0, x) this preserves -0.
    "neg": Op(("f32",), 1, lambda i, c: [f"xor r3, {i[0]}, {c[0]} ; nop"]),
    "relu": Op(("f32",), 0, lambda i, c: [f"fmax r3, {i[0]}, 0 ; nop"]),
    # constants: lower and upper bounds (0, 6 for ReLU6)
    "hardtanh": Op(("f32",), 2, lambda i, c: [f"fmax r0, {i[0]}, {c[0]} ; nop", f"fmin r3, r0, {c[1]} ; nop"]),
    "square": Op(("f32",), 0, lambda i, c: [f"nop ; fmul r3, {i[0]}, {i[0]}"]),
    "rsqrt": Op(("f32",), 0, lambda i, c: _sfu("rsqrt", i[0]) + ["nop ; mov r3, r4"]),
    # x · 1/(1 + 2^(-x·log2 e)). constants: -log2 e, 1.0
    "silu": Op(("f32",), 2, lambda i, c: [f"nop ; fmul r0, {i[0]}, {c[0]}"] + _sfu("exp", "r0")
               + [f"fadd r0, r4, {c[1]} ; nop"] + _sfu("recip", "r0") + [f"nop ; fmul r3, {i[0]}, r4"]),
    # sigmoid = 1/(1 + 2^(x·(-log2 e))): silu without the final multiply by x
    "sigmoid": Op(("f32",), 2, lambda i, c: [f"nop ; fmul r0, {i[0]}, {c[0]}"] + _sfu("exp", "r0")
                  + [f"fadd r0, r4, {c[1]} ; nop"] + _sfu("recip", "r0") + ["nop ; mov r3, r4"]),
    # gelu (exact, erf): 0.5·x·(1 + erf(x/√2)). erf is Abramowitz-Stegun 7.1.26 (max error 1.5e-7). Consts: GELU_CONSTS
    "gelu": Op(("f32",), 11, lambda i, c: _gelu(i[0], c)),
    "sin": Op(("f32",), 2, _sincos(False)),
    "cos": Op(("f32",), 2, _sincos(True)),
    # a·s + t. constants: s, t. Covers add, multiply and subtract with a scalar.
    "affine": Op(("f32",), 2, lambda i, c: [f"nop ; fmul r0, {i[0]}, {c[0]}", f"fadd r3, r0, {c[1]} ; nop"]),
    # a + alpha·b. constant: alpha (-1 for subtraction)
    "add": Op(("f32", "f32"), 1, lambda i, c: [f"nop ; fmul r0, {i[1]}, {c[0]}", f"fadd r3, {i[0]}, r0 ; nop"]),
    "mul": Op(("f32", "f32"), 0, lambda i, c: [f"nop ; fmul r3, {i[0]}, {i[1]}"]),
    # cond ? a : b. cond is 1 byte (bool)
    "where": Op(("u8", "f32", "f32"), 0, lambda i, c: [
        f"or.pushz r0, {i[0]}, {i[0]} ; nop", f"nop ; mov.ifna r3, {i[1]}", f"nop ; mov.ifa r3, {i[2]}"]),
    # inference batch norm: (x - mean)·rsqrt(var + eps)·w + b. constant: eps
    "batchnorm": Op(("f32",) * 5, 1, lambda i, c: [f"fadd r0, {i[2]}, {c[0]} ; nop"] + _sfu("rsqrt", "r0")[:1]
                    + [f"fsub r1, {i[0]}, {i[1]} ; nop", "nop ; nop", "nop ; fmul r1, r1, r4",
                       f"nop ; fmul r1, r1, {i[3]}", f"fadd r3, r1, {i[4]} ; nop"]),
    # ---- int64 and bool (LLM mask computation). int64 is (low, high) words, bool is a 0/1 byte ----
    "fill64": Op((), 2, lambda i, c: [f"nop ; mov r3, {c[0]}", f"nop ; mov r2, {c[1]}"], out="i64"),
    # arange: start + x·step (24-bit signed multiply, |value| < 2^31). constants: start, step
    "iota64": Op((), 2, lambda i, c: [f"nop ; smul24 r0, {i[0]}, {c[1]}", f"add r3, r0, {c[0]} ; nop",
                                      "asr r2, r3, -1 ; nop"], out="i64", index=True),
    "add64": Op(("i64", "i64"), 0, lambda i, c: _add64(i, sub=False), out="i64"),
    "sub64": Op(("i64", "i64"), 0, lambda i, c: _add64(i, sub=True), out="i64"),
    "eq64": Op(("i64", "i64"), 0, lambda i, c: _eq64(i, ne=False), out="u8"),
    "ne64": Op(("i64", "i64"), 0, lambda i, c: _eq64(i, ne=True), out="u8"),
    "le64": Op(("i64", "i64"), 0, lambda i, c: _le64(i), out="u8"),
    "and8": Op(("u8", "u8"), 0, lambda i, c: [f"and r3, {i[0]}, {i[1]} ; nop"], out="u8"),
    # rotary position embedding (G fuse_rope): inputs are same-half views (first half x0, second half x1, cos, sin).
    # first: x0·cos - x1·sin, second: x1·cos + x0·sin. Same multiply/add rounding as torch's q·cos + rotate_half(q)·sin
    "rope_lo": Op(("f32",) * 4, 0, lambda i, c: [f"nop ; fmul r0, {i[0]}, {i[2]}", f"nop ; fmul r1, {i[1]}, {i[3]}",
                                                 "fsub r3, r0, r1 ; nop"]),
    "rope_hi": Op(("f32",) * 4, 0, lambda i, c: [f"nop ; fmul r0, {i[1]}, {i[2]}", f"nop ; fmul r1, {i[0]}, {i[3]}",
                                                 "fadd r3, r0, r1 ; nop"]),
    # fp16 <-> fp32 (fp16 mode: ops convert to fp32, compute, and convert back). Loads and stores do the conversion
    "h2f": Op(("h16",), 0, lambda i, c: [f"nop ; mov r3, {i[0]}"]),
    "f2h": Op(("f32",), 0, lambda i, c: [f"nop ; mov r3, {i[0]}"], out="h16"),
    # ---- small bool, int64 and compare ops for the generate loop ----
    "or8": Op(("u8", "u8"), 0, lambda i, c: [f"or r3, {i[0]}, {i[1]} ; nop"], out="u8"),
    "not8": Op(("u8",), 0, lambda i, c: [f"xor r3, {i[0]}, 1 ; nop"], out="u8"),          # invert bool (0/1)
    "lt_f32": Op(("f32", "f32"), 0, lambda i, c: [f"fcmp.pushn r0, {i[0]}, {i[1]} ; nop", "nop ; mov r3, 0",
                                                  "nop ; mov.ifa r3, 1"], out="u8"),
    "lt64": Op(("i64", "i64"), 0, lambda i, c: _le64([i[2], i[3], i[0], i[1]]) + ["xor r3, r3, 1 ; nop"], out="u8"),
    "where64": Op(("u8", "i64", "i64"), 0, lambda i, c: [
        f"or.pushz r0, {i[0]}, {i[0]} ; nop", f"nop ; mov.ifna r3, {i[1]}", f"nop ; mov.ifa r3, {i[3]}",
        f"nop ; mov.ifna r2, {i[2]}", f"nop ; mov.ifa r2, {i[4]}"], out="i64"),
    "mul64": Op(("i64", "i64"), 0, lambda i, c: _mul64(i), out="i64"),
    "min64": Op(("i64", "i64"), 0, lambda i, c: _minmax64(i, take_min=True), out="i64"),
    "max64": Op(("i64", "i64"), 0, lambda i, c: _minmax64(i, take_min=False), out="i64"),
    # int64 & bool (0/1): widen the bool to an all-ones mask and AND both words
    "and64_u8": Op(("i64", "u8"), 0, lambda i, c: [f"shl r0, {i[2]}, -1 ; nop", "asr r0, r0, -1 ; nop",
                                                   f"and r3, {i[0]}, r0 ; nop", f"and r2, {i[1]}, r0 ; nop"],
                   out="i64"),
    # int64 -> fp32: (high + top bit of low)·2^32 + low (signed). In int32 range the high term is 0, so one rounding
    # makes it exact (converting low as unsigned first turns -5 into 2^32-5 -> 2^32). constant: 2^32 (float)
    "i64_to_f32": Op(("i64",), 1, lambda i, c: [f"shr r0, {i[0]}, -1 ; nop", f"add r0, {i[1]}, r0 ; nop",
                                                "itof r0, r0 ; nop", f"nop ; fmul r0, r0, {c[0]}",
                                                f"itof r1, {i[0]} ; nop", "fadd r3, r1, r0 ; nop"]),
    # x[i0, i1] (x is 2-D int64; negative indices add the length, out-of-range ones clamp to the end).
    # constants: x address, row bytes, column bytes, rows, columns
    "index2_64": Op(("i64", "i64"), 5, lambda i, c: _index2(i, c), out="i64", single=True),
    # ---- int8 math (quantize) ----
    # q = ftoin(min(max(x·(1/s) + zp, -128), 127)): nearest integer (ties to even), stored as an int8 byte
    # (asymmetric, zero point zp). constants: 1/s, zp (fp32), -128, 127
    "quant_i8": Op(("f32",), 4, lambda i, c: [f"nop ; fmul r0, {i[0]}, {c[0]}", f"fadd r0, r0, {c[1]} ; nop",
                                              f"fmax r0, r0, {c[2]} ; nop", f"fmin r0, r0, {c[3]} ; nop",
                                              "ftoin r3, r0 ; nop"], out="u8"),
    # int8 weight -> fp32: itof(w)·scale
    "dequant8": Op(("s8", "f32"), 0, lambda i, c: [f"itof r0, {i[0]} ; nop", f"nop ; fmul r3, r0, {i[1]}"]),
}


def _add64(i: list[str], sub: bool) -> list[str]:
    """64-bit add/sub. Carry (borrow) = top-bit formula: add (a&b | (a|b)&~s) >> 31, sub (~a&b | (~a|b)&d) >> 31."""
    alo, ahi, blo, bhi = i
    if not sub:
        return [f"add r3, {alo}, {blo} ; nop", f"and r0, {alo}, {blo} ; nop", f"or r1, {alo}, {blo} ; nop",
                "not r2, r3 ; nop", "and r1, r1, r2 ; nop", "or r0, r0, r1 ; nop", "shr r0, r0, -1 ; nop",
                f"add r2, {ahi}, {bhi} ; nop", "add r2, r2, r0 ; nop"]
    return [f"sub r3, {alo}, {blo} ; nop", f"not r0, {alo} ; nop", f"and r1, r0, {blo} ; nop",
            f"or r0, r0, {blo} ; nop", "and r0, r0, r3 ; nop", "or r0, r0, r1 ; nop", "shr r0, r0, -1 ; nop",
            f"sub r2, {ahi}, {bhi} ; nop", "sub r2, r2, r0 ; nop"]


def _eq64(i: list[str], ne: bool) -> list[str]:
    alo, ahi, blo, bhi = i
    yes, no = (0, 1) if ne else (1, 0)
    return [f"xor r0, {alo}, {blo} ; nop", f"xor r1, {ahi}, {bhi} ; nop", "or.pushz r0, r0, r1 ; nop",
            f"nop ; mov r3, {no}", f"nop ; mov.ifa r3, {yes}"]


def _le64(i: list[str]) -> list[str]:
    """Signed 64-bit a <= b: compare the high words (signed) if they differ, else the low words (unsigned)."""
    alo, ahi, blo, bhi = i
    return [f"min r0, {ahi}, {bhi} ; nop", f"sub.pushz r0, r0, {ahi} ; nop",       # A = ahi <= bhi
            "nop ; mov r3, 0", "nop ; mov.ifa r3, 1",
            f"sub.pushz r0, {ahi}, {bhi} ; nop",                                    # A = high words equal
            f"umin r1, {alo}, {blo} ; nop", f"sub.pushz r1, r1, {alo} ; nop",       # A = alo <= blo, B = high equal
            "nop ; mov r2, 0", "nop ; mov.ifa r2, 1", "nop ; mov.ifb r3, r2"]


def _mul64(i: list[str]) -> list[str]:
    """Low 64 bits of a 64-bit product (sign-independent). Reuses the input registers as scratch (they are reloaded
    per vector). Low 32 bits of a cross term: x·y mod 2^32 = umul24(x, y) + (umul24(x>>24, y) + umul24(x, y>>24))<<24.
    64-bit product of the low words: split into 16-bit halves, four umul24 (each product fits exactly in 32 bits)."""
    a, ah, b, bh = i
    out = []
    for x, y in ((a, bh), (ah, b)):                             # r0 += low32(x·y)
        first = x == a
        out += [f"nop ; umul24 {'r0' if first else 'r1'}, {x}, {y}"] + ([] if first else ["add r0, r0, r1 ; nop"])
        out += [f"shr r1, {x}, -8 ; nop", f"nop ; umul24 r1, r1, {y}", "shl r1, r1, -8 ; nop", "add r0, r0, r1 ; nop",
                f"shr r1, {y}, -8 ; nop", f"nop ; umul24 r1, {x}, r1", "shl r1, r1, -8 ; nop", "add r0, r0, r1 ; nop"]
    out += [f"nop ; mov {ah}, r0",                                                  # ah = cross terms
            f"shr {bh}, {b}, -16 ; nop", f"shl r2, {b}, -16 ; nop", "shr r2, r2, -16 ; nop",   # bh = b1, r2 = b0
            f"shr r1, {a}, -16 ; nop", f"shl r0, {a}, -16 ; nop", "shr r0, r0, -16 ; nop",     # r1 = a1, r0 = a0
            f"nop ; umul24 {b}, r1, {bh}", "nop ; umul24 r1, r1, r2",                         # b = p11, r1 = p10
            f"nop ; umul24 {bh}, r0, {bh}", "nop ; umul24 r0, r0, r2",                        # bh = p01, r0 = p00
            "shr r2, r0, -16 ; nop",                                                          # t = p00>>16
            f"shl r3, {bh}, -16 ; nop", "shr r3, r3, -16 ; nop", "add r2, r2, r3 ; nop",       # + p01 & 0xffff
            "shl r3, r1, -16 ; nop", "shr r3, r3, -16 ; nop", "add r2, r2, r3 ; nop",          # + p10 & 0xffff
            f"shr r3, {bh}, -16 ; nop", f"add {a}, {b}, r3 ; nop",                             # high = p11 + p01>>16
            "shr r3, r1, -16 ; nop", f"add {a}, {a}, r3 ; nop",                                # + p10>>16
            "shr r3, r2, -16 ; nop", f"add {a}, {a}, r3 ; nop", f"add {a}, {a}, {ah} ; nop",   # + t>>16 + cross terms
            "shl r3, r0, -16 ; nop", "shr r3, r3, -16 ; nop", "shl r1, r2, -16 ; nop",          # lo = t<<16 | p00&0xffff
            "or r3, r3, r1 ; nop", f"nop ; mov r2, {a}"]
    return out


def _minmax64(i: list[str], take_min: bool) -> list[str]:
    """Signed 64-bit min/max: selects with a <= b (_le64). Result low in r3, high in r2."""
    alo, ahi, blo, bhi = i
    keep_a, take_b = (".ifna", ".ifa") if take_min else (".ifa", ".ifna")     # A = a > b (le64 gave 0)
    return _le64(i) + ["or.pushz r0, r3, r3 ; nop",
                       f"nop ; mov{keep_a} r3, {alo}", f"nop ; mov{take_b} r3, {blo}",
                       f"nop ; mov{keep_a} r2, {ahi}", f"nop ; mov{take_b} r2, {bhi}"]


def _index2(i: list[str], c: list[str]) -> list[str]:
    i0, _, i1, _ = i
    xb, s0, s1, n0, n1 = c
    lines = []
    for idx, stride, size, dst in ((i0, s0, n0, "r2"), (i1, s1, n1, "r0")):
        lines += [f"nop ; mov r0, {idx}", "or.pushn r1, r0, r0 ; nop", f"add.ifa r0, r0, {size} ; nop",
                  f"sub r1, {size}, 1 ; nop", "umin r0, r0, r1 ; nop", f"nop ; umul24 {dst}, r0, {stride}"]
    lines += ["add r0, r0, r2 ; nop", f"add r0, r0, {xb} ; nop", "nop ; mov tmua, r0", "add tmua, r0, 4 ; nop",
              "nop ; nop ; ldtmu.r3", "nop ; nop ; ldtmu.r2"]
    return lines


class _Regs:
    """Allocates rf numbers. rf0 (workgroup x, y) and rf2 (z) hold the payload, so they are left alone until read."""

    def __init__(self) -> None:
        self.free = [r for r in range(1, 64) if r != 2]

    def take(self) -> str:
        return f"rf{self.free.pop(0)}"


def _mul32(dst: str, a16: str, b: str) -> list[str]:
    """dst = a16 · b (a16 < 2^16, b is 32-bit). umul24 takes only 24-bit operands, so b is split into two 16-bit halves.
    Uses r0 and r1."""
    return ["shr r0, " + b + ", -16 ; nop", f"nop ; umul24 r0, {a16}, r0", "shl r1, r0, -16 ; nop",
            f"shl r0, {b}, -16 ; nop", "shr r0, r0, -16 ; nop", f"nop ; umul24 r0, {a16}, r0",
            f"add {dst}, r1, r0 ; nop"]


# ---- fp16 variants: storage is fp16, math is fp32 ----
# One value per lane (name_h): inputs extract a half word, output is a 16-bit store. Accepts any stride or alignment.
# Two X neighbors per lane (name_h2_mode): load two fp16 from one 32-bit word (low is the earlier element), compute
# both, pack with vfpack (a -> low, b -> high, measured) and store one word. Mode per input is p (fp16 contiguous
# along X, word aligned) or b (one value broadcast along X, same for both). Output is always p.
HALF_OPS = ("copy", "neg", "relu", "hardtanh", "square", "rsqrt", "silu", "sigmoid", "gelu", "sin", "cos", "affine",
            "add", "mul", "batchnorm", "rope_lo", "rope_hi")
PAIR_MODES: dict[str, tuple[str, ...]] = {n: ("p",) for n in HALF_OPS if len(OPS[n].inputs) == 1}
PAIR_MODES.update({"add": ("pp", "pb", "bp"), "mul": ("pp", "pb", "bp"), "batchnorm": ("pbbbb",),
                   "rope_lo": ("pppp",), "rope_hi": ("pppp",)})
for _n in HALF_OPS:
    OPS[_n + "_h"] = replace(OPS[_n], inputs=("h16",) * len(OPS[_n].inputs), out="h16")
OPS["fill_h"] = Op((), 1, lambda i, c: [f"nop ; mov r3, {c[0]}"], out="h16")     # constant is fp32 bits
OPS["where_h"] = replace(OPS["where"], inputs=("u8", "h16", "h16"), out="h16")


def pair_name(name: str, mode: str) -> str:
    return f"{name}_h2_{mode}"


def source_pair(name: str, mode: str) -> str:
    """Pair variant of name (HALF_OPS). uniforms: X (pair count), L, 16·V·L, per operand (inputs, then output)
    [address, sz, sy, pair stride, 16·pair stride], constants. A p operand has pair stride 4 and is word aligned; b has
    pair stride 0 (the half word to extract comes from the low 2 bits of the address)."""
    op = OPS[name]
    n = len(op.inputs)
    if mode not in PAIR_MODES[name] or len(mode) != n:
        raise ValueError(f"{name}: pair mode {mode}")
    v_count = WORDS // n
    rg = _Regs()
    z, y, wx, xi, tmp = rg.take(), rg.take(), rg.take(), rg.take(), rg.take()
    lines = ["shl r0, rf2, -16 ; nop", f"shr {z}, r0, -16 ; nop", f"shr {y}, rf0, -16 ; nop",
             "shl r0, rf0, -16 ; nop", f"shr {wx}, r0, -16 ; nop"]
    x_len, loop, remr, remw = rg.take(), rg.take(), rg.take(), rg.take()
    lines += [f"nop ; nop ; ldunifrf.{x_len}", f"nop ; nop ; ldunifrf.{loop}", f"nop ; nop ; ldunifrf.{tmp}",
              f"nop ; umul24 r0, {wx}, {tmp}", "eidx r1 ; nop", f"add {xi}, r0, r1 ; nop",
              f"sub r0, {x_len}, {xi} ; nop", f"add {remr}, r0, 15 ; nop", f"add {remw}, r0, 15 ; nop"]
    addr, step = [], []
    for j in range(n + 1):
        a, st = rg.take(), rg.take()
        addr.append(a)
        step.append(st)
        lines.append(f"nop ; nop ; ldunifrf.{a}")
        for coord in (z, y):
            lines += [f"nop ; nop ; ldunifrf.{tmp}"] + _mul32("r2", coord, tmp) + [f"add {a}, {a}, r2 ; nop"]
        lines += [f"nop ; nop ; ldunifrf.{tmp}", f"nop ; umul24 r2, {xi}, {tmp}", f"add {a}, {a}, r2 ; nop",
                  f"nop ; nop ; ldunifrf.{st}"]
    consts = [rg.take() for _ in range(op.consts)]
    lines += [f"nop ; nop ; ldunifrf.{c}" for c in consts]
    vals = [[rg.take() for _ in range(n)] for _ in range(v_count)]
    los = [[rg.take() for _ in range(n)] for _ in range(v_count)]
    his = [[rg.take() for _ in range(n)] for _ in range(v_count)]
    keep = rg.take()
    lines.append("loop:")
    for v in range(v_count):
        lines.append(f"add.pushn {remr}, {remr}, -16 ; nop")     # A = this vector's lane is past X
        for j in range(n):
            if mode[j] == "p":
                lines.append(f"add {addr[j]}, {addr[j]}, {step[j]} ; mov.ifna tmua, {addr[j]}")
            else:                                               # b: stride 0, so the address does not move
                lines += [f"and r0, {addr[j]}, -4 ; nop", "nop ; mov.ifna tmua, r0"]
    for v in range(v_count):
        for j in range(n):
            val, lo, hi = vals[v][j], los[v][j], his[v][j]
            lines.append(f"nop ; nop ; ldtmu.{val}")
            if mode[j] == "p":
                lines += [f"nop ; fmov {lo}, {val}.l", f"nop ; fmov {hi}, {val}.h"]
            else:
                lines += [f"and r1, {addr[j]}, 3 ; nop", "shl r1, r1, 3 ; nop", f"shr r0, {val}, r1 ; nop",
                          f"nop ; fmov {lo}, r0.l", f"nop ; mov {hi}, {lo}"]
        lines += op.body(los[v], consts) + [f"nop ; mov {keep}, {OUT}"]
        lines += op.body(his[v], consts) + [f"vfpack {OUT}, {keep}, {OUT} ; nop"]
        lines.append(f"add.pushn {remw}, {remw}, -16 ; mov tmud, {OUT}")
        lines.append(f"add {addr[n]}, {addr[n]}, {step[n]} ; mov.ifna tmua, {addr[n]}")
    lines += [f"sub.pushz {loop}, {loop}, 1 ; nop", "b.anyna loop", "nop ; nop", "nop ; nop", "nop ; nop",
              "tmuwt - ; nop"]
    return "\n".join(lines) + "\n" + END


def source(name: str) -> str:
    """uniforms: X, L, 16·V·L, (for gather/scatter: index address, index stride, last row number), per operand
    (inputs, then output) [address, sz, sy, xs, 16·xs], constants. For gather's input 0 and scatter's output, sy is
    the row size in bytes (the indexed row replaces y)."""
    op = OPS[name]
    n, v_count = len(op.inputs), op.vectors
    rg = _Regs()
    z, y, wx, xi, tmp = rg.take(), rg.take(), rg.take(), rg.take(), rg.take()
    lines = ["shl r0, rf2, -16 ; nop", f"shr {z}, r0, -16 ; nop", f"shr {y}, rf0, -16 ; nop",
             "shl r0, rf0, -16 ; nop", f"shr {wx}, r0, -16 ; nop"]
    x_len, loop, remr, remw = rg.take(), rg.take(), rg.take(), rg.take()
    lines += [f"nop ; nop ; ldunifrf.{x_len}", f"nop ; nop ; ldunifrf.{loop}", f"nop ; nop ; ldunifrf.{tmp}",
              f"nop ; umul24 r0, {wx}, {tmp}", "eidx r1 ; nop", f"add {xi}, r0, r1 ; nop",
              f"sub r0, {x_len}, {xi} ; nop", f"add {remr}, r0, 15 ; nop", f"add {remw}, r0, 15 ; nop"]
    row = ""
    indexed = 0 if op.gather else n if op.scatter else -1     # operand whose y is replaced by the indexed row
    if indexed >= 0:
        row = rg.take()
        lines += [f"nop ; nop ; ldunifrf.{row}", f"nop ; nop ; ldunifrf.{tmp}"]
        lines += _mul32("r2", y, tmp)
        lines += [f"add r2, {row}, r2 ; nop", "nop ; mov tmua, r2", f"nop ; nop ; ldunifrf.{tmp}",
                  "nop ; nop ; ldtmu.r2", f"umin {row}, r2, {tmp} ; nop"]
    addr, step = [], []
    for j in range(n + 1):
        a, s = rg.take(), rg.take()
        addr.append(a)
        step.append(s)
        lines.append(f"nop ; nop ; ldunifrf.{a}")
        for coord in (z, y):
            lines.append(f"nop ; nop ; ldunifrf.{tmp}")
            if j == indexed and coord == y:
                lines.append(f"nop ; umul24 r2, {row}, {tmp}")
            else:
                lines += _mul32("r2", coord, tmp)
            lines.append(f"add {a}, {a}, r2 ; nop")
        lines += [f"nop ; nop ; ldunifrf.{tmp}", f"nop ; umul24 r2, {xi}, {tmp}", f"add {a}, {a}, r2 ; nop",
                  f"nop ; nop ; ldunifrf.{s}"]
    consts = [rg.take() for _ in range(op.consts)]
    lines += [f"nop ; nop ; ldunifrf.{c}" for c in consts]
    vals = [[(rg.take(), rg.take()) if op.inputs[j] == "i64" else rg.take() for j in range(n)]
            for _ in range(v_count)]
    shifts = [[rg.take() if op.inputs[j] in ("u8", "s8", "h16") else "" for j in range(n)] for _ in range(v_count)]
    xcur = c16 = ""
    if op.index:
        xcur, c16 = rg.take(), rg.take()
        lines += [f"nop ; mov {xcur}, {xi}", "nop ; mov r0, 8", f"shl {c16}, r0, 1 ; nop"]

    lines.append("loop:")
    for v in range(v_count):
        lines.append(f"add.pushn {remr}, {remr}, -16 ; nop")     # A = this vector's lane is past X
        for j in range(n):
            if op.inputs[j] in ("u8", "s8", "h16"):
                lines += [f"and r0, {addr[j]}, -4 ; nop", f"and r1, {addr[j]}, 3 ; nop",
                          f"shl {shifts[v][j]}, r1, 3 ; nop",
                          f"add {addr[j]}, {addr[j]}, {step[j]} ; mov.ifna tmua, r0"]
            elif op.inputs[j] == "i64":
                lines += [f"nop ; mov.ifna tmua, {addr[j]}", f"add.ifna tmua, {addr[j]}, 4 ; nop",
                          f"add {addr[j]}, {addr[j]}, {step[j]} ; nop"]
            else:
                lines.append(f"add {addr[j]}, {addr[j]}, {step[j]} ; mov.ifna tmua, {addr[j]}")
    for v in range(v_count):
        regs: list[str] = []
        for j in range(n):
            val = vals[v][j]
            if isinstance(val, tuple):
                lines += [f"nop ; nop ; ldtmu.{val[0]}", f"nop ; nop ; ldtmu.{val[1]}"]
                regs += list(val)
                continue
            lines.append(f"nop ; nop ; ldtmu.{val}")
            if op.inputs[j] in ("u8", "s8"):
                ext = "asr" if op.inputs[j] == "s8" else "shr"
                lines += [f"shr r0, {val}, {shifts[v][j]} ; nop", "shl r0, r0, -8 ; nop",
                          f"{ext} {val}, r0, -8 ; nop"]
            elif op.inputs[j] == "h16":                         # half word (shift 0 or 16) to fp32
                lines += [f"shr r0, {val}, {shifts[v][j]} ; nop", f"nop ; fmov {val}, r0.l"]
            regs.append(val)
        lines += op.body(regs + ([xcur] if op.index else []), consts)
        if op.out == "h16":
            lines.append(f"nop ; fmov {OUT}.l, {OUT}")
        lines.append(f"add.pushn {remw}, {remw}, -16 ; mov tmud, {OUT}")
        if op.out in STORE_CFG:
            lines.append(f"add {addr[n]}, {addr[n]}, {step[n]} ; mov.ifna tmuau, {addr[n]}")
        elif op.out == "i64":
            lines += [f"nop ; mov.ifna tmua, {addr[n]}", "nop ; mov tmud, r2", f"add.ifna tmua, {addr[n]}, 4 ; nop",
                      f"add {addr[n]}, {addr[n]}, {step[n]} ; nop"]
        else:
            lines.append(f"add {addr[n]}, {addr[n]}, {step[n]} ; mov.ifna tmua, {addr[n]}")
        if op.index:
            lines.append(f"add {xcur}, {xcur}, {c16} ; nop")
    lines += [f"sub.pushz {loop}, {loop}, 1 ; nop", "b.anyna loop", "nop ; nop", "nop ; nop", "nop ; nop",
              "tmuwt - ; nop"]
    return "\n".join(lines) + "\n" + END


# ---- host side: shape collapsing and dispatch ----

@dataclass(frozen=True)
class Operand:
    """Device address and byte strides matching the output shape (0 for broadcast dims)."""
    addr: int
    strides: tuple[int, ...]


def collapse(shape: tuple[int, ...], strides: list[tuple[int, ...]]) -> tuple[list[int], list[list[int]]]:
    """Drops size-1 dims and merges adjacent dims that are contiguous in every operand."""
    dims = [d for d in range(len(shape)) if shape[d] != 1]
    out_shape: list[int] = []
    out_strides: list[list[int]] = [[] for _ in strides]
    for d in dims:
        if out_shape and all(st[-1] == s[d] * shape[d] for st, s in zip(out_strides, strides)):
            out_shape[-1] *= shape[d]
            for st, s in zip(out_strides, strides):
                st[-1] = s[d]
            continue
        out_shape.append(shape[d])
        for st, s in zip(out_strides, strides):
            st.append(s[d])
    return out_shape, out_strides


def _blocks(shape: list[int], bases: list[int], strides: list[list[int]]) -> Iterator[tuple[list[int], list[int],
                                                                                          list[list[int]]]]:
    """Splits leading dims beyond 3 (Z, Y, X) and dims over the limits; yields (shape, addresses, strides) per block."""
    if len(shape) > 3:
        for i in range(shape[0]):
            yield from _blocks(shape[1:], [b + i * s[0] for b, s in zip(bases, strides)], [s[1:] for s in strides])
        return
    shape = [1] * (3 - len(shape)) + shape
    strides = [[0] * (3 - len(s)) + s for s in strides]
    limits = (MAX_YZ, MAX_YZ, MAX_X)
    for d in range(3):
        if shape[d] > limits[d]:
            for i0 in range(0, shape[d], limits[d]):
                part = shape.copy()
                part[d] = min(limits[d], shape[d] - i0)
                yield from _blocks(part, [b + i0 * s[d] for b, s in zip(bases, strides)], strides)
            return
    yield shape, bases, strides


def plan(name: str, shape: tuple[int, ...], out: Operand, ins: list[Operand],
         consts: tuple[int, ...] = ()) -> list[Dispatch]:
    """Dispatch list for op name over output shape. consts are 32-bit values (floats via f32bits)."""
    op = OPS[name] if name in OPS else PAIR_OPS[name]
    if op.gather or op.scatter:
        raise ValueError(f"{name} is built with plan_embedding or plan_index_copy")
    if len(ins) != len(op.inputs) or len(consts) != op.consts:
        raise ValueError(f"{name}: needs {len(op.inputs)} inputs and {op.consts} constants")
    if any(s < 0 or s >= 1 << 24 for o in [*ins, out] for s in o.strides):
        raise ValueError("strides must be at least 0 and less than 2^24 bytes")
    if math.prod(shape) == 0:
        return []
    cshape, cstrides = collapse(tuple(shape), [o.strides for o in [*ins, out]])
    vec = 16 * op.vectors
    out_list = []
    for (zn, yn, xn), bases, strides in _blocks(cshape or [1], [o.addr for o in [*ins, out]],
                                                cstrides if cshape else [[0] for _ in cstrides]):
        chunks = -(-xn // vec)
        lpw = max(1, min(MAX_L, chunks, -(-chunks * yn * zn // TARGET_WGS)))
        lpw = max(lpw, -(-chunks // MAX_YZ))
        wgx = -(-chunks // lpw)
        uni = [xn, lpw, vec * lpw]
        for b, (sz, sy, sx) in zip(bases, strides):
            uni += [b, sz, sy, sx, 16 * sx]
        tail = [STORE_CFG[op.out]] * (lpw * op.vectors) if op.out in STORE_CFG else []
        out_list.append(Dispatch((wgx, yn, zn), 16, 16, FLAGS, uni + list(consts) + tail))
    if op.index and len(out_list) > 1:
        raise ValueError(f"{name}: ops that use the index accept only one block (1-D, at most 2^23)")
    return out_list


# planning shape of the pair variants: inputs/outputs are 32-bit words, as in the fp32 op (same vectors per iteration)
PAIR_OPS = {pair_name(n, m): OPS[n] for n, ms in PAIR_MODES.items() for m in ms}

Step = tuple[str, list[Dispatch]]


def plan_half(name: str, shape: tuple[int, ...], out: Operand, ins: list[Operand],
              consts: tuple[int, ...] = ()) -> list[Step]:
    """fp16 plan: out and ins have byte strides of fp16 elements. If the collapsed X has stride 2 (contiguous fp16) in
    the output and p inputs, is word aligned, and the input modes are in PAIR_MODES, issues X//2 pairs with the pair
    variant, plus the last element of each row with the single-value variant when X is odd. Otherwise everything uses
    the single-value variant (name_h). Constants are fp32 bits (math is fp32)."""
    if math.prod(shape) == 0:
        return []
    hname = name + "_h"
    if hname not in OPS:
        raise ValueError(f"{name}: no fp16 variant")
    modes = PAIR_MODES.get(name, ())
    cshape, cstr = collapse(tuple(shape), [o.strides for o in [*ins, out]])
    if modes and cshape and cshape[-1] >= 2 and cstr[-1][-1] == 2:
        xs = [st[-1] for st in cstr[:-1]]
        mode = "".join("p" if x == 2 else "b" if x == 0 else "?" for x in xs)

        def aligned(o: Operand, st: list[int]) -> bool:
            return o.addr % 4 == 0 and all(v % 4 == 0 for v in st[:-1])

        if mode in modes and aligned(out, cstr[-1]) and \
                all(aligned(o, st) for o, st, m in zip(ins, cstr, mode) if m == "p"):
            x = cshape[-1]
            pshape = tuple(cshape[:-1]) + (x // 2,)
            pins = [Operand(o.addr, tuple(st[:-1]) + (4 if m == "p" else 0,)) for o, st, m in zip(ins, cstr, mode)]
            pout = Operand(out.addr, tuple(cstr[-1][:-1]) + (4,))
            pn = pair_name(name, mode)
            steps: list[Step] = [(source_pair(name, mode), plan(pn, pshape, pout, pins, consts))]
            if x % 2:                                       # last element of each row
                tshape = tuple(cshape[:-1]) + (1,)
                tins = [Operand(o.addr + (x - 1) * st[-1], tuple(st)) for o, st in zip(ins, cstr[:-1])]
                tout = Operand(out.addr + (x - 1) * 2, tuple(cstr[-1]))
                steps.append((source(hname), plan(hname, tshape, tout, tins, consts)))
            return steps
    return [(source(hname), plan(hname, shape, out, ins, consts))]


def contiguous_strides(shape: tuple[int, ...], elem: int = 4) -> tuple[int, ...]:
    out, acc = [], elem
    for d in reversed(shape):
        out.append(acc)
        acc *= d
    return tuple(reversed(out))


def plan_upsample(src: Operand, shape: tuple[int, ...], sh: int, sw: int, out: int) -> list[Dispatch]:
    """Nearest-neighbor integer upsample: src [N, C, H, W] (byte strides) into contiguous out [N, C, H·sh, W·sw].
    Views the output as strides in (sh, sw, N, C, H, W) order and broadcasts the input with stride 0, so one copy
    does it. With contiguous input N·C·H collapses into one dim and there are about sh dispatches (N·C·H in plain
    output order). Collapses first (dropping size-1 dims too) so the stride limit (2^24) check does not see the raw
    shape."""
    cshape, dst, srcv = _upsample_view(src, shape, sh, sw, out, 4)
    return plan("copy", cshape, dst, [srcv])


def _upsample_view(src: Operand, shape: tuple[int, ...], sh: int, sw: int, out: int, es: int
                   ) -> tuple[tuple[int, ...], Operand, Operand]:
    """Collapsed (shape, output, input) view for plan_upsample. es is the element size in bytes."""
    n, c, h, w = shape
    ho, wo = h * sh, w * sw
    sn, sc, sy, sx = src.strides
    dims = [(sh, 0, wo * es), (sw, 0, es), (n, sn, c * ho * wo * es), (c, sc, ho * wo * es), (h, sy, sh * wo * es),
            (w, sx, sw * es)]
    cshape, (cs, co) = collapse(tuple(d[0] for d in dims), [tuple(d[1] for d in dims), tuple(d[2] for d in dims)])
    return tuple(cshape), Operand(out, tuple(co)), Operand(src.addr, tuple(cs))


def plan_upsample_half(src: Operand, shape: tuple[int, ...], sh: int, sw: int, out: int) -> list[Step]:
    """fp16 variant of plan_upsample: the same view with an fp16 copy."""
    cshape, dst, srcv = _upsample_view(src, shape, sh, sw, out, 2)
    return plan_half("copy", cshape, dst, [srcv])


def plan_cat(out_addr: int, parts: list[tuple[Operand, tuple[int, ...]]], dim: int) -> list[Dispatch]:
    """Concatenates parts (operand, shape) along dim into a contiguous output. One copy per part (written with output
    strides). Assumes 32-bit elements; int64 is treated as two 32-bit words by appending 2 to the shape."""
    shape = list(parts[0][1])
    shape[dim] = sum(p[1][dim] for p in parts)
    ostr = contiguous_strides(tuple(shape))
    out_list, off = [], 0
    for operand, pshape in parts:
        out_list += plan("copy", pshape, Operand(out_addr + off * ostr[dim], ostr), [operand])
        off += pshape[dim]
    return out_list


def plan_cat_half(out_addr: int, parts: list[tuple[Operand, tuple[int, ...]]], dim: int) -> list[Step]:
    """fp16 variant of plan_cat: an fp16 copy per part (contiguous parts use the pair variant)."""
    shape = list(parts[0][1])
    shape[dim] = sum(p[1][dim] for p in parts)
    ostr = contiguous_strides(tuple(shape), 2)
    steps: list[Step] = []
    off = 0
    for operand, pshape in parts:
        steps += plan_half("copy", pshape, Operand(out_addr + off * ostr[dim], ostr), [operand])
        off += pshape[dim]
    return steps


def plan_index_copy(dst: int, dst_z: int, dst_row: int, rows: int, src: int, src_z: int, src_row: int, outer: int,
                    count: int, inner: int, idx: int) -> list[Dispatch]:
    """dst[z, idx[i], :] = src[z, i, :] (z < outer, i < count, inner contiguous fp32 per row). Strides in bytes; idx is
    count contiguous int64, out-of-range values clamp to rows - 1."""
    if inner >= MAX_X or rows >= 1 << 24 or max(dst_row, src_row, dst_z, src_z) >= 1 << 24:
        raise ValueError("index_copy: rows < 2^24, strides < 2^24 bytes")
    vec = 16 * OPS["index_copy"].vectors
    chunks = -(-inner // vec)
    out_list = []
    for i0 in range(0, count, MAX_YZ):
        yn = min(MAX_YZ, count - i0)
        for z0 in range(0, outer, MAX_YZ):
            zn = min(MAX_YZ, outer - z0)
            lpw = max(1, min(MAX_L, chunks, -(-chunks * yn * zn // TARGET_WGS)))
            uni = [inner, lpw, vec * lpw, idx + 8 * i0, 8, rows - 1,
                   src + z0 * src_z + i0 * src_row, src_z, src_row, 4, 64, dst + z0 * dst_z, dst_z, dst_row, 4, 64]
            out_list.append(Dispatch((-(-chunks // lpw), yn, zn), 16, 16, FLAGS, uni))
    return out_list


def plan_embedding(weight: int, rows: int, dim: int, idx: int, count: int, out: int) -> list[Dispatch]:
    """out[i, :] = W[idx[i], :]. W is contiguous fp32 rows × dim, idx is count contiguous int64, out is contiguous
    count × dim."""
    if dim >= MAX_X or rows >= 1 << 24 or dim * 4 >= 1 << 24:
        raise ValueError("embedding: rows < 2^24, row length < 2^22")
    vec = 16 * OPS["embedding"].vectors
    out_list = []
    for i0 in range(0, count, MAX_YZ):
        yn = min(MAX_YZ, count - i0)
        chunks = -(-dim // vec)
        lpw = max(1, min(MAX_L, chunks, -(-chunks * yn // TARGET_WGS)))
        uni = [dim, lpw, vec * lpw, idx + 8 * i0, 8, rows - 1,
               weight, 0, dim * 4, 4, 64, out + i0 * dim * 4, 0, dim * 4, 4, 64]
        out_list.append(Dispatch((-(-chunks // lpw), yn, 1), 16, 16, FLAGS, uni))
    return out_list


def path(name: str) -> str:
    return f"eltwise/{name}.qasm"


SOURCES = {path(n): (lambda n=n: source(n)) for n in OPS}
SOURCES.update({path(pair_name(n, m)): (lambda n=n, m=m: source_pair(n, m)) for n, ms in PAIR_MODES.items() for m in ms})
