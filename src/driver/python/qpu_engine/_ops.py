"""Device-path op registration: maps aten ops onto QPU kernels.

For each op a kernel plan (kernels/*.py, this package's `kernels`) builds the dispatches, and the extension submits
them without waiting. Unsupported arguments (dtype, strides, shape) raise `Unsupported`, and the wrapper sends the op to
the C++ CPU fallback (warning, stats, QPU_FALLBACK). The decision is made before submit (nothing falls back after it).

- Kernel binaries: `<driver>/kernels/*.bin`, built at build time, looked up by the plan's source key
  (kernels.source_key) through the SOURCES index.
- Scratch buffers: GPU-only ones are qpu tensors (released when the op ends; reuse is safe since the queue is ordered),
  tables and constants the CPU writes live in the extension's arena (`_host`).
- 0-dim CPU tensors (wrapped Python numbers) are uploaded as constants and used as stride-0 operands.
"""

from __future__ import annotations

import hashlib
import importlib
import math
import os
import struct
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import torch

try:                                        # image: qpu_engine/kernels
    from . import kernels as K
except ImportError:                         # running from the repo (PYTHONPATH)
    import kernels as K                     # type: ignore[no-redef]
at, conv, ew, llm, mmk, rd, tk = (importlib.import_module(f"{K.__name__}.{m}")
                                  for m in ("attention", "conv", "eltwise", "llm", "matmul", "reduce", "tuning"))

BIN_DIR = Path(__file__).resolve().parents[2] / "kernels"
F32, I64, BOOL, F16 = torch.float32, torch.int64, torch.bool, torch.float16

_ext: ModuleType | None = None
_lib: torch.library.Library | None = None
_index: dict[str, str] | None = None
_sums: dict[str, str] | None = None
_bins: dict[str, bytes] = {}
_rejected: set[str] = set()                 # binaries whose SHA-256 does not match the list (unused for the process)


class Unsupported(Exception):
    """No kernel for this argument combination. The wrapper sends it to the CPU fallback."""


def _need(cond: bool, why: str = "") -> None:
    if not cond:
        raise Unsupported(why)


# ---- submit ----------------------------------------------------------------------------------------------------------

def _binary(source: str) -> tuple[str, str, bytes]:
    """(stats name, source key, binary). Checked against SHA256SUMS on first read.
    On mismatch or a missing entry, warn once and raise Unsupported: ops using that kernel run on the CPU fallback."""
    global _index, _sums
    if _index is None:
        _index = {}
        for line in (BIN_DIR / "SOURCES").read_text().splitlines():
            key, _, name = line.partition(" ")
            _index[key] = name
        _sums = {}
        for line in (BIN_DIR / "SHA256SUMS").read_text().splitlines():
            digest, _, name = line.partition("  ")
            _sums[name] = digest
    key = K.source_key(source)
    name = _index.get(key)
    if name is None:
        raise RuntimeError(f"no kernel binary (source key {key[:12]}). Driver and kernel plan versions differ")
    if name in _rejected:
        raise Unsupported(f"kernel {name} rejected")
    if name not in _bins:
        blob = (BIN_DIR / name).read_bytes()
        assert _sums is not None
        if hashlib.sha256(blob).hexdigest() != _sums.get(name):
            _rejected.add(name)
            warnings.warn(f"qpu kernel binary {name}: SHA-256 does not match SHA256SUMS. The kernel is not used and "
                          "its ops run on the CPU fallback", stacklevel=2)
            raise Unsupported(f"kernel {name} SHA-256 mismatch")
        _bins[name] = blob
    return name.removesuffix(".bin"), key, _bins[name]


class Launch:
    """Submit context for one op. Holds the alloc passed to plans and the scratch tensors, released on exit."""

    def __init__(self) -> None:
        self.keep: list[torch.Tensor] = []

    def __enter__(self) -> "Launch":
        _ext._begin_op()
        return self

    def __exit__(self, *exc: object) -> None:
        self.keep.clear()
        _ext._end_op()

    def alloc(self, n: int, data: bytes | None = None) -> int:
        if data is not None:
            return _ext._host(bytes(data) + bytes(max(0, n - len(data))))
        t = torch.empty(max(n, 4), dtype=torch.uint8, device="qpu")
        self.keep.append(t)
        return _ext._addr(t)

    def const(self, raw: bytes) -> int:
        return _ext._host(raw)

    def run(self, steps: Sequence[tuple[str, Sequence[Any]]]) -> None:
        # Check every binary before submitting: if a later step's kernel is rejected, nothing runs and we fall back.
        bins = [_binary(source) if dispatches else None for source, dispatches in steps]
        for (_, dispatches), b in zip(steps, bins):
            if b is None:
                continue
            name, key, blob = b
            jobs = [(tuple(d.wg_count), d.wg_size, d.wgs_per_sg, d.flags, list(d.uniforms), tuple(d.refs))
                    for d in dispatches]
            _ext._launch(name, key, blob, jobs)

    def eltwise(self, name: str, shape: tuple[int, ...], out: ew.Operand, ins: list[ew.Operand],
                consts: tuple[int, ...] = (), half: bool = False) -> None:
        """half selects the fp16 variant (float inputs and output fp16, constants as fp32 bits)."""
        if math.prod(shape) == 0:
            return
        if half:
            self.run(ew.plan_half(name, shape, out, ins, consts))
        else:
            self.run([(ew.source(name), ew.plan(name, shape, out, ins, consts))])


# ---- tensor → operand ------------------------------------------------------------------------------------------------

def _is_scalar(x: Any) -> bool:
    """A Python number, or a one-element CPU tensor (passed as a constant operand; _shape_of broadcasts its shape)."""
    return isinstance(x, (int, float, bool)) or (isinstance(x, torch.Tensor) and x.device.type == "cpu"
                                                  and x.numel() == 1)


def _scalar_value(x: Any) -> float | int | bool:
    return x.item() if isinstance(x, torch.Tensor) else x


def _qpu(t: Any, dtypes: tuple[torch.dtype, ...]) -> torch.Tensor:
    _need(isinstance(t, torch.Tensor) and t.device.type == "qpu", "not a qpu tensor")
    _need(t.dtype in dtypes, f"dtype {t.dtype}")
    return t


def _operand(t: torch.Tensor, shape: tuple[int, ...]) -> ew.Operand:
    """Byte-stride operand of t broadcast to shape. int64 is one 8-byte element, not two 32-bit words (trailing 2)."""
    e = t.expand(shape) if tuple(t.shape) != shape else t
    _need(all(s >= 0 for s in e.stride()), "negative stride")
    return ew.Operand(_ext._addr(t) if t.numel() else 0, tuple(s * t.element_size() for s in e.stride()))


def _const_operand(L: Launch, value: Any, dtype: torch.dtype, shape: tuple[int, ...]) -> ew.Operand:
    v = _scalar_value(value)
    if dtype == F32:
        raw = struct.pack("<f", float(v))
    elif dtype == F16:                                  # low half of the word (h16 reads pick by address parity)
        raw = struct.pack("<e", float(v)) + bytes(2)
    elif dtype == I64:
        raw = struct.pack("<q", int(v))
    else:
        raw = bytes([1 if v else 0]) + bytes(3)
    return ew.Operand(L.const(raw), (0,) * len(shape))


def _arg(L: Launch, x: Any, dtype: torch.dtype, shape: tuple[int, ...]) -> ew.Operand:
    """qpu tensors become operands; 0-dim CPU tensors and Python numbers become constants."""
    if _is_scalar(x):
        return _const_operand(L, x, dtype, shape)
    return _operand(_qpu(x, (dtype,)), shape)


def _shape_of(*xs: Any) -> tuple[int, ...]:
    return tuple(torch.broadcast_shapes(*(tuple(x.shape) for x in xs if isinstance(x, torch.Tensor))))


def _new(shape: Sequence[int], dtype: torch.dtype) -> torch.Tensor:
    return torch.empty(tuple(shape), dtype=dtype, device="qpu")


def _out_operand(t: torch.Tensor) -> ew.Operand:
    return ew.Operand(_ext._addr(t) if t.numel() else 0, tuple(s * t.element_size() for s in t.stride()))


def _inplace_ok(self: torch.Tensor, *others: Any) -> None:
    """In-place op: self must be contiguous (no overlap), and an input sharing self's storage must be exactly self."""
    _need(self.is_contiguous(), "in-place output is not contiguous")
    for o in others:
        if isinstance(o, torch.Tensor) and o.device.type == "qpu" and o.untyped_storage().data_ptr() == \
                self.untyped_storage().data_ptr():
            _need(o.data_ptr() == self.data_ptr() and o.stride() == self.stride() and o.shape == self.shape,
                  "in-place output partially overlaps an input")


# ---- elementwise fp32 ------------------------------------------------------------------------------------------------

INV_PI = 1 / math.pi
LOG2E = math.log2(math.e)
UNARY: dict[str, tuple[str, Callable[..., tuple[int, ...]]]] = {
    "neg": ("neg", lambda: (0x80000000,)),
    "relu": ("relu", lambda: ()),
    "rsqrt": ("rsqrt", lambda: ()),
    "silu": ("silu", lambda: (ew.f32bits(-LOG2E), ew.f32bits(1.0))),
    "sigmoid": ("sigmoid", lambda: (ew.f32bits(-LOG2E), ew.f32bits(1.0))),
    "sin": ("sin", lambda: (ew.f32bits(INV_PI), ew.f32bits(0.5))),
    "cos": ("cos", lambda: (ew.f32bits(INV_PI), ew.f32bits(0.5))),
}


def _unary(kname: str, self: torch.Tensor, consts: tuple[int, ...], out: torch.Tensor | None = None) -> torch.Tensor:
    """fp32, or fp16 (the fp16 kernel variant reads and writes fp16 directly)."""
    _qpu(self, (F32, F16))
    shape = tuple(self.shape)
    if out is None:
        out = _new(shape, self.dtype)
    else:
        _inplace_ok(out, self)
    with Launch() as L:
        L.eltwise(kname, shape, _out_operand(out), [_operand(self, shape)], consts, half=self.dtype == F16)
    return out


def _binary_f32(kname: str, self: Any, other: Any, consts: tuple[int, ...], out: torch.Tensor | None = None
                ) -> torch.Tensor:
    """One of self/other is a qpu float tensor, the other a qpu tensor of the same dtype or a number. dtype is fp32 or
    fp16 (mixed fp16/fp32 is rejected; the wrapper converts and calls again)."""
    _need(any(isinstance(t, torch.Tensor) and t.device.type == "qpu" for t in (self, other)), "no qpu tensor")
    dt = torch.result_type(self, other)
    _need(dt in (F32, F16), "result dtype is not fp32/fp16")
    _need(all(_is_scalar(t) or t.dtype == dt for t in (self, other)), "input dtype")
    shape = _shape_of(self, other)
    if out is None:
        out = _new(shape, dt)
    else:
        _need(tuple(out.shape) == shape and out.dtype == dt, "in-place output shape")
        _inplace_ok(out, other)
    with Launch() as L:
        L.eltwise(kname, shape, _out_operand(out), [_arg(L, self, dt, shape), _arg(L, other, dt, shape)], consts,
                  half=dt == F16)
    return out


def _binary_i64(kname: str, self: Any, other: Any, out_dtype: torch.dtype) -> torch.Tensor:
    """One of self/other is a qpu int64 tensor, the other a qpu int64 tensor or an integer."""
    _need(any(isinstance(t, torch.Tensor) and t.device.type == "qpu" for t in (self, other)), "no qpu tensor")
    for t in (self, other):
        _need(_is_scalar(t) and isinstance(_scalar_value(t), int) and not isinstance(_scalar_value(t), bool) or
              isinstance(t, torch.Tensor) and t.device.type == "qpu" and t.dtype == I64, "int64 with int64 only")
    shape = _shape_of(self, other)
    out = _new(shape, out_dtype)
    with Launch() as L:
        L.eltwise(kname, shape, _out_operand(out), [_arg(L, self, I64, shape), _arg(L, other, I64, shape)])
    return out


def _i64(*xs: Any) -> bool:
    return any(isinstance(x, torch.Tensor) and x.device.type == "qpu" and x.dtype == I64 for x in xs)


def add_tensor(self: Any, other: Any, *, alpha: Any = 1) -> torch.Tensor:
    if _i64(self, other):
        _need(alpha == 1, "int64 alpha")
        return _binary_i64("add64", self, other, I64)
    return _binary_f32("add", self, other, (ew.f32bits(float(alpha)),))


def sub_tensor(self: Any, other: Any, *, alpha: Any = 1) -> torch.Tensor:
    if _i64(self, other):
        _need(alpha == 1, "int64 alpha")
        return _binary_i64("sub64", self, other, I64)
    return _binary_f32("add", self, other, (ew.f32bits(-float(alpha)),))   # also number - tensor (1 - mask etc.)


def add_inplace(self: torch.Tensor, other: Any, *, alpha: Any = 1) -> torch.Tensor:
    return _binary_f32("add", self, other, (ew.f32bits(float(alpha)),), out=self)


def mul_tensor(self: Any, other: Any) -> torch.Tensor:
    dts = {t.dtype if isinstance(t, torch.Tensor) and not _is_scalar(t) else None for t in (self, other)}
    if dts == {BOOL}:                                                   # bool*bool = and (generate stop condition)
        return bitwise_and(self, other)
    if dts == {I64, BOOL}:                                              # int64*bool = select
        x, m = (self, other) if self.dtype == I64 else (other, self)
        return bitwise_and(x, m)
    if _i64(self, other):
        return _binary_i64("mul64", self, other, I64)
    return _binary_f32("mul", self, other, ())


def mul_inplace(self: torch.Tensor, other: Any) -> torch.Tensor:
    return _binary_f32("mul", self, other, (), out=self)


def pow_scalar(self: torch.Tensor, exponent: Any) -> torch.Tensor:
    _need(_scalar_value(exponent) == 2, "exponent 2 only")
    return _unary("square", self, ())


def hardtanh(self: torch.Tensor, min_val: Any = -1, max_val: Any = 1) -> torch.Tensor:
    return _unary("hardtanh", self, (ew.f32bits(float(min_val)), ew.f32bits(float(max_val))))


def hardtanh_(self: torch.Tensor, min_val: Any = -1, max_val: Any = 1) -> torch.Tensor:
    return _unary("hardtanh", self, (ew.f32bits(float(min_val)), ew.f32bits(float(max_val))), out=self)


def relu_(self: torch.Tensor) -> torch.Tensor:
    return _unary("relu", self, (), out=self)


def where_self(condition: torch.Tensor, self: Any, other: Any) -> torch.Tensor:
    _qpu(condition, (BOOL,))
    dt = torch.result_type(self, other)
    _need(dt in (F32, F16), "where result fp32/fp16")
    for x in (self, other):
        _need(_is_scalar(x) or (x.device.type == "qpu" and x.dtype == dt), "where input")
    shape = _shape_of(condition, self, other)
    out = _new(shape, dt)
    with Launch() as L:
        L.eltwise("where", shape, _out_operand(out), [_operand(condition, shape), _arg(L, self, dt, shape),
                                                      _arg(L, other, dt, shape)], half=dt == F16)
    return out


# ---- int64/bool (mask math) ------------------------------------------------------------------------------------------

def _cmp(kname: str, self: Any, other: Any) -> torch.Tensor:
    _need(isinstance(self, torch.Tensor) and self.dtype == I64 and self.device.type == "qpu", "compare int64 only")
    _need((_is_scalar(other) and isinstance(_scalar_value(other), int)) or
          (isinstance(other, torch.Tensor) and other.dtype == I64), "compare operand int64")
    shape = _shape_of(self, other)
    out = _new(shape, BOOL)
    with Launch() as L:
        L.eltwise(kname, shape, _out_operand(out), [_arg(L, self, I64, shape), _arg(L, other, I64, shape)])
    return out


def bitwise_and(self: torch.Tensor, other: Any) -> torch.Tensor:
    if isinstance(self, torch.Tensor) and self.dtype == I64:          # unfinished-rows flag & ~done (generate)
        _qpu(self, (I64,))
        _need(_is_scalar(other) and isinstance(_scalar_value(other), bool) or
              isinstance(other, torch.Tensor) and other.dtype == BOOL, "int64 & bool only")
        shape = _shape_of(self, other)
        out = _new(shape, I64)
        with Launch() as L:
            L.eltwise("and64_u8", shape, _out_operand(out), [_arg(L, self, I64, shape), _arg(L, other, BOOL, shape)])
        return out
    _qpu(self, (BOOL,))
    _need(_is_scalar(other) and isinstance(_scalar_value(other), bool) or
          isinstance(other, torch.Tensor) and other.dtype == BOOL, "bool with bool only")
    shape = _shape_of(self, other)
    out = _new(shape, BOOL)
    with Launch() as L:
        L.eltwise("and8", shape, _out_operand(out), [_arg(L, self, BOOL, shape), _arg(L, other, BOOL, shape)])
    return out


# ---- small generate-loop ops: stop condition, repetition penalty, EOS check. Tensors are small, kept simple ----

def bitwise_or(self: torch.Tensor, other: Any) -> torch.Tensor:
    _qpu(self, (BOOL,))
    _need(_is_scalar(other) and isinstance(_scalar_value(other), bool) or
          isinstance(other, torch.Tensor) and other.dtype == BOOL, "bool with bool only")
    shape = _shape_of(self, other)
    out = _new(shape, BOOL)
    with Launch() as L:
        L.eltwise("or8", shape, _out_operand(out), [_arg(L, self, BOOL, shape), _arg(L, other, BOOL, shape)])
    return out


def bitwise_not(self: torch.Tensor) -> torch.Tensor:
    _qpu(self, (BOOL,))
    shape = tuple(self.shape)
    out = _new(shape, BOOL)
    with Launch() as L:
        L.eltwise("not8", shape, _out_operand(out), [_operand(self, shape)])
    return out


def lt(self: torch.Tensor, other: Any) -> torch.Tensor:
    if self.dtype == I64:
        return _cmp("lt64", self, other)
    _qpu(self, (F32,))
    _need(_is_scalar(other) or (isinstance(other, torch.Tensor) and other.dtype == F32), "fp32 compare only")
    shape = _shape_of(self, other)
    out = _new(shape, BOOL)
    with Launch() as L:
        L.eltwise("lt_f32", shape, _out_operand(out), [_arg(L, self, F32, shape), _arg(L, other, F32, shape)])
    return out


def div_tensor(self: torch.Tensor, other: Any, *, rounding_mode: str | None = None) -> torch.Tensor:
    """fp32 / number: multiplies by 1/number (may differ from true division by up to 1 ulp). No tensor divisors."""
    _qpu(self, (F32, F16))
    _need(rounding_mode is None and _is_scalar(other) and float(_scalar_value(other)) != 0.0, "divide by number only")
    return _binary_f32("mul", self, 1.0 / float(_scalar_value(other)), ())


def clamp(self: torch.Tensor, min: Any = None, max: Any = None) -> torch.Tensor:  # noqa: A002  aten argument names
    if self.dtype in (F32, F16):
        lo = -math.inf if min is None else float(_scalar_value(min))
        hi = math.inf if max is None else float(_scalar_value(max))
        return _unary("hardtanh", self, (ew.f32bits(lo), ew.f32bits(hi)))
    _qpu(self, (I64,))
    _need(all(v is None or (_is_scalar(v) and isinstance(_scalar_value(v), int)) for v in (min, max)), "integer bounds")
    bounds = [(k, v) for k, v in (("max64", min), ("min64", max)) if v is not None]
    _need(bool(bounds), "no bounds")
    shape = tuple(self.shape)
    out = _new(shape, I64)
    with Launch() as L:
        src = _operand(self, shape)
        for kname, bound in bounds:                     # lower bound, then upper bound (same as torch clamp)
            L.eltwise(kname, shape, _out_operand(out), [src, _const_operand(L, bound, I64, shape)])
            src = _out_operand(out)
    return out


def _rows_last(t: torch.Tensor, dim: int) -> tuple[int, int]:
    """(row count, row length) over the last dim. Must be contiguous."""
    _need(dim % max(t.dim(), 1) == t.dim() - 1 and t.is_contiguous(), "last dim, contiguous only")
    length = t.shape[-1] if t.dim() else 1
    return (t.numel() // length if length else 0), length


def gather(self: torch.Tensor, dim: int, index: torch.Tensor, *, sparse_grad: bool = False) -> torch.Tensor:
    """out[r, i] = self[r, index[r, i]] (last dim). One embedding-style read per row (row length 1)."""
    _qpu(self, (F32,))
    _qpu(index, (I64,))
    rows, v = _rows_last(self, dim)
    irows, n = _rows_last(index, dim)
    _need(irows == rows and tuple(index.shape[:-1]) == tuple(self.shape[:-1]), "leading dims must match")
    out = _new(tuple(index.shape), F32)
    if out.numel() == 0:
        return out
    a, ia, oa = _ext._addr(self), _ext._addr(index), _ext._addr(out)
    with Launch() as L:
        L.run([(ew.source("embedding"), [d for r in range(rows) for d in
                                          ew.plan_embedding(a + r * v * 4, v, 1, ia + r * n * 8, n, oa + r * n * 4)])])
    return out


def scatter_src(self: torch.Tensor, dim: int, index: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    """out[r, index[r, i]] = src[r, i] on a copy of self (last dim). With duplicate indices the winner is undefined."""
    _qpu(self, (F32,))
    _qpu(index, (I64,))
    _qpu(src, (F32,))
    rows, v = _rows_last(self, dim)
    irows, n = _rows_last(index, dim)
    _need(irows == rows and src.is_contiguous() and tuple(src.shape) == tuple(index.shape), "shape")
    out = _new(tuple(self.shape), F32)
    if out.numel() == 0:
        return out
    shape = tuple(self.shape)
    oa, ia, sa = _ext._addr(out), _ext._addr(index), _ext._addr(src)
    with Launch() as L:
        L.eltwise("copy", shape, _out_operand(out), [_operand(self, shape)])
        if n:
            L.run([(ew.source("index_copy"), [d for r in range(rows) for d in ew.plan_index_copy(
                oa + r * v * 4, 0, 4, v, sa + r * n * 4, 0, 4, 1, n, 1, ia + r * n * 8)])])
    return out


ISIN_MAX = 64


def isin(elements: torch.Tensor, test_elements: torch.Tensor, *, assume_unique: bool = False,
         invert: bool = False) -> torch.Tensor:
    """int64. One eq64 per test element, combined with or8 (few test elements, like EOS tokens: at most ISIN_MAX)."""
    _qpu(elements, (I64,))
    _qpu(test_elements, (I64,))
    m = test_elements.numel()
    _need(0 < m <= ISIN_MAX and test_elements.is_contiguous(), f"1 to {ISIN_MAX} test elements, contiguous")
    shape = tuple(elements.shape)
    out = _new(shape, BOOL)
    if out.numel() == 0:
        return out
    ta = _ext._addr(test_elements)
    with Launch() as L:
        tmp = ew.Operand(L.alloc(max(4, out.numel())), ew.contiguous_strides(shape, 1)) if m > 1 else None
        for j in range(m):
            dst = _out_operand(out) if j == 0 else tmp
            assert dst is not None
            L.eltwise("eq64", shape, dst, [_operand(elements, shape), ew.Operand(ta + 8 * j, (0,) * len(shape))])
            if j:
                L.eltwise("or8", shape, _out_operand(out), [_out_operand(out), dst])
        if invert:
            L.eltwise("not8", shape, _out_operand(out), [_out_operand(out)])
    return out


def _any_all(self: torch.Tensor, rows: int, length: int, out: torch.Tensor, all_: bool) -> None:
    """Row-wise cumsum (int64) of bool [rows, length] (contiguous), then last column != 0 (any) or == length (all)."""
    with Launch() as L:
        cs = L.alloc(rows * length * 8)
        L.run([(rd.cumsum_source("u8"), rd.plan_cumsum("u8", rd.Rows(_ext._addr(self), rows, length, length, 1), cs,
                                                        length * 8))])
        last = ew.Operand(cs + (length - 1) * 8, (length * 8,))
        L.eltwise("eq64" if all_ else "ne64", (rows,), ew.Operand(_ext._addr(out), (1,)),
                  [last, _const_operand(L, length if all_ else 0, I64, (rows,))])


def any_all(self: torch.Tensor, all_: bool) -> torch.Tensor:
    _qpu(self, (BOOL,))
    _need(self.is_contiguous() and self.numel() > 0, "contiguous non-empty bool")
    out = _new((), BOOL)
    _any_all(self, 1, self.numel(), out, all_)
    return out


def any_dim(self: torch.Tensor, dim: int, keepdim: bool = False) -> torch.Tensor:
    _qpu(self, (BOOL,))
    rows, length = _rows_last(self, dim)
    _need(length > 0, "empty dim")
    shape = tuple(self.shape[:-1]) + ((1,) if keepdim else ())
    out = _new(shape, BOOL)
    if rows:
        _any_all(self, rows, length, out, False)
    return out


def max_all(self: torch.Tensor) -> torch.Tensor:
    """max of a one-element tensor (= its value). Larger reductions are rejected (generate's flag is 1 at batch 1)."""
    _qpu(self, (I64, F32))
    _need(self.numel() == 1, "one element only")
    out = _new((), self.dtype)
    words = 2 if self.dtype == I64 else 1
    with Launch() as L:
        L.eltwise("copy", (words,), ew.Operand(_ext._addr(out), (4,)), [ew.Operand(_ext._addr(self), (4,))])
    return out


def masked_fill_(self: torch.Tensor, mask: torch.Tensor, value: Any) -> torch.Tensor:
    _qpu(self, (F32, I64))
    _qpu(mask, (BOOL,))
    _need(_is_scalar(value), "value must be a number")
    _need(self.dtype == F32 or isinstance(_scalar_value(value), int), "integer for int64")
    shape = tuple(self.shape)
    _need(tuple(torch.broadcast_shapes(shape, tuple(mask.shape))) == shape, "mask shape")
    _inplace_ok(self, mask)
    with Launch() as L:
        L.eltwise("where" if self.dtype == F32 else "where64", shape, _out_operand(self),
                  [_operand(mask, shape), _const_operand(L, value, self.dtype, shape), _operand(self, shape)])
    return self


def arange_out(start: Any, end: Any, step: Any = 1, *, out: torch.Tensor) -> torch.Tensor:
    _qpu(out, (I64,))
    s, e, st = (_scalar_value(v) for v in (start, end, step))
    _need(all(isinstance(v, int) for v in (s, e, st)) and st != 0, "integer arange only")
    n = max(0, -(-(e - s) // st))
    _need(all(-2**31 <= v < 2**31 for v in (s, s + (n - 1) * st if n else s, st)), "32-bit range")
    if tuple(out.shape) != (n,):
        out.resize_((n,))
    _need(out.is_contiguous(), "output contiguous")
    with Launch() as L:
        L.eltwise("iota64", (n,), _out_operand(out), [], (s & 0xFFFFFFFF, st & 0xFFFFFFFF))
    return out


def cumsum(self: torch.Tensor, dim: int, *, dtype: torch.dtype | None = None) -> torch.Tensor:
    _qpu(self, (BOOL, I64))
    _need(dtype in (None, I64), "int64 output only")
    d = dim % max(self.dim(), 1)
    _need(self.dim() >= 1 and d == self.dim() - 1 and self.is_contiguous(), "last dim, contiguous only")
    out = _new(self.shape, I64)
    if self.numel() == 0:
        return out
    length = self.shape[-1]
    esz = self.element_size()
    kind = "u8" if self.dtype == BOOL else "i64"
    with Launch() as L:
        L.run([(rd.cumsum_source(kind), rd.plan_cumsum(kind, rd.Rows(_ext._addr(self), self.numel() // length,
                                                                      length, length * esz, esz),
                                                        _ext._addr(out), length * 8))])
    return out


def index_tensor(self: torch.Tensor, indices: list[torch.Tensor | None]) -> torch.Tensor:
    """x[i0, i1]: x is 2-D int64, both indices int64 tensors."""
    _qpu(self, (I64,))
    _need(self.dim() == 2 and len(indices) == 2 and all(isinstance(i, torch.Tensor) for i in indices), "2-D index only")
    i0, i1 = (_qpu(i, (I64,)) for i in indices)
    shape = _shape_of(i0, i1)
    out = _new(shape, I64)
    with Launch() as L:
        L.eltwise("index2_64", shape, _out_operand(out), [_operand(i0, shape), _operand(i1, shape)],
                  (_ext._addr(self), self.stride(0) * 8, self.stride(1) * 8, self.shape[0], self.shape[1]))
    return out


# ---- data movement ---------------------------------------------------------------------------------------------------

def cat(tensors: list[torch.Tensor], dim: int = 0) -> torch.Tensor:
    ts = [t for t in tensors if not (t.dim() == 1 and t.numel() == 0)]      # skip legacy empty tensors (torch rule)
    _need(len(ts) > 0, "empty cat")
    dt = ts[0].dtype
    _need(dt in (F32, I64, F16), "fp32/int64/fp16 only")
    for t in ts:
        _qpu(t, (dt,))
        _need(t.dim() == ts[0].dim(), "number of dims")
    d = dim % ts[0].dim()
    shape = list(ts[0].shape)
    shape[d] = sum(t.shape[d] for t in ts)
    out = _new(shape, dt)
    if out.numel() == 0:
        return out
    parts = []
    for t in ts:
        if t.numel() == 0:
            continue
        sh, st = list(t.shape), [s * t.element_size() for s in t.stride()]
        if dt == I64:                                                       # as two 32-bit words
            sh, st = sh + [2], st + [4]
        parts.append((ew.Operand(_ext._addr(t), tuple(st)), tuple(sh)))
    with Launch() as L:
        if dt == F16:
            L.run(ew.plan_cat_half(_ext._addr(out), parts, d))
        else:
            L.run([(ew.source("copy"), ew.plan_cat(_ext._addr(out), parts, d))])
    return out


def embedding(weight: torch.Tensor, indices: torch.Tensor, padding_idx: int = -1, scale_grad_by_freq: bool = False,
              sparse: bool = False) -> torch.Tensor:
    """Row gather. fp16 tables are copied as-is in 32-bit words (two elements); the table is not converted to fp32."""
    _qpu(weight, (F32, F16))
    _qpu(indices, (I64,))
    _need(weight.dim() == 2 and weight.is_contiguous() and indices.is_contiguous(), "contiguous 2-D weight")
    words = weight.shape[1] if weight.dtype == F32 else weight.shape[1] // 2
    _need(weight.dtype == F32 or weight.shape[1] % 2 == 0, "fp16 row length must be even")
    out = _new(tuple(indices.shape) + (weight.shape[1],), weight.dtype)
    if out.numel() == 0:
        return out
    with Launch() as L:
        L.run([(ew.source("embedding"), ew.plan_embedding(_ext._addr(weight), weight.shape[0], words,
                                                          _ext._addr(indices), indices.numel(), _ext._addr(out)))])
    return out


# ---- matmul ----------------------------------------------------------------------------------------------------------

def _mat(t: torch.Tensor) -> mmk.Mat:
    es = t.element_size()
    return mmk.Mat(_ext._addr(t) if t.numel() else 0, t.shape[0], t.shape[1], t.stride(0) * es, t.stride(1) * es)


def _same_float(*ts: Any) -> torch.dtype:
    """All qpu tensors of the same float dtype (fp32 or fp16). Returns that dtype."""
    dt = ts[0].dtype if isinstance(ts[0], torch.Tensor) else None
    _need(dt in (F32, F16), f"dtype {dt}")
    for t in ts:
        _qpu(t, (dt,))
    return dt


def mm(self: torch.Tensor, mat2: torch.Tensor) -> torch.Tensor:
    dt = _same_float(self, mat2)
    _need(self.dim() == 2 and mat2.dim() == 2 and self.shape[1] == mat2.shape[0], "2-D matrices")
    out = _new((self.shape[0], mat2.shape[1]), dt)
    with Launch() as L:
        L.run(_plan_mm(L, _mat(self), _mat(mat2), _mat(out), half=dt == F16))
    return out


def _plan_mm(L: Launch, a: mmk.Mat, b: mmk.Mat, c: mmk.Mat, bias: mmk.Mat | None = None, alpha: float = 1.0,
             beta: float = 1.0, half: bool = False) -> list[Any]:
    try:
        if half:
            return mmk.plan_mm_half(a, b, c, L.alloc, bias, alpha, beta)
        return mmk.plan_mm(a, b, c, L.alloc, bias, alpha, beta)
    except ValueError as e:                                               # stride range etc.
        raise Unsupported(str(e)) from e


def addmm(self: torch.Tensor, mat1: torch.Tensor, mat2: torch.Tensor, *, beta: Any = 1, alpha: Any = 1
          ) -> torch.Tensor:
    dt = _same_float(self, mat1, mat2)
    _need(mat1.dim() == 2 and mat2.dim() == 2, "2-D matrices")
    m, n = mat1.shape[0], mat2.shape[1]
    out = _new((m, n), dt)
    bias = self.expand(m, n)
    es = self.element_size()
    with Launch() as L:
        L.run(_plan_mm(L, _mat(mat1), _mat(mat2), _mat(out),
                       mmk.Mat(_ext._addr(self), m, n, bias.stride(0) * es, bias.stride(1) * es), float(alpha),
                       float(beta), half=dt == F16))
    return out


# ---- convolution, normalization, pooling -----------------------------------------------------------------------------

def _pair(v: Sequence[int], what: str) -> int:
    v = list(v)
    _need(len(v) in (1, 2) and len(set(v)) == 1, f"{what} differs per axis")
    return int(v[0])


def convolution(input: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, stride: Sequence[int],
                padding: Sequence[int], dilation: Sequence[int], transposed: bool, output_padding: Sequence[int],
                groups: int) -> torch.Tensor:
    dt = _same_float(input, weight)
    _need(input.dim() == 4 and weight.dim() == 4 and not transposed, "2-D convolution only")
    _need(all(d == 1 for d in dilation), "dilation 1 only")
    s, p = _pair(stride, "stride"), _pair(padding, "padding")
    n, c, h, w = input.shape
    cout, _, kh, kw = weight.shape
    x = input.contiguous()
    wt = weight.contiguous()
    b = None
    if bias is not None:
        b = _qpu(bias, (dt,)).contiguous()
    ho, wo = conv.out_size(h, kh, s, p), conv.out_size(w, kw, s, p)
    _need(ho > 0 and wo > 0, "output size")
    out = _new((n, cout, ho, wo), dt)
    with Launch() as L:
        L.keep += [x, wt] + ([b] if b is not None else [])
        try:
            steps = conv.plan_conv2d(conv.Nchw(_ext._addr(x), n, c, h, w, x.element_size()), _ext._addr(wt), cout,
                                     kh, kw, _ext._addr(out), L.alloc, _ext._addr(b) if b is not None else 0, s, p,
                                     groups)
        except ValueError as e:                                           # fp16 variant alignment, stride range etc.
            if dt != F16:
                raise
            raise Unsupported(str(e)) from e
        L.run(steps)
    return out


def _batchnorm(input: torch.Tensor, weight: Any, bias: Any, mean: torch.Tensor, var: torch.Tensor, eps: float
               ) -> torch.Tensor:
    dt = _same_float(input, weight, bias, mean, var)
    _need(input.dim() >= 2, "channel dim")
    c = input.shape[1]
    view = (1, c) + (1,) * (input.dim() - 2)
    shape = tuple(input.shape)
    out = _new(shape, dt)
    with Launch() as L:
        L.eltwise("batchnorm", shape, _out_operand(out),
                  [_operand(input, shape)] + [_operand(t.reshape(view), shape) for t in (mean, var, weight, bias)],
                  (ew.f32bits(float(eps)),), half=dt == F16)
    return out


def native_batch_norm(input: torch.Tensor, weight: Any, bias: Any, running_mean: Any, running_var: Any,
                      training: bool, momentum: float, eps: float) -> tuple[torch.Tensor, ...]:
    _need(not training, "inference only")
    out = _batchnorm(input, weight, bias, running_mean, running_var, eps)
    return out, _new((0,), out.dtype), _new((0,), out.dtype)


def batch_norm_no_training(input: torch.Tensor, weight: Any, bias: Any, running_mean: torch.Tensor,
                           running_var: torch.Tensor, momentum: float, eps: float) -> tuple[torch.Tensor, ...]:
    out = _batchnorm(input, weight, bias, running_mean, running_var, eps)
    return out, _new((0,), out.dtype), _new((0,), out.dtype)


def max_pool2d_with_indices(self: torch.Tensor, kernel_size: Sequence[int], stride: Sequence[int] = (),
                            padding: Sequence[int] = (0,), dilation: Sequence[int] = (1,), ceil_mode: bool = False
                            ) -> tuple[torch.Tensor, torch.Tensor]:
    _qpu(self, (F32, F16))
    _need(self.dim() == 4 and all(d == 1 for d in dilation), "4-D, no dilation")
    k = _pair(kernel_size, "kernel_size")
    s = _pair(stride, "stride") if len(stride) else k
    p = _pair(padding, "padding")
    _need(k in conv.window.MAX_SIZES, f"window {k}")
    n, c, h, w = self.shape
    ho, wo = conv.out_size(h, k, s, p, ceil_mode), conv.out_size(w, k, s, p, ceil_mode)
    _need(ho > 0 and wo > 0, "output size")
    x = self.contiguous()
    out, idx = _new((n, c, ho, wo), x.dtype), _new((n, c, ho, wo), I64)
    with Launch() as L:
        L.keep.append(x)
        try:
            steps = conv.plan_maxpool(conv.Nchw(_ext._addr(x), n, c, h, w, x.element_size()), k, s, p,
                                      _ext._addr(out), _ext._addr(idx), L.alloc, ceil_mode)
        except ValueError as e:                                           # fp16 variant alignment etc.
            if x.dtype != F16:
                raise
            raise Unsupported(str(e)) from e
        L.run(steps)
    return out, idx


# ---- transformer: gelu, layer_norm -----------------------------------------------------------------------------------

def gelu(self: torch.Tensor, approximate: str = "none") -> torch.Tensor:
    _need(approximate == "none", "no kernel for tanh-approximate gelu")
    return _unary("gelu", self, ew.gelu_consts())


def gelu_(self: torch.Tensor, approximate: str = "none") -> torch.Tensor:
    _need(approximate == "none", "no kernel for tanh-approximate gelu")
    return _unary("gelu", self, ew.gelu_consts(), out=self)


def native_layer_norm(input: torch.Tensor, normalized_shape: Sequence[int], weight: torch.Tensor | None,
                      bias: torch.Tensor | None, eps: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(output, mean, rstd). mean/rstd shape is the input shape with normalized dims set to 1 (as in torch)."""
    _qpu(input, (F32, F16))
    dt = input.dtype
    half = dt == F16
    nd, n = len(normalized_shape), math.prod(normalized_shape)
    _need(0 < nd <= input.dim() and tuple(input.shape[input.dim() - nd:]) == tuple(normalized_shape), "norm shape")
    step = 32 if half else 16                     # fp16 variant: two elements per lane
    _need(n > 0 and n % step == 0, f"normalized length is not a multiple of {step}")
    rows = input.numel() // n
    _need(0 < rows <= ew.MAX_YZ, f"rows {rows}")
    for t in (weight, bias):
        if t is not None:
            _qpu(t, (dt,))
            _need(t.numel() == n, "weight/bias length")
    x = input.contiguous()
    w = weight.contiguous() if weight is not None else torch.ones(n, device="qpu", dtype=dt)
    b = bias.contiguous() if bias is not None else torch.zeros(n, device="qpu", dtype=dt)
    for t in (x, w, b):
        _need(_ext._addr(t) % 4 == 0, "address alignment")
    es = x.element_size()
    out = _new(tuple(input.shape), dt)
    stat = tuple(input.shape[:input.dim() - nd]) + (1,) * nd
    mean, rstd = _new(stat, dt), _new(stat, dt)
    a = _ext._addr
    with Launch() as L:
        L.keep += [x, w, b]
        L.run(llm.plan_layernorm(a(x), rows, n, n * es, a(w), a(b), a(out), n * es, a(mean), a(rstd), float(eps),
                                 L.alloc, half=half))
    return out, mean, rstd


# ---- reductions ------------------------------------------------------------------------------------------------------

def _rows(self: torch.Tensor, dims: list[int]) -> tuple[torch.Tensor, int, int]:
    """Reduce the trailing consecutive dims: (contiguous input, row count, row length)."""
    nd = self.dim()
    ds = sorted(d % nd for d in dims) if nd else []
    _need(ds == list(range(nd - len(ds), nd)), "trailing dims only")
    x = self.contiguous()
    length = math.prod(self.shape[d] for d in ds)
    return x, (x.numel() // length if length else 0), length


def mean_dim(self: torch.Tensor, dim: Sequence[int] | None, keepdim: bool = False, *,
             dtype: torch.dtype | None = None) -> torch.Tensor:
    _qpu(self, (F32, F16))
    _need(dtype in (None, self.dtype), "same dtype as input only")
    dims = list(range(self.dim())) if dim is None or len(dim) == 0 else list(dim)
    x, rows, length = _rows(self, dims)
    _need(length > 0 and rows > 0, "empty reduction")
    shape = [1 if (i in [d % self.dim() for d in dims]) else s for i, s in enumerate(self.shape)] if keepdim else \
        [s for i, s in enumerate(self.shape) if i not in [d % self.dim() for d in dims]]
    out = _new(shape, x.dtype)
    es = x.element_size()
    with Launch() as L:
        L.keep.append(x)
        L.run(rd.plan("sum", rd.Rows(_ext._addr(x), rows, length, length * es, es), _ext._addr(out), es,
                      1.0 / length, lambda n: L.alloc(n), half=es == 2))
    return out


def argmax(self: torch.Tensor, dim: int | None = None, keepdim: bool = False) -> torch.Tensor:
    _qpu(self, (F32, F16))
    _need(self.numel() > 0, "empty argmax")
    if dim is None:
        x, rows, length = self.contiguous(), 1, self.numel()
        shape: list[int] = [1] * self.dim() if keepdim else []
    else:
        x, rows, length = _rows(self, [dim])
        d = dim % self.dim()
        shape = [1 if i == d else s for i, s in enumerate(self.shape)] if keepdim else \
            [s for i, s in enumerate(self.shape) if i != d]
    out = _new(shape, I64)
    es = x.element_size()
    with Launch() as L:
        L.keep.append(x)
        L.run(rd.plan("argmax", rd.Rows(_ext._addr(x), rows, length, length * es, es), _ext._addr(out), 8, 0.0,
                      lambda n: L.alloc(n), half=es == 2))
    return out


# ---- attention -------------------------------------------------------------------------------------------------------

def _t4(t: torch.Tensor) -> at.T4:
    return at.T4(_ext._addr(t), tuple(t.shape), tuple(s * t.element_size() for s in t.stride()))


def sdpa(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, attn_mask: torch.Tensor | None = None,
         dropout_p: float = 0.0, is_causal: bool = False, *, scale: float | None = None,
         enable_gqa: bool = False) -> torch.Tensor:
    dt = _same_float(query, key, value)
    _need(query.dim() == 4 and key.dim() == 4 and value.dim() == 4 and dropout_p == 0.0, "4-D, no dropout")
    _need(not (is_causal and attn_mask is not None), "causal and mask together")
    b, hq, s, _ = query.shape
    mask = None
    mask_bool = False
    if attn_mask is not None:
        _qpu(attn_mask, (dt, BOOL))
        mask_bool = attn_mask.dtype == BOOL
        m = attn_mask.expand(b, hq, s, key.shape[2])
        mask = at.T4(_ext._addr(attn_mask), tuple(m.shape), tuple(st * attn_mask.element_size() for st in m.stride()))
    out = _new((b, hq, s, value.shape[3]), dt)
    with Launch() as L:
        try:
            steps = at.plan_sdpa(_t4(query), _t4(key), _t4(value), _ext._addr(out), L.alloc, is_causal, scale, mask,
                                 mask_bool, half=dt == F16)
        except ValueError as e:                                           # key length limit etc.
            raise Unsupported(str(e)) from e
        L.run(steps)
    return out



def bmm(self: torch.Tensor, mat2: torch.Tensor) -> torch.Tensor:
    """Batched matmul: one GEMM per batch. Takes strided views such as transposes as they are."""
    dt = _same_float(self, mat2)
    _need(self.dim() == 3 and mat2.dim() == 3 and self.shape[0] == mat2.shape[0] and self.shape[2] == mat2.shape[1],
          "3-D batched matrices")
    b, m, k = self.shape
    n = mat2.shape[2]
    out = _new((b, m, n), dt)
    if not out.numel():
        return out
    _need(k > 0, "K 0")
    es = out.element_size()
    a0, b0, c0 = _ext._addr(self), _ext._addr(mat2), _ext._addr(out)
    sa, sb = [s * es for s in self.stride()], [s * es for s in mat2.stride()]
    with Launch() as L:
        steps: list[Any] = []
        for i in range(b):
            steps += _plan_mm(L, mmk.Mat(a0 + i * sa[0], m, k, sa[1], sa[2]), mmk.Mat(b0 + i * sb[0], k, n, sb[1], sb[2]),
                              mmk.Mat(c0 + i * m * n * es, m, n, n * es, es), half=dt == F16)
        L.run(steps)
    return out


def nearest_matches(isz: int, osz: int, scale: float | None, s: int) -> bool:
    """Is torch's nearest-neighbor source index (UpSample.h nearest_idx: identity at equal size, i/2 at 2x, otherwise
    floor(i * (1/scale or in/out)) in float) exactly i // s?"""
    if osz == isz or osz == 2 * isz:
        return osz == isz * s
    if scale is not None and scale > 0:
        sc = torch.tensor(1.0 / scale, dtype=torch.float32)               # divide in double, then float
    else:
        sc = torch.tensor(isz, dtype=torch.float32) / torch.tensor(osz, dtype=torch.float32)
    src = torch.clamp(torch.floor(torch.arange(osz, dtype=torch.float32) * sc).long(), max=isz - 1)
    return bool(torch.equal(src, torch.arange(osz) // s))


def upsample_nearest2d(self: torch.Tensor, output_size: Sequence[int], scales_h: float | None = None,
                       scales_w: float | None = None) -> torch.Tensor:
    """Nearest upsample by an integer factor: one elementwise copy (kernels/eltwise.plan_upsample)."""
    _qpu(self, (F32, F16))
    _need(self.dim() == 4 and len(output_size) == 2, "4-D")
    n, c, h, w = self.shape
    ho, wo = int(output_size[0]), int(output_size[1])
    _need(h > 0 and w > 0 and ho % h == 0 and wo % w == 0 and ho >= h and wo >= w, "not an integer factor")
    sh, sw = ho // h, wo // w
    _need(nearest_matches(h, ho, scales_h, sh) and nearest_matches(w, wo, scales_w, sw),
          "torch source index differs from integer factor (scale argument)")
    out = _new((n, c, ho, wo), self.dtype)
    if not out.numel():
        return out
    with Launch() as L:
        try:
            if self.dtype == F16:
                steps = ew.plan_upsample_half(_operand(self, tuple(self.shape)), tuple(self.shape), sh, sw,
                                              _ext._addr(out))
            else:
                steps = [(ew.source("copy"), ew.plan_upsample(_operand(self, tuple(self.shape)), tuple(self.shape),
                                                              sh, sw, _ext._addr(out)))]
        except ValueError as e:                                           # stride range
            raise Unsupported(str(e)) from e
        L.run(steps)
    return out


def softmax(self: torch.Tensor, dim: int, half_to_float: bool) -> torch.Tensor:
    """aten._softmax: last dim only. Uses the attention row-softmax kernel standalone (kernels/attention)."""
    _qpu(self, (F32, F16))
    _need(not half_to_float, "half_to_float")
    _need(self.dim() >= 1 and -self.dim() <= dim < self.dim(), "dim range")      # out of range: CPU raises the error
    _need(dim % self.dim() == self.dim() - 1, "last dim only")
    shape = tuple(self.shape)
    out = _new(shape, self.dtype)
    if not out.numel():
        return out
    with Launch() as L:
        try:
            steps = at.plan_softmax(_operand(self, shape), shape, _ext._addr(out), L.alloc,
                                    half=self.dtype == F16)
        except ValueError as e:                                           # row length limit, stride range etc.
            raise Unsupported(str(e)) from e
        L.run(steps)
    return out

# ---- registration ----------------------------------------------------------------------------------------------------

def _unary_impl(op: str, inplace: bool = False) -> Callable[[torch.Tensor], torch.Tensor]:
    kname, consts = UNARY[op]
    if inplace:                          # silu_/sigmoid_: unregistered, torch lowers to .out and goes to CPU
        return lambda self: _unary(kname, self, consts(), out=self)
    return lambda self: _unary(kname, self, consts())


TABLE: dict[str, Callable[..., Any]] = {
    "add.Tensor": add_tensor, "add_.Tensor": add_inplace, "sub.Tensor": sub_tensor,
    "mul.Tensor": mul_tensor, "mul_.Tensor": mul_inplace,
    "neg": _unary_impl("neg"), "relu": _unary_impl("relu"), "relu_": relu_, "rsqrt": _unary_impl("rsqrt"),
    "silu": _unary_impl("silu"), "silu_": _unary_impl("silu", inplace=True), "sin": _unary_impl("sin"),
    "cos": _unary_impl("cos"), "sigmoid": _unary_impl("sigmoid"), "sigmoid_": _unary_impl("sigmoid", inplace=True),
    "pow.Tensor_Scalar": pow_scalar, "hardtanh": hardtanh, "hardtanh_": hardtanh_, "where.self": where_self,
    "eq.Tensor": lambda a, b: _cmp("eq64", a, b), "eq.Scalar": lambda a, b: _cmp("eq64", a, b),
    "ne.Tensor": lambda a, b: _cmp("ne64", a, b), "ne.Scalar": lambda a, b: _cmp("ne64", a, b),
    "le.Tensor": lambda a, b: _cmp("le64", a, b), "le.Scalar": lambda a, b: _cmp("le64", a, b),
    "bitwise_and.Tensor": bitwise_and, "arange.start_out": arange_out, "cumsum": cumsum,
    "index.Tensor": index_tensor, "cat": cat, "embedding": embedding, "mm": mm, "addmm": addmm,
    "convolution": convolution, "native_batch_norm": native_batch_norm,
    "_native_batch_norm_legit_no_training": batch_norm_no_training,
    "max_pool2d_with_indices": max_pool2d_with_indices, "mean.dim": mean_dim, "argmax": argmax,
    "scaled_dot_product_attention": sdpa,
    "_softmax": softmax, "bmm": bmm, "upsample_nearest2d": upsample_nearest2d,
    "bitwise_or.Tensor": bitwise_or, "bitwise_not": bitwise_not, "lt.Scalar": lt, "lt.Tensor": lt,
    "div.Tensor": div_tensor, "clamp": clamp, "gather": gather, "scatter.src": scatter_src,
    "isin.Tensor_Tensor": isin, "any": lambda self: any_all(self, False), "all": lambda self: any_all(self, True),
    "any.dim": any_dim, "max": max_all, "masked_fill_.Scalar": masked_fill_,
    "gelu": gelu, "gelu_": gelu_, "native_layer_norm": native_layer_norm,
}


# ---- fp16 mode: stored as fp16, computed in fp32. Converted around each op (h2f exact, f2h round-to-nearest-even) ----

def _is_half(x: Any) -> bool:
    return isinstance(x, torch.Tensor) and x.device.type == "qpu" and x.dtype == F16


def _dense_strides(t: torch.Tensor) -> bool:
    """Does t cover its storage with no gaps or overlap (contiguous, or a dim permutation such as a transpose)?"""
    dims = sorted((st, n) for n, st in zip(t.shape, t.stride()) if n != 1)
    expect = 1
    for st, n in dims:
        if st != expect:
            return False
        expect *= n
    return True


def _h2f(t: torch.Tensor) -> torch.Tensor:
    """fp16 → fp32. Dense views keep their stride layout (transpose etc.) and convert as 1-D in storage order: the
    kernel plan takes the same path as fp32 (making a transposed weight contiguous grows the row stride past what
    matmul accepts), and sequential reads and writes are fast (scattered conversion in logical order made the
    136M-element output layer exceed the job time limit and reset the GPU)."""
    if _dense_strides(t):
        out = torch.empty_strided(tuple(t.shape), tuple(t.stride()), dtype=F32, device="qpu")
        if t.numel():
            with Launch() as L:
                L.eltwise("h2f", (t.numel(),), ew.Operand(_ext._addr(out), (4,)), [ew.Operand(_ext._addr(t), (2,))])
        return out
    out = _new(tuple(t.shape), F32)
    with Launch() as L:
        L.eltwise("h2f", tuple(t.shape), _out_operand(out), [_operand(t, tuple(t.shape))])
    return out


def _f2h_into(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    _need(tuple(src.shape) == tuple(dst.shape) and src.dtype == F32 and dst.dtype == F16, "fp16 write-back shape")
    with Launch() as L:
        L.eltwise("f2h", tuple(dst.shape), _out_operand(dst), [_operand(src, tuple(src.shape))])
    return dst


def _flat(args: tuple[Any, ...], kwargs: dict[str, Any]) -> list[Any]:
    """Flatten arguments one level (cat's tensor list etc.)."""
    out: list[Any] = []
    for v in (*args, *kwargs.values()):
        out += list(v) if isinstance(v, (list, tuple)) else [v]
    return out


def _map(x: Any, f: Callable[[Any], Any]) -> Any:
    if isinstance(x, (list, tuple)):
        return type(x)(_map(v, f) for v in x)
    return f(x)


def _half_call(qualname: str, fn: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    """Convert fp16 inputs to fp32 and call fn; if all float inputs were fp16, convert the fp32 result back to fp16
    (same as torch type promotion). In-place ops (name ends in _) write the updated self back to the fp16 tensor."""
    floats = [x for x in _flat(args, kwargs)
              if isinstance(x, torch.Tensor) and x.device.type == "qpu" and x.is_floating_point()]
    half_out = all(x.dtype == F16 for x in floats)
    conv = lambda x: _h2f(x) if _is_half(x) else x  # noqa: E731
    a32 = tuple(_map(a, conv) for a in args)
    kw32 = {k: _map(v, conv) for k, v in kwargs.items()}
    out = fn(*a32, **kw32)
    if qualname.split(".")[0].endswith("_"):
        return _f2h_into(out, args[0]) if _is_half(args[0]) else out
    if not half_out:
        return out
    return _map(out, lambda t: _f2h_into(t, _new(tuple(t.shape), F16))
                if isinstance(t, torch.Tensor) and t.dtype == F32 else t)


# Ops that take fp16 directly (no conversion around them). embedding natively, the rest via fp16 kernel variants.
HALF_NATIVE = {"embedding"}
# Try the fp16 variant first; rejected cases (Unsupported: mixed fp16/fp32, alignment, length) retry via _half_call.
HALF_FIRST = {"add.Tensor", "add_.Tensor", "sub.Tensor", "mul.Tensor", "mul_.Tensor", "neg", "relu", "relu_", "rsqrt",
              "silu", "silu_", "sin", "cos", "sigmoid", "sigmoid_", "pow.Tensor_Scalar", "hardtanh", "hardtanh_",
              "where.self", "div.Tensor", "clamp", "gelu", "gelu_", "cat", "mm", "addmm", "bmm", "convolution",
              "native_batch_norm", "_native_batch_norm_legit_no_training", "max_pool2d_with_indices", "mean.dim",
              "argmax", "scaled_dot_product_attention", "_softmax", "upsample_nearest2d", "native_layer_norm"}


def _wrap(qualname: str, fn: Callable[..., Any]) -> Callable[..., Any]:
    name, _, overload = qualname.partition(".")

    def impl(*args: Any, **kwargs: Any) -> Any:
        try:
            if qualname not in HALF_NATIVE and any(_is_half(x) for x in _flat(args, kwargs)):
                if qualname in HALF_FIRST:
                    try:
                        return fn(*args, **kwargs)
                    except Unsupported:
                        pass
                return _half_call(qualname, fn, args, kwargs)
            return fn(*args, **kwargs)
        except Unsupported:
            return _ext._call_fallback(name, overload, *args, **kwargs)

    impl.__name__ = f"qpu_{name}_{overload}"
    return impl


def register(ext: ModuleType) -> None:
    """Called once when the extension loads. Registers the ops on PrivateUse1 (qpu)."""
    global _ext, _lib
    if _lib is not None:
        return
    _ext = ext
    _lib = torch.library.Library("aten", "IMPL")
    for qualname, fn in TABLE.items():
        _lib.impl(qualname, _wrap(qualname, fn), "PrivateUse1")
