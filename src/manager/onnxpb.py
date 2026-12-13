"""ONNX file reader (HTTP side path). Decodes the protobuf wire format directly, without the onnx package.

Adding the onnx package (about 31 MB) and protobuf would push the runtime image past its 300 MB limit. Reading
client-uploaded files with a small parser that checks limits also has a smaller attack surface than an external C++
parser. Only what conversion needs is read: ModelProto (ir_version, opset_import, graph), GraphProto (node,
initializer, input, output), NodeProto, AttributeProto (f, i, s, t, floats, ints, strings), TensorProto (dims,
data_type, raw_data, float_data, int32_data, int64_data, double_data, external data), and tensor shapes from
ValueInfoProto. Subgraph attributes (If, Loop) are only marked, without values (such operators are not in the
translation table anyway).

External data (`torch.onnx.export` writes large weights to `<file>.data` by default): only location, offset, and length
are recorded; reading goes through a function supplied by the caller (an open that follows the exchange folder rules).
"""

from __future__ import annotations

import struct
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

MAX_NODES = 100_000
MAX_DIMS = 8
MAX_TENSOR_BYTES = 1 << 31          # one tensor (including external data)

# TensorProto.DataType → numpy dtype (accepted types only)
DTYPES: dict[int, Any] = {1: np.float32, 2: np.uint8, 3: np.int8, 6: np.int32, 7: np.int64, 9: np.bool_,
                          10: np.float16, 11: np.float64}
FLOAT, INT64 = 1, 7


class OnnxError(ValueError):
    """File that cannot be read as ONNX."""


@dataclass
class Tensor:
    name: str
    dims: tuple[int, ...]
    dtype: int
    raw: bytes | None = None
    values: list[float] | list[int] | None = None      # float_data, int32_data, int64_data, double_data
    external: dict[str, str] | None = None             # location, offset, length

    def array(self, read_external: Callable[[str, int, int], bytes] | None = None) -> np.ndarray:
        if self.dtype not in DTYPES:
            raise OnnxError(f"tensor {self.name}: data type {self.dtype}")
        dt = np.dtype(DTYPES[self.dtype]).newbyteorder("<")
        n = 1
        for d in self.dims:
            n *= d
        if n * dt.itemsize > MAX_TENSOR_BYTES:
            raise OnnxError(f"tensor {self.name}: too large ({n} elements)")
        if self.external is not None:
            if read_external is None:
                raise OnnxError(f"tensor {self.name}: cannot read external data")
            loc = self.external.get("location", "")
            try:
                off = int(self.external.get("offset", "0"))
                length = int(self.external.get("length", str(n * dt.itemsize)))
            except ValueError:
                raise OnnxError(f"tensor {self.name}: external data offset/length") from None
            if off < 0 or length != n * dt.itemsize:
                raise OnnxError(f"tensor {self.name}: external data length {length} ≠ {n * dt.itemsize}")
            buf = read_external(loc, off, length)
            if len(buf) != length:
                raise OnnxError(f"tensor {self.name}: external data is short")
            a = np.frombuffer(buf, dtype=dt)
        elif self.raw is not None:
            if len(self.raw) != n * dt.itemsize:
                raise OnnxError(f"tensor {self.name}: raw_data {len(self.raw)} B ≠ {n * dt.itemsize}")
            a = np.frombuffer(self.raw, dtype=dt)
        else:
            vals = self.values or []
            if len(vals) != n:
                raise OnnxError(f"tensor {self.name}: {len(vals)} values ≠ {n}")
            if self.dtype == 10:            # float16 is stored as bits in int32_data
                a = np.array(vals, dtype=np.uint16).view(np.float16)
            else:
                a = np.array(vals, dtype=DTYPES[self.dtype])
        return a.astype(DTYPES[self.dtype], copy=False).reshape(self.dims)


@dataclass
class ValueInfo:
    name: str
    elem_type: int
    shape: list[int | str | None] | None     # None: no shape info. Dims are values, symbolic names, or None (unknown)


@dataclass
class Node:
    op_type: str
    domain: str
    inputs: list[str]
    outputs: list[str]
    attrs: dict[str, Any] = field(default_factory=dict)
    name: str = ""


@dataclass
class Graph:
    nodes: list[Node]
    initializers: dict[str, Tensor]
    inputs: list[ValueInfo]
    outputs: list[ValueInfo]


@dataclass
class Model:
    ir_version: int
    opsets: dict[str, int]
    graph: Graph


# ---- protobuf wire format ----------------------------------------------------------------------------------------

def _varint(buf: memoryview, pos: int) -> tuple[int, int]:
    result = shift = 0
    while True:
        if pos >= len(buf):
            raise OnnxError("protobuf ended early")
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, pos
        shift += 7
        if shift > 63:
            raise OnnxError("varint too long")


def _signed(v: int) -> int:
    return v - (1 << 64) if v >= 1 << 63 else v


def _fields(buf: memoryview) -> list[tuple[int, int, Any]]:
    """(field number, wire type, value). Value: int for varint, memoryview for length-delimited, bytes for 32/64-bit."""
    out = []
    pos = 0
    while pos < len(buf):
        key, pos = _varint(buf, pos)
        num, wt = key >> 3, key & 7
        if wt == 0:
            v, pos = _varint(buf, pos)
        elif wt == 2:
            n, pos = _varint(buf, pos)
            if pos + n > len(buf):
                raise OnnxError("protobuf length exceeds the buffer")
            v, pos = buf[pos:pos + n], pos + n
        elif wt == 5:
            if pos + 4 > len(buf):
                raise OnnxError("protobuf ended early")
            v, pos = bytes(buf[pos:pos + 4]), pos + 4
        elif wt == 1:
            if pos + 8 > len(buf):
                raise OnnxError("protobuf ended early")
            v, pos = bytes(buf[pos:pos + 8]), pos + 8
        else:
            raise OnnxError(f"protobuf wire type {wt}")
        out.append((num, wt, v))
    return out


def _str(v: Any) -> str:
    if not isinstance(v, memoryview):
        raise OnnxError("wire type of a string field")
    try:
        return bytes(v).decode()
    except UnicodeDecodeError:
        raise OnnxError("string is not UTF-8") from None


def _ints(wt: int, v: Any, signed: bool = True) -> list[int]:
    """repeated int64/int32: packed (length-delimited) or a single varint."""
    if wt == 0:
        return [_signed(v) if signed else v]
    if wt != 2:
        raise OnnxError("wire type of an integer list")
    out, pos = [], 0
    while pos < len(v):
        x, pos = _varint(v, pos)
        out.append(_signed(x) if signed else x)
    return out


def _floats(wt: int, v: Any) -> list[float]:
    if wt == 5:
        return [struct.unpack("<f", v)[0]]
    if wt != 2 or len(v) % 4:
        raise OnnxError("wire type of a float list")
    return list(struct.unpack(f"<{len(v) // 4}f", v))


def _doubles(wt: int, v: Any) -> list[float]:
    if wt == 1:
        return [struct.unpack("<d", v)[0]]
    if wt != 2 or len(v) % 8:
        raise OnnxError("wire type of a double list")
    return list(struct.unpack(f"<{len(v) // 8}d", v))


def _tensor(buf: memoryview) -> Tensor:
    dims: list[int] = []
    dtype, name = 0, ""
    raw: bytes | None = None
    values: list[Any] | None = None
    ext: dict[str, str] = {}
    location = 0
    for num, wt, v in _fields(buf):
        if num == 1:
            dims += _ints(wt, v)
        elif num == 2 and wt == 0:
            dtype = v
        elif num == 3:
            raise OnnxError("segmented tensors are not accepted")
        elif num == 4:
            values = (values or []) + _floats(wt, v)
        elif num in (5, 7):                         # int32_data, int64_data
            values = (values or []) + _ints(wt, v)
        elif num == 8:
            name = _str(v)
        elif num == 9:
            raw = bytes(v)
        elif num == 10:
            values = (values or []) + _doubles(wt, v)
        elif num == 13:                             # external_data: StringStringEntryProto
            kv = {n: _str(x) for n, _, x in _fields(v) if n in (1, 2)}
            if 1 in kv:
                ext[kv[1]] = kv.get(2, "")
        elif num == 14 and wt == 0:
            location = v
    if len(dims) > MAX_DIMS or any(d < 0 for d in dims):
        raise OnnxError(f"tensor {name}: dims {dims}")
    return Tensor(name, tuple(dims), dtype, raw, values, ext if location == 1 else None)


def _attr(buf: memoryview) -> tuple[str, Any]:
    name = ""
    f: float | None = None
    i: int | None = None
    s: str | None = None
    t: Tensor | None = None
    floats: list[float] = []
    ints: list[int] = []
    strings: list[str] = []
    has_graph = False
    atype = 0
    for num, wt, v in _fields(buf):
        if num == 1:
            name = _str(v)
        elif num == 2 and wt == 5:
            f = struct.unpack("<f", v)[0]
        elif num == 3 and wt == 0:
            i = _signed(v)
        elif num == 4:
            s = bytes(v).decode(errors="replace")
        elif num == 5:
            t = _tensor(v)
        elif num in (6, 11):
            has_graph = True
        elif num == 7:
            floats += _floats(wt, v)
        elif num == 8:
            ints += _ints(wt, v)
        elif num == 9:
            strings.append(bytes(v).decode(errors="replace"))
        elif num == 20 and wt == 0:
            atype = v
    # AttributeType: FLOAT 1, INT 2, STRING 3, TENSOR 4, GRAPH 5, FLOATS 6, INTS 7, STRINGS 8
    by_type = {1: f, 2: i, 3: s, 4: t, 6: floats, 7: ints, 8: strings}
    if atype in by_type and by_type[atype] is not None:
        return name, by_type[atype]
    if has_graph or atype in (5, 10):
        return name, Subgraph()
    for v in (f, i, s, t):                          # old files without the type field
        if v is not None:
            return name, v
    return name, floats or ints or strings


class Subgraph:
    """Placeholder for a subgraph attribute (contents are not read)."""

    def __repr__(self) -> str:
        return "Subgraph()"


def _node(buf: memoryview) -> Node:
    n = Node("", "", [], [])
    for num, _, v in _fields(buf):
        if num == 1:
            n.inputs.append(_str(v))
        elif num == 2:
            n.outputs.append(_str(v))
        elif num == 3:
            n.name = _str(v)
        elif num == 4:
            n.op_type = _str(v)
        elif num == 5:
            k, val = _attr(v)
            n.attrs[k] = val
        elif num == 7:
            n.domain = _str(v)
    return n


def _value_info(buf: memoryview) -> ValueInfo:
    name, elem, shape = "", 0, None
    for num, _, v in _fields(buf):
        if num == 1:
            name = _str(v)
        elif num == 2:                              # TypeProto
            for tn, _, tv in _fields(v):
                if tn != 1:                         # tensor_type only
                    continue
                for nn, nwt, nv in _fields(tv):
                    if nn == 1 and nwt == 0:
                        elem = nv
                    elif nn == 2:                   # TensorShapeProto
                        shape = []
                        for dn, _, dv in _fields(nv):
                            if dn != 1:
                                continue
                            dim: int | str | None = None
                            for xn, xwt, xv in _fields(dv):
                                if xn == 1 and xwt == 0:
                                    dim = _signed(xv)
                                elif xn == 2:
                                    dim = _str(xv)
                            shape.append(dim)
                        if len(shape) > MAX_DIMS:
                            raise OnnxError(f"{name}: {len(shape)} dims")
    return ValueInfo(name, elem, shape)


def _graph(buf: memoryview) -> Graph:
    g = Graph([], {}, [], [])
    for num, _, v in _fields(buf):
        if num == 1:
            g.nodes.append(_node(v))
            if len(g.nodes) > MAX_NODES:
                raise OnnxError(f"more than {MAX_NODES} nodes")
        elif num == 5:
            t = _tensor(v)
            g.initializers[t.name] = t
        elif num == 11:
            g.inputs.append(_value_info(v))
        elif num == 12:
            g.outputs.append(_value_info(v))
        elif num == 15:
            raise OnnxError("sparse initializers (sparse_initializer) are not accepted")
    return g


def parse(data: bytes) -> Model:
    """ONNX ModelProto bytes → Model. OnnxError if malformed."""
    buf = memoryview(data)
    ir, opsets, graph = 0, {}, None
    for num, wt, v in _fields(buf):
        if num == 1 and wt == 0:
            ir = v
        elif num == 8:
            domain, version = "", 0
            for n, w, x in _fields(v):
                if n == 1:
                    domain = _str(x)
                elif n == 2 and w == 0:
                    version = x
            opsets[domain] = version
        elif num == 7:
            graph = _graph(v)
    if graph is None or not graph.nodes:
        raise OnnxError("no ONNX graph")
    return Model(ir, opsets, graph)
