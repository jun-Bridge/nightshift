"""Memory planning and job recording.

plan(g): lowers each node once with fake addresses to measure the buffers its plan needs, then places everything.
  - Arena (reused on every call): run-node outputs and temporaries that live only for one node (maxpool indices,
    A packing, padding, ...). Blocks whose lifetimes do not overlap share space (memory.assign).
  - Constant region (written once at record time): const data, prepare-node outputs and temporaries, and tables a
    plan requested together with their contents (tile tables, ...).
  - External: the caller supplies addresses for input and param.
record(plan, bind, arena_base, const_base): lowers again with real addresses to produce the steps (kernel source,
  dispatches) and the bytes for the constant region. An error if the two passes request buffers in a different order
  or size (a plan function's sizes changed with the address).
"""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass, field
from typing import Any

from . import memory
from .ir import Graph, Node, Storage, Value
from .lower import Step, Unsupported, lower

FAKE_DATA = 0x1000_0000
FAKE_TEMP = 0x2000_0000


@dataclass
class Slot:
    region: str         # "arena" | "const"
    offset: int
    size: int
    has_data: bool


@dataclass
class Plan:
    graph: Graph
    prepare: list[Node]
    run: list[Node]
    where: dict[Storage, tuple[str, int]]       # storage placed by G → (region, offset)
    scratch: dict[Node, list[Slot]]
    externals: list[Storage]
    arena_bytes: int
    const_bytes: int
    naive_arena_bytes: int                      # size without reuse (for reporting)
    blocks: list[memory.Block] = field(default_factory=list)
    offsets: dict[Hashable, int] = field(default_factory=dict)


@dataclass
class Recording:
    prepare: list[tuple[Node, list[Step]]]
    run: list[tuple[Node, list[Step]]]
    const_writes: list[tuple[int, bytes]]       # constant region offset, bytes
    address: dict[Storage, int]

    def addr(self, v: Value) -> int:
        return self.address[v.storage] + v.offset * v.itemsize


def _measure(n: Node) -> list[tuple[int, bool]]:
    sizes: list[tuple[int, bool]] = []

    def alloc(nb: int, data: bytes | None) -> int:
        sizes.append((nb, data is not None))
        return FAKE_TEMP
    try:
        lower(n, lambda v: FAKE_DATA + v.offset * v.itemsize, alloc)
    except Unsupported as e:
        raise Unsupported(f"{n}: {e}") from e
    return sizes


def plan(g: Graph) -> Plan:
    prepare = [n for n in g.nodes if n.prepare]
    run = [n for n in g.nodes if not n.prepare]
    reqs = {n: _measure(n) for n in prepare + run}
    where: dict[Storage, tuple[str, int]] = {}
    scratch: dict[Node, list[Slot]] = {n: [] for n in prepare + run}

    # constant region: stacked in order (written once, lives for good)
    const_off = 0

    def const_slot(size: int) -> int:
        nonlocal const_off
        at = const_off
        const_off = memory._up(at + size + memory.PAD)
        return at
    consts = []
    for n in g.nodes:
        for v in n.inputs:
            if v is not None and v.storage.kind == "const" and v.storage not in where:
                where[v.storage] = ("const", const_slot(v.storage.nbytes))
                consts.append(v.storage)
    for n in prepare:
        for o in n.outputs:
            where[o.storage] = ("const", const_slot(o.storage.nbytes))
        scratch[n] = [Slot("const", const_slot(nb), nb, d) for nb, d in reqs[n]]

    # arena: run-node outputs and temporaries. step i = run[i]
    last: dict[Storage, int] = {}
    for i, n in enumerate(run):
        for v in n.inputs:
            if v is not None:
                last[v.storage] = i
    pinned = {v.storage for v in g.outputs}
    blocks: list[memory.Block] = []
    for v in g.inputs:                          # input slots owned by G: filled before step 0, live until last use
        if v.storage.kind == "slot":
            blocks.append(memory.Block(v.storage, v.storage.nbytes, 0,
                                       len(run) if v.storage in pinned else last.get(v.storage, 0)))
    for i, n in enumerate(run):
        for o in n.outputs:
            if o.storage.kind != "temp":            # nodes that write graph inputs (assign, in-place index_copy)
                continue
            end = len(run) if o.storage in pinned else max(i, last.get(o.storage, i))
            blocks.append(memory.Block(o.storage, o.storage.nbytes, i, end))
        for j, (nb, has_data) in enumerate(reqs[n]):
            if has_data:
                scratch[n].append(Slot("const", const_slot(nb), nb, True))
            else:
                blocks.append(memory.Block((n, j), nb, i, i))
                scratch[n].append(Slot("arena", -1, nb, False))
    offsets, arena = memory.assign(blocks)
    for b in blocks:
        if isinstance(b.key, Storage):
            where[b.key] = ("arena", offsets[b.key])
    for n in run:                               # run-node slot j = request j (stacked in the same order)
        for j, s in enumerate(scratch[n]):
            if s.region == "arena":
                s.offset = offsets[(n, j)]
    externals = [v.storage for v in g.inputs + g.params if v.storage.kind != "slot"]
    naive = sum(memory._up(b.size + memory.PAD) for b in blocks)
    return Plan(g, prepare, run, where, scratch, externals, arena, const_off, naive, blocks, offsets)


def record(p: Plan, bind: dict[Storage, int], arena_base: int, const_base: int) -> Recording:
    address: dict[Storage, int] = {}
    for st, (region, off) in p.where.items():
        address[st] = (arena_base if region == "arena" else const_base) + off
    for st in p.externals:
        if st not in bind:
            raise ValueError(f"no address for external buffer {st.name}")
        address[st] = bind[st]
    for v in p.graph.outputs:
        if v.storage not in address:
            raise ValueError(f"no location for output {v.name}")

    def addr(v: Value) -> int:
        return address[v.storage] + v.offset * v.itemsize

    writes: list[tuple[int, bytes]] = [(p.where[st][1], st.data or b"") for st in p.where
                                       if st.kind == "const" and p.where[st][0] == "const"]

    def lower_all(nodes: list[Node]) -> list[tuple[Node, list[Step]]]:
        out = []
        for n in nodes:
            slots = iter(p.scratch[n])

            def alloc(nb: int, data: bytes | None) -> int:
                s = next(slots, None)
                if s is None or s.size != nb or s.has_data != (data is not None):
                    raise RuntimeError(f"{n}: plan function's buffer requests differ from the first measurement")
                if data is not None:
                    writes.append((s.offset, bytes(data)))
                return (arena_base if s.region == "arena" else const_base) + s.offset
            steps = lower(n, addr, alloc)
            if next(slots, None) is not None:
                raise RuntimeError(f"{n}: plan function requested fewer buffers than the first measurement")
            out.append((n, steps))
        return out
    return Recording(lower_all(p.prepare), lower_all(p.run), writes, address)


def report(p: Plan) -> dict[str, Any]:
    return {"nodes": len(p.run), "prepare_nodes": len(p.prepare), "arena_bytes": p.arena_bytes,
            "naive_arena_bytes": p.naive_arena_bytes, "const_bytes": p.const_bytes}
