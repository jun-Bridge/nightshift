"""Runs a recorded graph on libqpu (qpu_native, ctypes). Used by the HTTP secondary path. Does not use PyTorch.

Loaded(dev, plan, bind, binary):
  - Allocates the arena and constant-region BOs, fixes addresses with record, then writes the constant region.
  - Kernel code gets one BO per source (binary(source) → bytes; in production, prebuilt binaries checked by SHA-256).
  - Uniforms for all jobs are written back to back into one BO.
  - Each job attaches only the BOs it uses (attaching all makes submit cost scale with the BO count).
  - Prepare jobs run once here; run() resubmits the recorded job list unchanged (qe_joblist).
"""

from __future__ import annotations

import bisect
import ctypes
from collections.abc import Callable
from typing import Any

from qpu_native import QE_OK, Bo, CsdJob, Device, JobList, write_bytes

from . import memory
from .ir import Storage, Value
from .recorder import Plan, Recording, record
from .lower import Step


class GraphRunError(RuntimeError):
    """Wait timeout or GPU reset."""


def _referenced(bufs: list[Bo], uniforms: list[int], refs: tuple[int, ...]) -> list[Bo]:
    addrs = sorted({v & 0xFFFFFFFF for v in uniforms} | set(refs))
    out = []
    for bo in bufs:
        i = bisect.bisect_left(addrs, bo.gpu_addr)
        if i < len(addrs) and addrs[i] < bo.gpu_addr + bo.size:
            out.append(bo)
    return out


class Loaded:
    def __init__(self, dev: Device, plan: Plan, bind: dict[Storage, Bo], binary: Callable[[str], bytes],
                 timeout_s: float = 10.0) -> None:
        self.dev, self.plan, self.timeout_ns = dev, plan, int(timeout_s * 1e9)
        self.owned: list[Bo] = []
        self.lists: list[JobList] = []
        try:
            self.arena = self._alloc(plan.arena_bytes + memory.TAIL)
            self.consts = self._alloc(plan.const_bytes + memory.TAIL)
            self.rec: Recording = record(plan, {st: bo.gpu_addr for st, bo in bind.items()}, self.arena.gpu_addr,
                                         self.consts.gpu_addr)
            for off, data in self.rec.const_writes:
                write_bytes(self.consts, data, off)
            data_bos = [self.arena, self.consts, *bind.values()]
            self.code: dict[str, Bo] = {}
            self.resets = dev.reset_count()
            prep = self._joblist([s for _, steps in self.rec.prepare for s in steps], binary, data_bos)
            self.run_list = self._joblist([s for _, steps in self.rec.run for s in steps], binary, data_bos)
            if len(prep):
                self._submit(prep)
        except BaseException:
            self.close()
            raise

    def _alloc(self, size: int) -> Bo:
        bo = self.dev.alloc(-(-max(size, 1) // 4096) * 4096)
        self.owned.append(bo)
        return bo

    def _joblist(self, steps: list[Step], binary: Callable[[str], bytes], data_bos: list[Bo]) -> JobList:
        dispatches = [(src, d) for src, ds in steps for d in ds]
        words = [v & 0xFFFFFFFF for _, d in dispatches for v in (d.uniforms or [0])]
        unif = self._alloc(4 * len(words))
        write_bytes(unif, b"".join(w.to_bytes(4, "little") for w in words))
        jl = JobList(self.dev.lib)
        self.lists.append(jl)
        at = 0
        for src, d in dispatches:
            if src not in self.code:
                blob = binary(src)
                self.code[src] = self._alloc(len(blob))
                write_bytes(self.code[src], blob)
            code = self.code[src]
            bos = _referenced(data_bos, list(d.uniforms), tuple(d.refs))
            handles = (ctypes.c_uint32 * (2 + len(bos)))(code.handle, unif.handle, *(b.handle for b in bos))
            job = CsdJob()
            job.wg_count[:] = list(d.wg_count)
            job.wg_size, job.wgs_per_sg, job.flags = d.wg_size, d.wgs_per_sg, d.flags
            job.shader_addr, job.uniforms_addr = code.gpu_addr, unif.gpu_addr + 4 * at
            job.bo_handles, job.bo_count = handles, len(handles)
            jl.add(job)                     # libqpu keeps its own copy of the config and handles
            at += max(1, len(d.uniforms))
        return jl

    def _submit(self, jl: JobList) -> None:
        self.dev.submit_list(jl)
        status = self.dev.wait_idle(self.timeout_ns)
        now = self.dev.reset_count()
        if now != self.resets:
            self.resets = now
            raise GraphRunError("GPU was reset. The results of this run were discarded")
        if status != QE_OK:
            raise GraphRunError(f"job list did not finish in time (status {status})")

    def run(self) -> None:
        """Submits the recorded run job list and waits for it to finish."""
        self._submit(self.run_list)

    def addr(self, v: Value) -> int:
        return self.rec.addr(v)

    def read(self, v: Value) -> bytes:
        """Bytes of output v (contiguous)."""
        if not v.is_contiguous():
            raise ValueError("only contiguous values can be read")
        bo = self._bo_of(self.addr(v))
        n = v.numel * v.itemsize
        return bytes((ctypes.c_char * n).from_address(bo.cpu_ptr + self.addr(v) - bo.gpu_addr))

    def _bo_of(self, addr: int) -> Any:
        for bo in [self.arena, self.consts]:
            if bo.gpu_addr <= addr < bo.gpu_addr + bo.size:
                return bo
        raise ValueError("address outside the regions owned by G")

    def stats(self) -> dict[str, int]:
        return {"jobs": len(self.run_list), "kernels": len(self.code)}

    def close(self) -> None:
        for jl in self.lists:
            jl.close()
        self.lists = []
        for bo in self.owned:
            self.dev.free(bo)
        self.owned = []
