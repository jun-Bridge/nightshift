"""Fused LLM kernels: emit one kernel for a pattern G folded, to cut the job count in decoding.

- rmsnorm: out = w · (x · rsqrt(mean(x²) + eps)) over the last dimension n (multiple of 16). One workgroup = one row.
  Pass 1: 16 lanes stride over x 16 at a time and split the sum of squares. The 16 lane sums are written to a slot
  (64 B per row), and after the write completes every lane reads all 16 in the same order and adds them (cross-lane
  reduction). r = rsqrt(sum·(1/n) + eps) (SFU).
  Pass 2: compute x·r, multiply by w and write (same multiply order as torch Qwen2RMSNorm; only the mean uses
  sum·(1/n) instead of sum/n). Run separately this was 7 jobs: square, mean (two), add, rsqrt, mul, mul.
- layernorm (BERT style): out = (x - mean)·rstd·w + b, rstd = rsqrt(var + eps), var = mean((x - mean)²) (population).
  Same skeleton as rmsnorm with three sweeps: sum → mean, squared deviations → rstd, output. The lane reduction slot
  is 192 B per row (64 B each for sum and variance + a slot where lanes other than 0 dump their mean/rstd writes).
  Only lane 0 writes mean and rstd, one word per row (the two auxiliary outputs of torch native_layer_norm).
- layernorm fp16 variant (half=True): x, w, b, output, mean and rstd are fp16. Each lane reads two neighbouring elements
  as one word (.l/.h unpack) and writes the two results as one word via vfpack (n multiple of 32, row bytes multiple
  of 4). mean/rstd use 16-bit stores (two config uniforms). rmsnorm has no fp16 variant: on the fp16 device path the
  model computes RMSNorm in fp32 (Qwen2RMSNorm), and the G compile path does not create fp16 regions (15-1 Out).
"""

from __future__ import annotations


from .eltwise import CFG_U16_STORE, MAX_YZ, _mul32, _Regs, f32bits
from .matmul import Alloc, Step
from .sgemm import END, FLAGS, Dispatch


def rmsnorm_source() -> str:
    """uniform: x address (row 0), x row bytes, n/16, w address, output address (row 0), output row bytes, slot address,
    1/n, eps."""
    rg = _Regs()
    xa, xrow, vecs, wa, oa, orow, sc, invn, eps = (rg.take() for _ in range(9))
    row, l4, px, pw, po, cnt, acc, c64, rr = (rg.take() for _ in range(9))
    lines = [f"nop ; nop ; ldunifrf.{r}" for r in (xa, xrow, vecs, wa, oa, orow, sc, invn, eps)]
    lines += ["shl r0, rf0, -16 ; nop", f"shr {row}, r0, -16 ; nop", "eidx r0 ; nop", f"shl {l4}, r0, 2 ; nop",
              "nop ; mov r0, 8", f"shl {c64}, r0, 3 ; nop"]
    lines += _mul32("r2", row, xrow) + [f"add {xa}, {xa}, r2 ; nop"]
    lines += _mul32("r2", row, orow) + [f"add {oa}, {oa}, r2 ; nop"]
    lines += ["shl r0, " + row + ", 6 ; nop", f"add {sc}, {sc}, r0 ; nop"]        # slot = row·64
    # pass 1: sum of squares
    lines += [f"add {px}, {xa}, {l4} ; nop", f"nop ; mov {cnt}, {vecs}", f"nop ; mov {acc}, 0", "sq:",
              f"add {px}, {px}, {c64} ; mov tmua, {px}", "nop ; nop ; ldtmu.r0", "nop ; fmul r1, r0, r0",
              f"fadd {acc}, {acc}, r1 ; nop", f"sub.pushz {cnt}, {cnt}, 1 ; nop", "b.anyna sq", "nop ; nop", "nop ; nop",
              "nop ; nop"]
    # write the 16 lane sums to the slot, wait, then every lane reads and adds them in the same order
    lines += [f"nop ; mov tmud, {acc}", f"add tmua, {sc}, {l4} ; nop", "tmuwt - ; nop", f"nop ; mov r2, {sc}",
              "nop ; mov r3, 0"]
    for half in range(2):
        lines += [f"add r2, r2, 4 ; mov tmua, r2" for _ in range(8)]
        lines += ["nop ; nop ; ldtmu.r0", "fadd r3, r3, r0 ; nop"] * 8
    lines += [f"nop ; fmul r0, r3, {invn}", f"fadd r0, r0, {eps} ; nop", "nop ; mov rsqrt, r0", "nop ; nop", "nop ; nop",
              f"nop ; mov {rr}, r4"]
    # pass 2: out = w·(x·r)
    lines += [f"add {px}, {xa}, {l4} ; nop", f"add {pw}, {wa}, {l4} ; nop", f"add {po}, {oa}, {l4} ; nop",
              f"nop ; mov {cnt}, {vecs}", "nm:",
              f"add {px}, {px}, {c64} ; mov tmua, {px}", f"add {pw}, {pw}, {c64} ; mov tmua, {pw}",
              "nop ; nop ; ldtmu.r0", "nop ; nop ; ldtmu.r1", f"nop ; fmul r0, r0, {rr}", "nop ; fmul r0, r1, r0",
              "nop ; mov tmud, r0", f"add {po}, {po}, {c64} ; mov tmua, {po}",
              f"sub.pushz {cnt}, {cnt}, 1 ; nop", "b.anyna nm", "nop ; nop", "nop ; nop", "nop ; nop",
              "tmuwt - ; nop"]
    return "\n".join(lines) + "\n" + END


def plan_rmsnorm(x: int, rows: int, n: int, xrow: int, w: int, out: int, orow: int, eps: float,
                 alloc: Alloc) -> list[Step]:
    """rows rows of x (n contiguous per row, row stride xrow bytes) → out (row stride orow). w is n contiguous."""
    if n % 16 or n <= 0 or rows <= 0 or rows > MAX_YZ or max(xrow, orow) >= 1 << 24:
        raise ValueError(f"rmsnorm rows {rows}, length {n} (multiple of 16), strides")
    sc = alloc(rows * 64, None)
    uni = [x, xrow, n // 16, w, out, orow, sc, f32bits(1.0 / n), f32bits(eps)]
    return [(rmsnorm_source(), [Dispatch((rows, 1, 1), 16, 16, FLAGS, uni)])]


def _lane_sum(acc: str, slot: str, l4: str) -> list[str]:
    """Each lane writes acc to the slot (64 B) and waits, then every lane reads all 16 in the same order into r3."""
    lines = [f"nop ; mov tmud, {acc}", f"add tmua, {slot}, {l4} ; nop", "tmuwt - ; nop", f"nop ; mov r2, {slot}",
             "nop ; mov r3, 0"]
    for _ in range(2):
        lines += ["add r2, r2, 4 ; mov tmua, r2" for _ in range(8)]
        lines += ["nop ; nop ; ldtmu.r0", "fadd r3, r3, r0 ; nop"] * 8
    return lines


def layernorm_source(half: bool = False) -> str:
    """uniform: x address (row 0), x row bytes, n/16, w address, b address, output address (row 0), output row bytes,
    slot address, 1/n, eps, mean address (row 0), rstd address (row 0). mean/rstd are one fp32 per row (contiguous).
    With half: n/32 (two elements per lane word), mean/rstd are fp16 (2 bytes per row), and two 16-bit store configs
    follow at the end of the uniforms."""
    rg = _Regs()
    xa, xrow, vecs, wa, ba, oa, orow, sc, invn, eps, ma, ra = (rg.take() for _ in range(12))
    row, l4, px, pw, pb, po, cnt, acc, c64, mean, rr, sc2, dmy = (rg.take() for _ in range(13))
    hv = rg.take() if half else ""
    lines = [f"nop ; nop ; ldunifrf.{r}" for r in (xa, xrow, vecs, wa, ba, oa, orow, sc, invn, eps, ma, ra)]
    lines += ["shl r0, rf0, -16 ; nop", f"shr {row}, r0, -16 ; nop", "eidx r0 ; nop", f"shl {l4}, r0, 2 ; nop",
              "nop ; mov r0, 8", f"shl {c64}, r0, 3 ; nop"]
    lines += _mul32("r2", row, xrow) + [f"add {xa}, {xa}, r2 ; nop"]
    lines += _mul32("r2", row, orow) + [f"add {oa}, {oa}, r2 ; nop"]
    lines += [f"shl r0, {row}, 7 ; nop", f"add {sc}, {sc}, r0 ; nop", f"shl r0, {row}, 6 ; nop",
              f"add {sc}, {sc}, r0 ; nop",                                            # slot = row·192
              f"add {sc2}, {sc}, {c64} ; nop", f"add r0, {sc2}, {c64} ; nop", f"add {dmy}, r0, {l4} ; nop",
              f"shl r0, {row}, {1 if half else 2} ; nop", f"add {ma}, {ma}, r0 ; nop", f"add {ra}, {ra}, r0 ; nop"]

    def sweep(label: str, body: list[str]) -> list[str]:
        return [f"add {px}, {xa}, {l4} ; nop", f"nop ; mov {cnt}, {vecs}", f"nop ; mov {acc}, 0", f"{label}:",
                f"add {px}, {px}, {c64} ; mov tmua, {px}", "nop ; nop ; ldtmu.r0", *body,
                f"sub.pushz {cnt}, {cnt}, 1 ; nop", f"b.anyna {label}", "nop ; nop", "nop ; nop", "nop ; nop"]
    # pass 1: sum → mean
    halves = ("l", "h") if half else ("",)
    up = (lambda r, q: f"{r}.{q}") if half else (lambda r, q: r)
    lines += sweep("s1", [f"fadd {acc}, {acc}, {up('r0', q)} ; nop" for q in halves])
    lines += _lane_sum(acc, sc, l4) + [f"nop ; fmul {mean}, r3, {invn}"]
    # pass 2: sum of squared deviations → rstd
    if half:
        lines += sweep("s2", [ln for q in halves for ln in (f"fsub r1, r0.{q}, {mean} ; nop", "nop ; fmul r1, r1, r1",
                                                           f"fadd {acc}, {acc}, r1 ; nop")])
    else:
        lines += sweep("s2", [f"fsub r0, r0, {mean} ; nop", "nop ; fmul r1, r0, r0", f"fadd {acc}, {acc}, r1 ; nop"])
    lines += _lane_sum(acc, sc2, l4)
    lines += [f"nop ; fmul r0, r3, {invn}", f"fadd r0, r0, {eps} ; nop", "nop ; mov rsqrt, r0", "nop ; nop",
              "nop ; nop", f"nop ; mov {rr}, r4"]
    # pass 3: out = (x - mean)·rstd·w + b
    lines += [f"add {px}, {xa}, {l4} ; nop", f"add {pw}, {wa}, {l4} ; nop", f"add {pb}, {ba}, {l4} ; nop",
              f"add {po}, {oa}, {l4} ; nop", f"nop ; mov {cnt}, {vecs}", "s3:",
              f"add {px}, {px}, {c64} ; mov tmua, {px}", f"add {pw}, {pw}, {c64} ; mov tmua, {pw}",
              f"add {pb}, {pb}, {c64} ; mov tmua, {pb}",
              "nop ; nop ; ldtmu.r0", "nop ; nop ; ldtmu.r1", "nop ; nop ; ldtmu.r2"]
    if half:                                        # two elements: low in r3, high in hv, then vfpack
        for q, d in (("l", "r3"), ("h", hv)):
            lines += [f"fsub {d}, r0.{q}, {mean} ; nop", f"nop ; fmul {d}, {d}, {rr}", f"nop ; fmul {d}, {d}, r1.{q}",
                      f"fadd {d}, {d}, r2.{q} ; nop"]
        lines.append(f"vfpack tmud, r3, {hv} ; nop")
    else:
        lines += [f"fsub r0, r0, {mean} ; nop", f"nop ; fmul r0, r0, {rr}", "nop ; fmul r0, r0, r1",
                  "fadd r0, r0, r2 ; nop", "nop ; mov tmud, r0"]
    lines += [f"add {po}, {po}, {c64} ; mov tmua, {po}",
              f"sub.pushz {cnt}, {cnt}, 1 ; nop", "b.anyna s3", "nop ; nop", "nop ; nop", "nop ; nop"]
    # mean/rstd: only lane 0 gets the real address, other lanes write to the dump slot
    st = "tmuau" if half else "tmua"
    if half:
        lines += [f"nop ; fmov {mean}.l, {mean}", f"nop ; fmov {rr}.l, {rr}"]
    lines += [f"or.pushz r1, {l4}, {l4} ; nop", f"nop ; mov r2, {dmy}", f"nop ; mov.ifa r2, {ma}",
              f"nop ; mov tmud, {mean}", f"nop ; mov {st}, r2", f"nop ; mov r2, {dmy}", f"nop ; mov.ifa r2, {ra}",
              f"nop ; mov tmud, {rr}", f"nop ; mov {st}, r2", "tmuwt - ; nop"]
    return "\n".join(lines) + "\n" + END


def plan_layernorm(x: int, rows: int, n: int, xrow: int, w: int, b: int, out: int, orow: int, mean: int, rstd: int,
                   eps: float, alloc: Alloc, half: bool = False) -> list[Step]:
    """rows rows of x (n contiguous per row, row stride xrow bytes) → out (row stride orow), mean/rstd (one per row,
    contiguous). w, b are n contiguous. With half everything is fp16, n is a multiple of 32, and addresses and row bytes
    are multiples of 4."""
    step = 32 if half else 16
    if n % step or n <= 0 or rows <= 0 or rows > MAX_YZ or max(xrow, orow) >= 1 << 24:
        raise ValueError(f"layernorm rows {rows}, length {n} (multiple of {step}), strides")
    if half and any(v % 4 for v in (x, xrow, w, b, out, orow)):
        raise ValueError("fp16 layernorm: addresses and row bytes must be multiples of 4")
    sc = alloc(rows * 192, None)
    uni = [x, xrow, n // step, w, b, out, orow, sc, f32bits(1.0 / n), f32bits(eps), mean, rstd]
    if half:
        uni += [CFG_U16_STORE] * 2
    return [(layernorm_source(half), [Dispatch((rows, 1, 1), 16, 16, FLAGS, uni)])]


SOURCES = {"llm/rmsnorm.qasm": rmsnorm_source, "llm/layernorm.qasm": layernorm_source,
           "llm/layernorm_h.qasm": lambda: layernorm_source(True)}
