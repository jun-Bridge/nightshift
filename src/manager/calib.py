"""int8 calibration for the HTTP side path. Applies the same rules as the driver quantize
(driver/python/qpu_engine/_quant.py) with numpy and G graphs (the manager service has no PyTorch).

Pass 1: add the inputs of target layers (int8 compute forms: groups=1 conv, Gemm) as extra outputs of the fp32 graph
     (onnx2g mode "taps"), run it on each calibration input, and collect value samples (SAMPLE_CAP per layer, 1024 per
     input even after the cap is reached, fixed seed) plus the exact min and max. The clipping range with the lowest
     mean squared quantization error sets the activation scale s_x and zero point zp
     (per tensor, asymmetric, -128..127, x ≈ s_x·(q - zp)). Same formula as the driver _act_qparams.
Pass 2: for each target layer, a graph that emits both the fp32 and the int8 output from the same input (mode "sqnr")
     measures SQNR over the first SQNR_SAMPLES inputs. Below 20 dB the layer keeps fp16-rounded weights (promoted).
     Depthwise (groups>1) uses int8 weights (dequant_weight) with fp32 compute and is promoted by the same rule.
Result (quant): layer → {"kind": "int8"|"int8_weight"|"fp16", "s_x": float|None, "zp": int|None, "sqnr_db": float}.
Stored as is in scales.json; on reload the int8 graph is built from it without reading the calibration data again.
Calibration inputs are read one at a time through LazyInputs (400 images of 224×224 are about 241 MB; holding them all
would exceed the 300 MiB manager container limit on a 1GB Pi).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Any

import numpy as np

Q_LO, Q_HI = -128.0, 127.0
SQNR_MIN_DB = 20.0
SQNR_SAMPLES = 64
CLIP_RATIOS = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5, 0.45, 0.4, 0.35, 0.3)
SAMPLE_CAP = 1 << 16

Runner = Callable[[np.ndarray], dict[str, list[np.ndarray]]]   # one input → layer → tap values


def act_qparams(lo: float, hi: float) -> tuple[float, int]:
    """Range [lo, hi] (widened to include 0) → (s_x, zp) (same formula as the driver act_qparams)."""
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    if not hi > lo:
        return 1.0, 0
    s = (hi - lo) / (Q_HI - Q_LO)
    return s, int(min(max(round(Q_LO - lo / s), Q_LO), Q_HI))


def _act_err(samples: np.ndarray, lo: float, hi: float) -> float:
    s, zp = act_qparams(lo, hi)
    q = np.clip(np.round(samples / np.float32(s)) + zp, Q_LO, Q_HI)
    return float(np.mean(((q - zp) * np.float32(s) - samples).astype(np.float64) ** 2))


def search_qparams(samples: np.ndarray, lo: float, hi: float) -> tuple[float, int]:
    """Value samples and exact min/max → (s_x, zp) of the clipping range with the lowest mean squared error. Picks one
    ratio from CLIP_RATIOS for the upper end, lower end, then upper end again (same as the driver _act_qparams)."""
    samples = samples.astype(np.float32, copy=False)
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    if not hi > lo:
        return 1.0, 0
    r_lo, r_hi = 1.0, 1.0
    for side in ("hi", "lo", "hi"):
        if (lo if side == "lo" else hi) == 0:
            continue
        errs = {r: _act_err(samples, lo * (r if side == "lo" else r_lo), hi * (r if side == "hi" else r_hi))
                for r in CLIP_RATIOS}
        best = min(errs, key=lambda r: (errs[r], -r))
        r_lo, r_hi = (best, r_hi) if side == "lo" else (r_lo, best)
    return act_qparams(lo * r_lo, hi * r_hi)


def sqnr_db(signal: float, noise: float) -> float:
    if noise == 0:
        return math.inf
    return 10 * math.log10(signal / noise) if signal > 0 else -math.inf


class LazyInputs:
    """Calibration inputs as a name list plus a loader. Each of the two passes rereads them one at a time."""

    def __init__(self, names: Sequence[str], load: Callable[[str], np.ndarray]) -> None:
        self.names, self.load = list(names), load

    def __len__(self) -> int:
        return len(self.names)

    def __iter__(self) -> Iterator[np.ndarray]:
        return (self.load(n) for n in self.names)


def collect_scales(run_taps: Runner, inputs: Iterable[np.ndarray],
                   targets: Sequence[str]) -> dict[str, tuple[float, int]]:
    """Calibration pass 1: layer → (s_x, zp)."""
    rng = np.random.default_rng(0)
    samples: dict[str, list[np.ndarray]] = {t: [] for t in targets}
    counts = dict.fromkeys(targets, 0)
    ranges = {t: [math.inf, -math.inf] for t in targets}
    for x in inputs:
        taps = run_taps(x)
        for t in targets:
            v = taps[t][0].reshape(-1)
            if v.size:
                ranges[t][0] = min(ranges[t][0], float(v.min()))
                ranges[t][1] = max(ranges[t][1], float(v.max()))
            want = max(SAMPLE_CAP - counts[t], 1024)
            take = v if v.size <= want else v[rng.integers(0, v.size, want)]
            samples[t].append(take)
            counts[t] += take.size
    return {t: search_qparams(np.concatenate(v), *ranges[t]) if v else (1.0, 0) for t, v in samples.items()}


def measure_sqnr(run_pairs: Runner, inputs: Iterable[np.ndarray], targets: Sequence[str]) -> dict[str, float]:
    """Calibration pass 2: layer → SQNR (dB) over the first SQNR_SAMPLES inputs."""
    sums = {t: [0.0, 0.0] for t in targets}
    for x in itertools.islice(inputs, SQNR_SAMPLES):
        taps = run_pairs(x)
        for t in targets:
            y, yq = (a.astype(np.float64) for a in taps[t])
            sums[t][0] += float((y ** 2).sum())
            sums[t][1] += float(((y - yq) ** 2).sum())
    return {t: sqnr_db(*sums[t]) for t in targets}


def plan(kinds: dict[str, str], scales: dict[str, tuple[float, int]]) -> dict[str, dict[str, Any]]:
    """quant before pass 2: conv and linear get int8 (s_x, zp), wconv gets int8_weight."""
    out = {}
    for name, k in kinds.items():
        s_x, zp = scales.get(name, (None, None))
        out[name] = {"kind": "int8_weight" if k == "wconv" else "int8", "s_x": s_x, "zp": zp}
    return out


def decide(quant: dict[str, dict[str, Any]], dbs: dict[str, float]) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Promote by the SQNR threshold. Returns (quant, names of promoted layers)."""
    out, promoted = {}, []
    for name, q in quant.items():
        db = dbs.get(name, math.inf)
        e = dict(q, sqnr_db=db if math.isfinite(db) else (999.0 if db > 0 else -999.0))
        if db < SQNR_MIN_DB:
            e["kind"] = "fp16"
            promoted.append(name)
        out[name] = e
    return out, promoted
