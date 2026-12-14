"""Scale-aware MXFP4 bit-serial mechanism (Stage 2) — SIMULATED.

One main line, as pre-registered in ``docs/STAGE2_PREREG.md`` §3:

- Group-internal E8M0 alignment: one scale per 32 elements, applied once per
  group by the dequant path; bit planes are driven on the aligned codes so the
  scale is never re-applied per element.
- Error-bounded adaptive truncation: the lowest remaining magnitude plane is
  dropped for a row-group only when its worst-case residual
  ``scale * plane_weight * sum(|x|)`` is below ``epsilon``; a group is skipped
  when ``scale * max_code * sum(|x|) < epsilon``. The same bound machinery is
  applied to the INT4 baseline (pre-registration §4).
- Bit-serial MAC accounting: MXFP4's sign is handled by the sense-amp sign
  path and costs no MAC plane; INT4's two's-complement sign plane is counted.

Accuracy estimator
------------------
The equal-accuracy protocol asks for output SQNR over a token trace. A token
has 903 GEMVs of shape 2048x4096 / 4096x2048; evaluating the full trace in
pure Python at every (format, planes, ADC bits) point is intractable, so the
accuracy points are estimated on a deterministic ensemble of 32 GEMVs of shape
128x512 drawn from the same zero-mean distribution. The estimator is reported
in every result (``ACC_*`` constants) and is not used for cycle or energy
arithmetic, which use the actual 903-request trace. It is a Monte Carlo
estimate, not the literal full trace; this is documented as a limitation.

``sqnr_db`` is measured against each format's own full float64 *dequantized*
reference (Stage 1 S3 semantics). At full planes the sense-amp arithmetic is
exact against that reference and the ADC is the accuracy knob; the mechanism
is never claimed to be exact as an accuracy result (pre-registration §10).
"""
from __future__ import annotations

import hashlib
from math import ceil
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .bitplane import (GROUP, adc_quantize, mac_planes, quantize_int4,
                       quantize_mxfp4, select_operating_point, truncate_int4,
                       truncate_mxfp4)
from .dram import DramRequest, DramTiming, run_requests
from .dram_energy import energy_report

ACC_TILES = 32
ACC_ROWS = 128
ACC_COLS = 512
ACC_SCALE = 0.1
MAX_MAG_PLANES = 3
ADC_BITS = tuple(range(2, 17))
TARGET_DB = 20.0
WINDOW_DB = (20.0, 20.5)

# Worst-case residual after keeping ``planes`` magnitude planes, in units of
# the group scale (intrinsic to each codebook; not a tuned parameter).
MXFP4_PLANE_WEIGHT = {2: 2.0, 1: 4.0}
INT4_PLANE_WEIGHT = {2: 1.0, 1: 3.0}
MXFP4_MAX_CODE = 6.0
INT4_MAX_CODE = 7.0


# -- deterministic GEMV ensemble -------------------------------------------

def _tile_seed(seed: int, index: int) -> int:
    digest = hashlib.sha256(("tile:%d:%d" % (seed, index)).encode()).digest()
    return int.from_bytes(digest[:4], "little")


def tile_for(seed: int, index: int, rows: int = ACC_ROWS,
             cols: int = ACC_COLS, scale: float = ACC_SCALE
             ) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(_tile_seed(seed, index))
    w = (rng.randn(rows, cols) * scale).astype(np.float64)
    x = rng.randn(cols).astype(np.float64)
    return w, x


def ensemble(seed: int, tiles: int = ACC_TILES, rows: int = ACC_ROWS,
             cols: int = ACC_COLS, scale: float = ACC_SCALE
             ) -> List[Tuple[np.ndarray, np.ndarray]]:
    if tiles <= 0 or rows <= 0 or cols <= 0:
        raise ValueError("tiles, rows, cols must be positive")
    return [tile_for(seed, i, rows, cols, scale) for i in range(tiles)]


def _quantizer(mode: str):
    if mode == "mxfp4":
        return quantize_mxfp4, truncate_mxfp4
    if mode == "int4":
        return quantize_int4, truncate_int4
    raise ValueError("unknown mode %r" % (mode,))


def trace_points(tiles: Sequence[Tuple[np.ndarray, np.ndarray]], mode: str,
                 adc_bits_range: Sequence[int] = ADC_BITS,
                 group: int = GROUP) -> List[dict]:
    """SQNR for every (magnitude planes, ADC bits) over the GEMV ensemble.

    Quantization is done once per tile per format; plane truncation and the
    ADC sweep reuse the dequantized operands.
    """
    qfun, tfun = _quantizer(mode)
    # accumulate[(planes, adc_bits)] = [signal, error, max_rel]
    acc: Dict[Tuple[int, int], List[float]] = {}
    for w, x in tiles:
        w_deq, w_codes = qfun(w, group)
        x_deq, _ = qfun(x.reshape(1, -1), group)
        x_row = x_deq[0]
        ref = w_deq @ x_row
        signal = float(np.sum(ref ** 2))
        peak = float(np.abs(ref).max()) or 1.0
        for planes in range(MAX_MAG_PLANES, 0, -1):
            y = (tfun(w_codes, planes, group) @ x_row)
            for bits in adc_bits_range:
                y_adc = adc_quantize(y, bits)
                err = y_adc - ref
                slot = acc.setdefault((planes, bits), [0.0, 0.0, 0.0])
                slot[0] += signal
                slot[1] += float(np.sum(err ** 2))
                slot[2] = max(slot[2], float(np.abs(err).max() / peak))
    out = []
    for planes in range(MAX_MAG_PLANES, 0, -1):
        for bits in adc_bits_range:
            signal, error, max_rel = acc[(planes, bits)]
            sqnr = None if error == 0 else 10.0 * np.log10(signal / error)
            out.append({
                "mode": mode,
                "magnitude_planes": int(planes),
                "planes": mac_planes(mode, planes),
                "adc_bits": int(bits),
                "sqnr_db": sqnr,
                "exact": error == 0,
                "max_rel_err": max_rel,
                "signal_energy": signal,
                "error_energy": error,
            })
    return out


def operating_point(tiles: Sequence[Tuple[np.ndarray, np.ndarray]],
                    mode: str, target_db: float = TARGET_DB,
                    window: Tuple[float, float] = WINDOW_DB,
                    adc_bits_range: Sequence[int] = ADC_BITS,
                    group: int = GROUP) -> dict:
    """Pre-registered equal-accuracy point for one format on one seed."""
    points = trace_points(tiles, mode, adc_bits_range, group)
    return select_operating_point(points, target_db, window)


# -- adaptive truncation (error-bounded) -----------------------------------

def plane_weight(mode: str, planes: int) -> float:
    """Worst-case residual in scale units after keeping ``planes`` planes."""
    table = MXFP4_PLANE_WEIGHT if mode == "mxfp4" else INT4_PLANE_WEIGHT
    if planes not in table:
        raise ValueError("plane weight is defined for 1 or 2 kept planes")
    return table[planes]


def max_code(mode: str) -> float:
    if mode == "mxfp4":
        return MXFP4_MAX_CODE
    if mode == "int4":
        return INT4_MAX_CODE
    raise ValueError("unknown mode %r" % (mode,))


def residual_bound(mode: str, planes: int, scale: float,
                   x_abs_sum: float) -> float:
    """Worst-case contribution of one truncated row-group to the dot product."""
    return float(scale) * plane_weight(mode, planes) * float(x_abs_sum)


def skip_bound(mode: str, scale: float, x_abs_sum: float) -> float:
    return float(scale) * max_code(mode) * float(x_abs_sum)


def _mag_plane_grid(mode: str, scales: np.ndarray, x_abs: np.ndarray,
                    epsilon: float) -> np.ndarray:
    """Per-group kept magnitude planes from the worst-case residual bound."""
    skipped = max_code(mode) * scales * x_abs < epsilon
    mag = np.full(scales.shape, MAX_MAG_PLANES, dtype=np.int64)
    for planes in (2, 1):
        mag = np.where(plane_weight(mode, planes) * scales * x_abs < epsilon,
                       planes, mag)
    return np.where(skipped, 0, mag)


def _mac_passes(mode: str, mag: np.ndarray) -> np.ndarray:
    sign = (mag > 0).astype(np.int64) if mode == "int4" else 0
    return np.where(mag > 0, mag + sign, 0)


def adaptive_plane_plan(w: np.ndarray, x: np.ndarray, mode: str,
                        epsilon: float, group: int = GROUP) -> dict:
    """Per-row-group magnitude planes under the residual bound.

    A group keeps the fewest planes whose residual bound is >= epsilon; it is
    dropped entirely when even the full contribution bound is < epsilon. The
    sign plane is always counted for INT4 when the group is not skipped.
    """
    if epsilon < 0:
        raise ValueError("epsilon must be >= 0")
    w = np.atleast_2d(np.asarray(w, dtype=np.float64))
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if x.shape[0] != w.shape[1]:
        raise ValueError("x length must match w columns")
    qfun, _ = _quantizer(mode)
    _, codes = qfun(w, group)
    scales = codes["scales"]
    cols = w.shape[1]
    x_blocks = np.abs(x).reshape(1, cols // group, group).sum(axis=-1)
    x_abs = np.broadcast_to(x_blocks, scales.shape)
    mag = _mag_plane_grid(mode, scales, x_abs, epsilon)
    mac = _mac_passes(mode, mag)
    n = int(mag.size)
    fixed = MAX_MAG_PLANES if mode == "mxfp4" else MAX_MAG_PLANES + 1
    return {
        "groups": n,
        "skipped_fraction": float(np.mean(mag == 0)),
        "mean_magnitude_planes": float(mag.mean()),
        "fixed_plane_passes": fixed * n,
        "adaptive_plane_passes": int(mac.sum()),
        "plane_pass_ratio": (fixed * n / int(mac.sum())) if mac.sum() else None,
        "mag_plane_grid": mag,
    }


def adaptive_gemv_sqnr(w: np.ndarray, x: np.ndarray, mode: str,
                       epsilon: float, adc_bits: int,
                       group: int = GROUP) -> dict:
    """Measured SQNR of the bound-driven per-group plane plan on one GEMV.

    The plan is chosen from the worst-case residual bound; the reported SQNR
    is the measured error against the same full-dequantized reference used by
    ``bitplane.gemv_sqnr``. The bound is conservative, so measured error can
    sit well below it.
    """
    if epsilon < 0:
        raise ValueError("epsilon must be >= 0")
    w = np.atleast_2d(np.asarray(w, dtype=np.float64))
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    qfun, tfun = _quantizer(mode)
    w_deq, codes = qfun(w, group)
    x_deq, _ = qfun(x.reshape(1, -1), group)
    x_row = x_deq[0]
    scales = codes["scales"]
    cols = w.shape[1]
    x_blocks = np.abs(x_row).reshape(1, cols // group, group).sum(axis=-1)
    x_abs = np.broadcast_to(x_blocks, scales.shape)
    mag = _mag_plane_grid(mode, scales, x_abs, epsilon)
    variants = {p: tfun(codes, p, group) for p in (3, 2, 1)}
    grid = np.repeat(mag, group, axis=1)
    w_used = np.where(grid == 3, variants[3],
                      np.where(grid == 2, variants[2],
                               np.where(grid == 1, variants[1], 0.0)))
    ref = w_deq @ x_row
    y = adc_quantize(w_used @ x_row, adc_bits)
    err = y - ref
    signal = float(np.sum(ref ** 2))
    error = float(np.sum(err ** 2))
    peak = float(np.abs(ref).max()) or 1.0
    fixed = MAX_MAG_PLANES if mode == "mxfp4" else MAX_MAG_PLANES + 1
    passes = int(_mac_passes(mode, mag).sum())
    return {
        "mode": mode,
        "epsilon": float(epsilon),
        "adc_bits": int(adc_bits),
        "sqnr_db": None if error == 0 else 10.0 * np.log10(signal / error),
        "exact": error == 0,
        "max_rel_err": float(np.abs(err).max() / peak),
        "signal_energy": signal,
        "error_energy": error,
        "groups": int(mag.size),
        "mean_magnitude_planes": float(mag.mean()),
        "skipped_fraction": float(np.mean(mag == 0)),
        "plane_passes": passes,
        "fixed_plane_passes": fixed * int(mag.size),
    }


def adaptive_trace_points(tiles: Sequence[Tuple[np.ndarray, np.ndarray]],
                          mode: str, epsilons: Sequence[float],
                          adc_bits: int, group: int = GROUP) -> List[dict]:
    """Aggregate SQNR and plane passes for an epsilon grid over a GEMV set."""
    out = []
    for epsilon in epsilons:
        signal = error = passes = fixed = 0.0
        max_rel = 0.0
        skipped = 0.0
        groups = 0
        for w, x in tiles:
            r = adaptive_gemv_sqnr(w, x, mode, epsilon, adc_bits, group)
            signal += r["signal_energy"]
            error += r["error_energy"]
            passes += r["plane_passes"]
            fixed += r["fixed_plane_passes"]
            max_rel = max(max_rel, r["max_rel_err"])
            skipped += r["skipped_fraction"] * r["groups"]
            groups += r["groups"]
        out.append({
            "mode": mode,
            "epsilon": float(epsilon),
            "adc_bits": int(adc_bits),
            "sqnr_db": None if error == 0 else 10.0 * np.log10(signal / error),
            "exact": error == 0,
            "max_rel_err": max_rel,
            "signal_energy": signal,
            "error_energy": error,
            "groups": groups,
            "skipped_fraction": skipped / groups if groups else 0.0,
            "plane_passes": int(passes),
            "fixed_plane_passes": int(fixed),
            "plane_pass_ratio": fixed / passes if passes else None,
        })
    return out


# -- DRAM bridge ------------------------------------------------------------

def chain_requests(chains, mode: str, magnitude_planes: int, adc_bits: int,
                   timing: DramTiming) -> List[DramRequest]:
    """One DramRequest per GEMV with the bit-serial plane passes folded in."""
    planes = mac_planes(mode, magnitude_planes)
    if planes <= 0:
        raise ValueError("a scheduled GEMV needs at least one plane")
    out = []
    for chain in chains:
        for req in chain.requests:
            base = ceil(req.cols / timing.mac_lanes)
            out.append(DramRequest(req.name, req.rows, req.cols,
                                   mac_steps=base * planes, planes=planes,
                                   adc_bits=adc_bits))
    return out


def evaluate_chain_trace(chains, mode: str, magnitude_planes: int,
                         adc_bits: int, timing: DramTiming, cfg: dict,
                         units: int = 4) -> dict:
    """Simulate one token's GEMV trace and price it."""
    reqs = chain_requests(chains, mode, magnitude_planes, adc_bits, timing)
    sim = run_requests(reqs, timing, units=units)
    energy = energy_report(sim, cfg, timing)
    return {
        "mode": mode,
        "magnitude_planes": int(magnitude_planes),
        "planes": mac_planes(mode, magnitude_planes),
        "adc_bits": int(adc_bits),
        "requests": len(reqs),
        "sa_cycles": int(sim["sa_cycles"]),
        "dram_cycles": int(sim["makespan_cycles"]),
        "makespan_cycles": int(sim["makespan_cycles"]),
        "energy_pj": float(energy["total_pj"]),
        "dram_energy_pj": float(energy["dram_pj"]),
        "sa_energy_pj": float(energy["sa_pj"]),
        "adc_energy_pj": float(energy["adc_pj"]),
        "refresh_count": int(sim["refresh_count"]),
        "refresh_bank_busy_fraction":
            float(sim["refresh_bank_busy_fraction"]),
        "ecc_overhead_fraction": float(sim["ecc_overhead_fraction"]),
    }


__all__ = [
    "ACC_TILES", "ACC_ROWS", "ACC_COLS", "ACC_SCALE", "ADC_BITS",
    "TARGET_DB", "WINDOW_DB", "MXFP4_PLANE_WEIGHT", "INT4_PLANE_WEIGHT",
    "tile_for", "ensemble", "trace_points", "operating_point",
    "plane_weight", "max_code", "residual_bound", "skip_bound",
    "adaptive_plane_plan", "adaptive_gemv_sqnr", "adaptive_trace_points",
    "chain_requests", "evaluate_chain_trace",
]
