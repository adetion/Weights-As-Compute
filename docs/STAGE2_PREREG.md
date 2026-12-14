# Stage 2 pre-registration (frozen before implementation)

**Date:** 2026-12-14
**Status:** FROZEN. Any change requires a new `STAGE2_PREREG_v2` and a new hash.
**Hash file:** `docs/STAGE2_PREREG.sha256`; `scripts/freeze_prereg.py --check`
must pass before any Stage 2 experiment runs.

This document fixes the hypotheses, baselines, workload parameters, metrics,
and verdict rules for the simulation-class extension of PUD-MODEL. It is not a
result and makes no hardware claim. `SIMULATED` means deterministic simulator
output under the stated assumptions, not a measurement.

## 1. Scope and non-claims

- Target: simulation-class evidence for an architecture venue
  (ISCA/MICRO/ASPLOS/HPCA class). `SIMULATED` only.
- No silicon, FPGA, SPICE, or sense-amp physics claim. PUD weights-resident
  operation remains a vendor/board gate.
- No "first/unique"; no reproduction or exceedance of PAGE's 14.2x; the
  PAGE-style baseline is a literature-parameterized construction of this
  repository, not a reproduction.
- Thresholds below are frozen before code. Failing a threshold is reported as
  negative, never patched by changing the threshold, seed set, or bandwidth.

## 2. Simulator and parameter sources

- `sdq/pud/dram.py`: command-level DDR4 timing simulator with bank state
  machine, ACT/PRE/MAC/REF, tRCD/tRP/tRAS/tRRD/tFAW/tREFI/tRFC, per-bank
  refresh, optional shared command bus, optional ECC storage/scrub.
- `sdq/pud/dram_energy.py`: DRAMPower-style per-command energy
  (ACT/PRE/REF/RD/WR/background) plus parameterized SA/ADC energy.
- Parameters live in `configs/pud_dram.json`; every assumed value carries a
  `source` field. JEDEC timings follow public DDR4 tables; tRCD is marked as
  an assumption because PAGE Table 1 omits it.
- The existing `sdq/pud/{model,rtl_ref,sim}.py` oracle path is unchanged.
  The new simulator does not replace the committed `docs/pud_vectors.json`.

## 3. Mechanism (single main line)

**Scale-aware MXFP4 bit-serial SA scheduling.**

- E2M1 + one E8M0 scale per 32 elements (OCP MXFP4).
- Group-internal scale alignment: one digital fold per 32-element group,
  never per element.
- Error-bounded adaptive truncation: drop the lowest remaining magnitude
  bit-plane for a group when the worst-case residual bound
  `scale * plane_weight * sum(|x|)` is below the pre-registered tolerance
  `epsilon`; skip a whole group when `scale * max_code * sum(|x|) < epsilon`.
- The same bound machinery is available to the INT4 baseline; no optimization
  is reserved for the proposal.

## 4. Baselines (equally strong)

- **INT4-PIM with per-32-element group scale.** Same simulator, same DRAM
  timings, same SA/ADC model, same group size (32), same truncation/skip
  bounds, same traces, same seeds, same energy model.
- **INT8-PIM** as a high-precision reference (context only, not the primary
  comparator).
- **PAGE-style PUD** (INT4/INT8 dense GEMV, literature-parameterized) as
  context; never called a reproduction.
- **Dependency-legal FCFS** for scheduling (T6). Stage 1's dependency-illegal
  FCFS is retained only as an optimistic upper bound and is not a T6 baseline.

## 5. Workload generator (frozen)

Topology from `configs/v4flash.json`: hidden 4096, inter 2048, layers 43,
routed experts 256, topk 6, shared 1 (301 chains/token).

- Expert popularity: log-normal weights, `p_e ∝ exp(sigma * z_e)` with
  `z_e ~ N(0,1)` fixed per (layer, seed); `sigma` primary `1.0`.
- Layer correlation: `p_l ∝ (1-rho) * p_base + rho * p_{l-1}`, `p_{-1}=p_base`;
  `rho` primary `0.5`.
- Routing: per token, sample `topk=6` distinct routed experts without
  replacement; the shared expert is always active.
- Batch: `B` independent tokens per layer; primary `B=1`, robustness
  `B=8` and `B=64`.
- Arrival: uniform token waves in the primary; Poisson burst sensitivity is
  reported separately and never used for verdicts.
- Seeds: integers `0..63` inclusive. Every seed is reported; no seed is
  dropped except on a documented numerical failure, which is reported.
- Sensitivity (not verdict): `sigma ∈ {0.5, 1.5}`, `rho ∈ {0.0}`,
  `B ∈ {2,4,16,32}`.

## 6. Equal-accuracy protocol

Primary comparator: target mean output SQNR of **20 dB** (the Stage 1 S3
threshold), measured against a float64 dequantized reference over all GEMVs
of a token trace.

- Sweep processed magnitude planes and ADC bits; noise fixed at 0 in the
  primary T3 comparison (ADC quantization is the accuracy knob).
- For each format and seed, choose the minimum-cycle operating point whose
  achieved SQNR is in **[20.0, 20.5] dB**. If no point lands in that window,
  choose the closest point at or above 20 dB and record the deviation; the
  seed is analysed but flagged.
- Report the full SQNR-cycles-energy Pareto curve; T3 uses the matched-20 dB
  points.
- Secondary check at 30 dB and with SA noise enabled; reported, not verdict.

## 7. Metrics

- `sa_cycles` per GEMV and total token trace; `dram_cycles` including
  ACT/PRE/REF; `makespan_cycles`.
- Energy: DRAM command energy, SA/ADC energy, total; joules per token.
- Accuracy: SQNR dB, max relative error, dynamic range.
- Scheduling: makespan, throughput, utilizations, refresh/ECC overhead.
- Every ratio is computed per paired seed (same trace) and reported with a
  bootstrap 95% percentile CI (1000 resamples).

## 8. Frozen hypotheses T1-T6

| ID | Hypothesis | Pass rule |
|---|---|---|
| T1 | Timing simulator matches hand-derived JEDEC microbenchmarks; optional external calibration within 2% | Exact equality on >=12 committed microbenchmarks in `docs/calib_jedec.json`; if `docs/calib_ramulator.json` exists, cycle error <=2% |
| T2 | Energy simulator matches the documented DRAMPower equations and datasheet-derived command energies | Recompute relative error <=1e-9 on >=8 vectors; command energy within +/-15% of datasheet-derived reference; SA/ADC assumptions and break-even reported |
| T3 | Scale-aware MXFP4 beats INT4 at matched SQNR | Per-seed ratio `INT4_cycles / MXFP4_cycles >= 1.25` and `INT4_energy / MXFP4_energy >= 1.20`; bootstrap 95% lower bound > 1.0 for both; >=64 seeds |
| T4 | Gain persists under batching | For `B=8` and `B=64`, cycle ratio >= 1.10 for >=90% of seeds |
| T5 | Gain persists with refresh+ECC enabled | Cycle ratio >= 1.10; refresh/ECC overhead reported as % of makespan |
| T6 | Scheduling result vs dependency-legal FCFS | Report makespan ratio; if < 1.05, record `null` and do not claim a scheduling win |

## 9. Verdict rules

- `simulation_trusted`: T1 and T2 pass.
- `mechanism_supported`: `simulation_trusted` and T3 passes (T4/T5 reported as
  robustness, T6 reported separately).
- `mechanism_negative`: T3 fails. The simulator, workload methodology, and
  negative result may be reported, but no mechanism-exceedance claim is made.
- T4/T5/T6 never upgrade a failed T3. No composite score may hide a failure.
- If a threshold fails, the JSON reports `false` and the document reports the
  number. Thresholds, seeds, and workload parameters are immutable under this
  hash.

## 10. Prohibited statements

- "Measured", "silicon-validated", "FPGA-validated" for Stage 2 results.
- "Reproduces/exceeds PAGE's 14.2x" or any PAGE circuit number.
- "First/unique" without a completed full-text related-work audit.
- "Scheduling exceeds FCFS" when T6 is null.
- "MXFP4 is exact" as an accuracy result (Stage 1's zero error follows from
  E8M0 powers of two; Stage 2 must model ADC/noise to be meaningful).

## 11. Related-work gate

Before any submission claim, `docs/RELATED_WORK_AUDIT.md` must record a
full-text (not title/abstract) review of PIMoE, Duplex, SPIMOE, DeepPiC,
PDSW'26 expert decomposition, and Omni-MP. If the MXFP4 x PUD axis is already
occupied, the pivot rule applies and the claim downgrades to a same-plane
improvement on the surviving axis.

## 12. Freeze procedure

```bash
.venv/bin/python scripts/freeze_prereg.py --write   # writes the hash once
.venv/bin/python scripts/freeze_prereg.py --check   # required before runs
```

The hash covers this file byte-for-byte. Editing this file invalidates the
hash; a new version and hash are required.
