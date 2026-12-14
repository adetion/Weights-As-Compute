# Stage 2 results — T1–T6 (`SIMULATED`)

> **All numbers below are deterministic simulator output, labeled
> `SIMULATED`. None is a silicon measurement, a vendor datasheet, or an
> external-simulator reproduction.** Source artifact: `build/stage2.json`,
> schema `pud_stage2/v1`, produced by:

```bash
.venv/bin/python scripts/experiments_stage2.py \
  --config configs/v4flash.json --dram configs/pud_dram.json \
  --units 4 --seeds 64 --batch 1,8,64 --system-batch 8 \
  --out build/stage2.json
```

Pre-registration: [STAGE2_PREREG.md](STAGE2_PREREG.md), frozen hash
`7826197932494e016d770feddd2c62ac9a6dbaddf3ac4e3422b05c955d45dc4e`, verified at
startup. Thresholds are immutable under that hash. Simulator details:
[PUD_SIM.md](PUD_SIM.md); calibration: [CALIBRATION.md](CALIBRATION.md).

## Verdict

**`mechanism_supported`** — T1 and T2 (simulator trust) pass, and T3 (the
pre-registered mechanism hypothesis) passes at 64 seeds. This is a
simulation-class result under explicit assumptions; it is **not** acceptance,
not silicon, and not a novelty claim (see
[RELATED_WORK_AUDIT.md](RELATED_WORK_AUDIT.md), still open).

## T1 — JEDEC timing (exact)

12/12 hand-derived microbenchmarks match exactly (`act_pre_min`,
`mac1/20/32_pre`, `row_conflict`, `two_banks_pre`, `faw5/8`, `refresh_block`,
`refresh_bus4`, `read_latency_cl32`, `ecc_mac20_pre`). External Ramulator2
calibration: **absent** (`docs/calib_ramulator.json` not produced; not a
pass). T1 passes on the exact benchmarks alone.

## T2 — Energy formula (≤1e-9)

8/8 energy vectors match the closed-form DRAMPower decomposition exactly.
Consistency band vs rounded public inputs: ±15% (all five command terms at
0.0% relative error, since they share the same assumed equation).
Sense-amp/ADC assumption: `e_sa = e_adc = 0.02 pJ` per element-bit/output-bit.

One-token energy break-even (MXFP4, matched point): the DRAM+ADC energy is
equivalent to **0.0260 pJ per element-bit** of SA work — i.e. if the real
sense-amp costs more than that per element-bit, the mechanism stops saving
energy. The verdict's actual sensitivity is tighter: see T3.

## T3 — Equal-accuracy mechanism (primary hypothesis)

| Quantity | MXFP4 | INT4 |
|---|---|---|
| Operating point (flagged fallback) | 3 magnitude planes, 5 ADC bits | 3 magnitude planes, 5 ADC bits |
| MAC planes per group | 3 (sign via SA sign path) | 4 (sign plane counted) |
| SQNR (ensemble) | 25.77 dB | 25.88 dB |
| SA cycles / token | 88.77 M | 118.36 M |
| Energy / token (pJ) | 1.046e9 | 1.281e9 |
| Full-DRAM makespan / token | 14.93 M | 18.63 M |

**Per-seed ratios over 64 seeds:** SA-cycle ratio **1.3333**,
bootstrap 95% CI [1.3333, 1.3333]; energy ratio **1.2244**, CI
[1.2244, 1.2244]. Thresholds: cycles ≥1.25, energy ≥1.20, CI lower bound >1,
≥64 seeds → **pass**.

**Flagged disclosure.** All 64 seeds use the pre-registered fallback: the
integer ADC staircase (4 bits ≈ 19.3 dB, 5 bits ≈ 25.5 dB) cannot land in the
[20, 20.5] dB window, so the closest point at or above 20 dB is chosen and
flagged. This is the rule frozen in §6 of the pre-registration, not a
post-hoc choice.

**Secondary (system-level) metric.** The full-DRAM makespan ratio is
**1.2478**, below the 1.25 SA-cycle threshold. T3's primary metric is the
bit-serial sense-amp MAC cycles, which is what the mechanism changes; the
system number includes DRAM maintenance and is reported honestly, not hidden.

**Energy sensitivity.** The energy verdict depends on the assumed `e_sa`:

| `e_sa` (pJ/element-bit) | energy ratio |
|---|---|
| 0.005 | 1.1718 |
| 0.010 | 1.1942 |
| 0.020 (assumed) | 1.2244 |
| 0.040 | 1.2574 |

The ratio crosses 1.20 at `e_sa ≈ 0.0116`; the config assumes 0.02. Below
~0.0116 the energy leg of T3 would fail even though the cycle leg passes.
This dependence is explicit in the artifact.

## T4 — Batching robustness

Per-seed SA-cycle ratio is 1.3333 ≥ 1.10 for **64/64 seeds** at batch 8 and
batch 64 (fraction 1.0 ≥ 0.90 required). A batch-8 full-DRAM secondary run
gives makespan ratio 1.2478. **Pass.**

## T5 — Refresh + ECC

With refresh and ECC both enabled, one-token makespan ratio is **1.1789**
(MXFP4 18.01 M vs INT4 21.23 M cycles), ≥1.10 → **pass**. Maintenance
overhead: refresh bank-busy fraction 4.39%, ECC MAC overhead 30.8% (MXFP4) /
34.8% (INT4) of makespan. ECC is a first-order cycle model, not a code model.

## T6 — Dependency-legal FCFS negative control

Token-pipelined vs dependency-legal FCFS makespan ratio: **1.000 (batch 1,
`null`)** and **1.1429 (batch 8, `win`)**. The pre-registered primary (batch
1) is `<1.05` and is recorded as **`null`**, not a victory. Batch 8 shows the
pipeline helps only once there are multiple tokens to overlap.

## Caveats carried from the artifact

1. `SIMULATED`: deterministic simulator output, not silicon.
2. Accuracy is a 32-tile Monte Carlo GEMV ensemble, not the literal
   903-GEMV trace; cycles/energy use the real 903-request trace.
3. Routing labels change expert identity only, not request shapes/counts, so
   per-seed timing/energy ratios are seed-invariant by construction; seeds
   exercise the accuracy operating point.
4. The 0.5 dB window is unreachable with integer ADC bits; flagged fallback
   used everywhere.
5. T3 primary cycles are SA MAC cycles; full-DRAM makespan (≈1.22–1.25) is
   secondary and below the 1.25 cycle threshold.
6. Adaptive truncation is bound-driven, engages only at loose epsilon, and is
   reported as sensitivity — never in the verdict.
7. ECC first-order; one channel/rank.
8. The ±15% datasheet band is a consistency check, not independent validation.
9. PAGE named only as an external paper; no 14.2× reproduction, no
   first/unique claim.
10. No external simulator calibration present.
