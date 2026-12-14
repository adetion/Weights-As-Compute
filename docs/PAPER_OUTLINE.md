# Paper outline and submission gate (Stage 2)

> This is the planning artifact for a **simulation-class** architecture
> submission (ISCA/MICRO/ASPLOS/HPCA class). Qualification is not acceptance.
> The hardware gates (FPGA E10, silicon E11, real-model M2) remain open, and
> the novelty gate ([RELATED_WORK_AUDIT.md](RELATED_WORK_AUDIT.md)) is still
> closed. Nothing here licenses a "first", "unique", or "measured" claim.

## 1. Claim → evidence matrix

| # | Claim | Evidence | Status | Label |
|---|---|---|---|---|
| 1 | A command-level DDR4/PIM simulator reproduces hand-derived JEDEC timing exactly | T1: 12/12 microbenchmarks exact | run | `SIMULATED` |
| 2 | Its energy engine matches the documented DRAMPower equations | T2: 8 vectors ≤1e-9 | run | `SIMULATED` |
| 3 | At equal SQNR, MXFP4 bit-serial SA cycles ≥1.25× fewer than INT4 | T3: SA-cycle ratio + bootstrap CI | run | `SIMULATED` |
| 4 | The energy advantage holds at the assumed `e_sa`, with disclosed sensitivity | T3 energy + `e_sa` grid/break-even | run | `SIMULATED` |
| 5 | The advantage survives batching | T4: per-seed fraction ≥0.90 | run | `SIMULATED` |
| 6 | The advantage survives refresh+ECC | T5: makespan ratio ≥1.10 | run | `SIMULATED` |
| 7 | Token-pipelined scheduling vs dependency-legal FCFS | T6: ratio ≥1.05 or `null` | run | `SIMULATED` |

No claim is a hardware measurement. The accuracy estimate is a Monte Carlo
GEMV ensemble, not the literal full 903-GEMV trace; cycles and energy use the
real trace.

## 2. Figures / tables to produce from `build/stage2.json`

1. **F1 — mechanism diagram.** E2M1 code planes per 32-element group, E8M0
   scale applied once per group, bit-serial SA passes, sign path for MXFP4 vs
   sign plane for INT4. (Schematic.)
2. **F2 — accuracy/cycles Pareto.** SQNR vs (magnitude planes × ADC bits) for
   both formats on the GEMV ensemble; operating point marked and flagged
   fallback shown.
3. **F3 — SA-cycle and energy ratio distributions** over 64 seeds with
   bootstrap 95% CI bands and the pre-registered thresholds drawn as lines.
4. **T3 table — per-format operating point and per-seed ratios** (SA cycles,
   energy, secondary full-DRAM makespan).
5. **F4 — refresh+ECC overlay** (T5) and **batching robustness** (T4).
6. **T5 table — maintenance overhead** (refresh bank-busy %, ECC overhead %).
7. **F5 — `e_sa` sensitivity grid and break-even** for the energy verdict.
8. **F6 — scheduling makespan by batch** (T6) with legal-FCFS baseline.

## 3. Limitations section (must appear verbatim in spirit)

- No silicon; SA/ADC are parameterized assumptions with sensitivity.
- No external simulator calibration (Ramulator2 absent).
- Accuracy is estimated on a 32-tile ensemble, not the full trace.
- Routing labels do not change request shapes, so timing/energy is
  seed-invariant by construction; seeds vary the accuracy point only.
- ECC is first-order; one channel/rank.
- The 0.5 dB accuracy window is unreachable with integer ADC bits; the
  pre-registered flagged fallback is used and reported.
- T3's primary metric is SA cycles; the full-DRAM system makespan ratio is
  lower and reported separately.

## 4. Submission gate checklist

All boxes must be checked before submission. Unchecked boxes are blockers.

- [ ] Simulator trusted: T1 and T2 pass.
- [ ] Workload representativeness justified (synthetic pre-registered; real
      trace optional and, if absent, stated).
- [ ] Equal-accuracy comparison fair (same group size, same SA/ADC model, same
      trace/seeds, paired SQNR).
- [ ] Related work full-text audit complete (`RELATED_WORK_AUDIT.md` all rows
      `FULL_TEXT_READ`); pivot applied if an axis is occupied.
- [ ] Negative results reported honestly (T3 failure ⇒ `mechanism_negative`;
      T6 `<1.05` ⇒ `null`; never re-tuned thresholds).
- [ ] Artifacts reproducible: frozen prereg hash, deterministic JSON,
      documented commands.
- [ ] Hardware gates stated: FPGA E10, silicon E11, real-model M2.
- [ ] No "first / unique / measured / 14.2×" wording; PAGE named only as an
      external paper.

## 5. Threat model for reviewers

| Threat | Mitigation in this package |
|---|---|
| Simulator made up | 12 exact JEDEC benchmarks + formula-identity energy |
| Unfair baseline | Matching group size, formatter, SA/ADC, trace, seeds |
| Cherry-picked seeds | 64 seeds, bootstrap CI, frozen seeds/thresholds |
| Apples-to-oranges precision | Equal SQNR window, flagged fallback disclosed |
| Overclaiming | Every claim labeled `SIMULATED`; hardware gates explicit |
| Novelty overreach | Full-text audit gate closed until complete |
