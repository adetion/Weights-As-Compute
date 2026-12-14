# PUD-SIM calibration (Stage 2)

> **Status: `SIMULATED`.** These checks compare the simulator against
> hand-derived values, not against a device. No external simulator was
> available on this machine (see §3).

Implementation: `sdq/pud/calib.py`; vectors in
[calib_jedec.json](calib_jedec.json) and [calib_energy.json](calib_energy.json).
Parameters: [configs/pud_dram.json](../configs/pud_dram.json).

## 1. T1 — JEDEC timing microbenchmarks (exact)

Twelve command sequences whose finish cycles are derived by hand from the
JEDEC bounds (`tRCD`, `tRAS`, `tRP`, `tRRD`, `tFAW`, `tRFC`, `CL`, `tRTP`,
`tWR`) and the PIM MAC step, independent of the simulator code. The simulator
must reproduce every expected finish **exactly** (equality, not tolerance).

| Benchmark | What it pins down |
|---|---|
| `act_pre_min` | `tRAS` floor plus `tRP`: 52 + 23 = 75 |
| `mac1_pre` / `mac20_pre` / `mac32_pre` | MAC below/above `tRAS`, PRE timing |
| `row_conflict` | same-bank re-activation at `tRC = tRAS + tRP` |
| `two_banks_pre` | cross-bank `tRRD_S` spacing |
| `faw5` / `faw8` | `tFAW` rolling-window throttling of the 5th+ activate |
| `refresh_block` | a due refresh holds the bank for `tRFC` |
| `refresh_bus4` | four refreshes serialize on the shared command bus |
| `read_latency_cl32` | `tRCD + CL + burst/2` |
| `ecc_mac20_pre` | ECC adds `ceil(20/8)` cycles to the MAC |

T1 passes only if all twelve match and there are at least twelve.

## 2. T2 — Energy formula identity (1e-9)

Eight vectors exercise the DRAMPower decomposition in
`sdq/pud/dram_energy.py` with expected values computed in closed form from the
assumed IDD/VDD block:

| Term | Value |
|---|---|
| `E_act` | 576 pJ |
| `E_pre` | 252 pJ |
| `E_rd` | 390 pJ |
| `E_wr` | 360 pJ |
| `E_ref` | 29 400 pJ |
| background | 36 pJ/ns at `tCK = 0.625 ns` |
| SA | 0.02 pJ/element-bit (assumption) |
| ADC | 0.02 pJ/output-bit (assumption) |

Recomputation must match to `1e-9` relative. This is a **formula identity
check** — it proves the implementation matches the documented equation, not
that the equation matches a device. The experiment additionally reports a
±15% consistency band against the same equations with rounded public inputs;
that band is labeled a consistency check, not independent validation.

## 3. External calibration — absent, recorded as absent

`docs/calib_ramulator.json` is the hook for an optional Ramulator2
cross-check (≤2% cycle error). It was **not produced** on this machine
(Ramulator2 is not installed and was not built). `run_jedec` records
`external = null`; the experiment reports `external_calibration_present:
false`. Absence is never treated as a pass. Timing trust therefore rests on
the exact hand-derived benchmarks (T1) and the formula identity (T2), not on
an external simulator.

## 4. What is not calibrated

- Sense-amp and ADC physics (parameterized assumptions; sensitivity in
  [TOP_VENUE_RESULTS.md](TOP_VENUE_RESULTS.md)).
- ECC as a code/enable model (first-order MAC-cycle overhead only).
- Multi-channel/multi-rank interleaving.
- Any silicon or datasheet measurement.
