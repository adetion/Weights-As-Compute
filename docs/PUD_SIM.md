# PUD-SIM: command-level DRAM/PIM simulator (Stage 2)

> **Status: `SIMULATED`.** Every number this document describes comes from a
> deterministic Python simulator run on this machine, driven by public JEDEC
> timing tables and explicit assumptions. Nothing here is measured silicon, a
> vendor datasheet for a specific part, or a SPICE result.

Scope: `sdq/pud/dram.py` (timing), `sdq/pud/dram_energy.py` (energy),
`sdq/pud/bitplane.py` + `sdq/pud/mxfp4_mech.py` (bit-serial mechanism bridge),
`configs/pud_dram.json` (parameters). Calibration is in
[PUD_SIM calibration](CALIBRATION.md); results are in
[TOP_VENUE_RESULTS.md](TOP_VENUE_RESULTS.md). The pre-registration is
[docs/STAGE2_PREREG.md](STAGE2_PREREG.md) (frozen, hashed).

Stage 1's `sdq/pud/sim.py` and `sdq/pud/rtl_ref.py` are left untouched as the
abstract-timing oracle; PUD-SIM is a separate, more literal command-level
path that only serves the Stage 2 experiments.

## 1. What the simulator models

One DDR4-class channel, `hierarchy.banks = 32`, one shared command bus, and a
PIM mode where a MAC command performs in-DRAM row-buffer multiply-accumulate
over `rows_parallel = 8` rows × `mac_lanes = 64` column lanes per step,
`t_mac = 1 ns` (2 cycles at `tCK = 0.625 ns`).

`run_requests(requests, timing, units, policy="fcfs")` schedules a list of
`DramRequest` objects. Each request is a GEMV-shaped tile `(rows, cols)` that
maps to one open-row MAC burst; `units` bank partitions run independent FCFS
queues over `banks/units` banks each (the experiments use `units=4`).

### Bank state machine

Each bank is `closed | active | refreshing`:

- `act(bank, row, earliest)`: opens a row. Earliest legal issue respects
  `tRC = tRAS + tRP` for the same bank, `tRRD_S`/`tRRD_L` across banks, and the
  rolling `tFAW` window (≤4 activates per `tFAW`).
- `mac(bank, steps)`: allowed only on an open row, `steps * t_mac` cycles;
  under ECC it additionally adds `ecc_mac_overhead_cycles` per
  `ecc_mac_overhead_per_steps` MAC steps.
- `pre(bank)`: closes the row no earlier than `tRAS` after activation.
- `rd/wr(bank)`: burst read/write of `burst_length/2` cycles at CL/CWL.
- `ref(bank)`: per-bank refresh occupying the bank for `tRFC`; a global
  refresh counter maintains `tREFI`.

The command bus is shared: every command consumes `cycles_per_command = 1`
cycle, and is issued as early as all per-bank and global constraints allow.
This is what makes row hits, row conflicts, bank conflicts, tFAW throttling,
and refresh blocking emerge from first principles rather than being injected
as penalties.

## 2. Bit-serial mechanism bridge

`sdq/pud/mxfp4_mech.chain_requests(chains, mode, magnitude_planes, adc_bits,
timing)` converts each GEMV in a chain to one `DramRequest` whose
`mac_steps = planes * ceil(cols / mac_lanes)`, where

```
planes = mac_planes(mode, magnitude_planes)
       = magnitude_planes          (mxfp4: sign handled by the sense-amp sign path)
       = magnitude_planes + 1      (int4: two's-complement sign plane counted)
```

So the bit-serial passes are priced exactly once in both the timing
(`t_mac` per step) and the sense-amp energy (per element-bit op). The sign
asymmetry is what yields the 3-vs-4 plane / 4/3 SA-cycle ratio.

## 3. Energy model

`dram_energy.py` applies the DRAMPower decomposition to the command counts of
the same trace (pJ; mA·V·ns = pJ):

```
E_act = (IDD0  - IDD3N) * VDD * tRAS
E_pre = (IDD0  - IDD3N) * VDD * tRP
E_rd  = (IDD4R - IDD3N) * VDD * (BL/2) * tCK
E_wr  = (IDD4W - IDD3N) * VDD * (BL/2) * tCK
E_ref = (IDD5B - IDD3N) * VDD * tRFC
E_bg  = IDD3N * VDD * makespan
E_sa  = element_bit_ops * e_sa
E_adc = adc_bit_ops * e_adc
```

`element_bit_ops = Σ mac_steps_total * rows_parallel * mac_lanes` and
`adc_bit_ops = Σ rows * adc_bits`. `e_sa` and `e_adc` are **assumptions**, not
device physics; every result reports them, a sensitivity grid over `e_sa`, and
a break-even value (see TOP_VENUE_RESULTS). The IDD levels are representative
8Gb x8 DDR4 values, explicitly labeled as assumptions in the config.

## 4. Refresh and ECC

- **Refresh** is enabled by default (`per_bank = true`, `stagger = true`): each
  bank refreshes on a staggered `tREFI` offset, so refreshes interleave with
  scheduling rather than stopping the channel. `refresh_count` and
  `refresh_bank_busy_fraction` are reported.
- **ECC** is disabled by default. When enabled it adds 8 check bits over
  64 data bits and a first-order MAC overhead of 1 cycle per 8 MAC steps.
  This is a **cycle-accounting approximation, not a code model**; there is no
  SECDED decode, scrubbing, or fault injection.

T5 in the pre-registration toggles refresh+ECC on to test whether the
mechanism result survives realistic maintenance overhead.

## 5. Determinism

Every run is deterministic: no wall-clock, no unseeded RNG. Seeds derive from
SHA256 of `(seed, tile_index)` literals. Given the same config, request trace,
and seeds, `scripts/experiments_stage2.py` produces byte-identical JSON. The
preregistration hash is verified at startup; a mismatch aborts the run.

## 6. Explicit limitations

1. **No silicon physics.** The sense amplifier and ADC are parameterized
   black boxes. `e_sa`/`e_adc` and the MAC timing are assumptions.
2. **No external calibration.** Ramulator2 was unavailable on this machine.
   `docs/calib_ramulator.json` is absent; T1's external check is recorded as
   not-present, never as a pass. Timing trust rests on hand-derived JEDEC
   microbenchmarks (T1) and formula identity (T2).
3. **Representative topology, not a datasheet.** `tRCD` and CWL are
   assumptions; other timings are JEDEC/DDR4-class public values.
4. **ECC is first-order** (cycle multiplier), not a code/enable model.
5. **One channel, one rank.** Multi-channel/rank interleaving is not modeled.
6. **Trace model.** Requests come from the pre-registered synthetic routing
   workload; the routing trace changes expert labels, not request shapes, so
   timing and energy are invariant to routing labels by construction. Accuracy
   varies by seed through a Monte Carlo GEMV ensemble (see
   [TOP_VENUE_RESULTS.md](TOP_VENUE_RESULTS.md)); cycles/energy use the real
   903-request/token trace.
