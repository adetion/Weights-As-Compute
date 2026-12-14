# PUD-MODEL tier: analytical model + designed digital subsystem

> Requirements, current status, and traceability live in the root
> [README.md](../README.md) §2 (A–Q), §4 (H1–H5、S1–S4、T1–T6), and §5 (E1–E13).
> Expanded model-level study: [PUD_SURPASS_PROGRAM.md](PUD_SURPASS_PROGRAM.md).
> Stage 2 command-level simulator (separate `SIMULATED` tier):
> [PUD_SIM.md](PUD_SIM.md), calibration in [CALIBRATION.md](CALIBRATION.md),
> results in [TOP_VENUE_RESULTS.md](TOP_VENUE_RESULTS.md).
> This file is
> the expanded interface contract only; it does not restate the requirement
> tables.

**Status: model + `DESIGNED` digital subsystem.** Nothing here is silicon, a
datasheet, or a claim about any vendor DRAM part. The analytic model is
`MODEL_ONLY`; the RTL in `rtl/` is `DESIGNED` (elaborates and synthesizes
statically, never functionally simulated on this machine). It is a falsifiable
arithmetic study of one interface contract:

- weights stay on the DRAM die and are consumed by sense-amp MAC hardware;
- only the activation vector crosses the host interface in, the result out;
- the die-side arithmetic is a black box charged via `mac_lanes`, `t_mac_ns`,
  and `e_mac_pj`.

The sense-amp GEMV requires DRAM-die peripheral-circuit changes and a foundry
tape-out. An individual cannot build or manufacture that analog tier; this
repository models it and specifies the digital command side only.

## 1. Request contract

One GEMV-shaped request: multiply a `rows x cols` weight tile by an activation
vector of length `cols`, producing `rows` outputs.

| Symbol | Meaning | Model source |
|---|---|---|
| `groups` | `ceil(rows / (rows_parallel * banks))` | `sdq/pud/model.py`, `rtl_ref.py` |
| `mac_steps` | `ceil(cols / mac_lanes)` | same |
| `per_group` (slots) | `t_rcd + mac_steps*t_mac + t_rp` | `cycle_timing` |
| `cycles` (RTL slots) | `groups * per_group` | `rtl_ref.request_cycles` |
| `latency_ns` (physical) | `groups * (t_rcd_ns + mac_steps*t_mac_ns + t_rp_ns)` | `gemv_cost` |
| `cycles` (model) | `ceil(latency_ns * clock_ghz)` | `gemv_cost` |

**Two clocks, deliberately not conflated.** `rtl_ref` counts abstract
controller slots from `configs/pud_hw.json cycle_timing`; `gemv_cost` counts
physical cycles from `physical` ns fields. They are not equal today (see
HW_FPGA.md §6); the oracle vectors fix the slot counts, and reconciling the ns
values to a real DRAM timing set is an explicit bring-up task.

The same arithmetic exists twice and is cross-checked by tests:

- Python: `sdq/pud/model.py` (ns / energy) and `sdq/pud/rtl_ref.py` (slots).
- RTL: `rtl/pud_controller.sv` (sequencer) inside the full subsystem in §5.

## 2. Interface traffic (the falsifiable claim)

```
interface_bytes = cols * bytes_in + rows * bytes_out
```

Weights contribute **zero** interface bytes in the model. For V4-Flash expert
shapes (hidden 4096, inter 2048) the modeled expert interface is ~53 KiB versus
the 12.75 MiB expert blob, i.e. a two-order-of-magnitude traffic reduction.
That reduction is arithmetic, not measured; it becomes real only if the die
actually performs the MAC.

This number is deliberately separable from the measured `bytes_read` in the
pager, which is SSD traffic from the *software* prototype. They mean different
things and must never be summed.

## 3. Energy

```
energy_pj = interface_bytes * e_byte_pj + macs * e_mac_pj
macs      = rows * cols
```

`e_mac_pj = 0` by default: the die-side MAC energy is unknown, so the model
reports a lower bound (interface only). Setting `e_mac_pj > 0` adds an assumed
per-MAC charge without changing the interface result.

## 4. Analog error model (opt-in)

Disabled by default (`noise_sigma_rel = 0`, `adc_bits = 32`). Enabled, it
perturbs each GEMV:

- readout noise: `sigma_i = noise_sigma_rel * ||W_i||_2 * ||x||_2` per output;
- ADC quantization to `2**adc_bits` symmetric levels over the block peak.

These are illustrative first-order models for sensitivity studies. They are
not calibrated to any device and must not be cited as accuracy data.

## 5. Digital subsystem (`rtl/`)

The full synthesizable subsystem is `rtl/pud_top.sv`:

| Module | Role |
|---|---|
| `pud_pkg.sv` | parameters/opcodes/CSR map; must equal `configs/pud_hw.json` (test-enforced) |
| `pud_controller.sv` | per-request DRAM slot sequencer (ACT → T_RCD → MAC steps → PRE → T_RP) |
| `pud_host_if.sv` | AXI4-Lite CSR slave, command assembly, IRQ, counters |
| `pud_cmd_queue.sv` | FIFO + FCFS dispatch to the lowest idle engine |
| `pud_engine.sv` | controller + activation fetch + MAC port + readout + accounting |
| `pud_weight_map.sv` | 64-bit weight handle → layer/expert/tile → bank/row/col |
| `pud_mac_port.sv` | the digital↔analog boundary (signals and timing in HW_PIM.md §3) |
| `pud_readout.sv` | per-row partial-sum accumulator (integer, ADC scale applied by host) |
| `pud_status_refresh.sv` | STATUS aggregation, counters, refresh hook |
| `pud_expert_fuse.sv` | fused SwiGLU + routing-weight accumulate digital reference (§5a) |

All modules are `DESIGNED`; `scripts/lint_rtl.sh` only elaborates/synthesizes
statically. `rtl/tb_pud_controller.sv` is a testbench kept for the hardware
environment and is **not run here** (no simulator); `scripts/ci_pud_model.sh`
runs it only if `iverilog` is installed. The analog MAC remains a black box in
every case.

Reference cases (asserted by the Python reference, and by the testbench when a
simulator exists):

| rows | cols | groups | mac_steps | cycles |
|---|---|---|---|---|
| 64 | 256 | 1 | 4 | 12 |
| 4096 | 2048 | 16 | 32 | 640 |

These slot counts are the oracle in `docs/pud_vectors.json`.

## 5a. Fused routed expert (`DESIGNED`)

`FUSED_EXPERT_GEMV` (opcode `0x9`, flags `ACCUMULATE | ROUTING_WEIGHTS`)
encodes one routed expert:

| Field | Meaning |
|---|---|
| `rows` / `cols` | `hidden` / `inter` |
| `weight_handle` | base handle of the expert's w1/w3/w2 tiles |
| `act_addr` / `out_addr` | activation vector in / merged output out |
| `user` | address of one fp32 routing weight per expert |

`rtl/pud_expert_fuse.sv` is the digital reference datapath: `act = silu(gate) *
up`, `acc += act * route`, Q16.16, one element per cycle. It is a fixed-point
**digital reference**, not the analog sense-amp MAC and not IEEE-754: SiLU is
a 17-entry nearest-point LUT on [-4, 4] with linear extrapolation outside, and
multiplies truncate. `pud_top` exports its boundary for the memory-side
harness; the command queue does **not** dispatch the fused opcode yet.
`docs/pud_vectors.json` `fused_vectors` carries the expected per-expert
interface bytes, chain cycles, and MACs. Status `DESIGNED`, unverified; no
simulation runs on this machine.

## 5b. Hardware contract pointers

- Analog boundary signals/timing: [HW_PIM.md](HW_PIM.md) §3.
- Near-memory attach and measurement: [HW_FPGA.md](HW_FPGA.md).
- Four-tier status matrix: [HW_MATRIX.md](HW_MATRIX.md).
- Host driver (UIO/BAR): `sdq/pud/driver.py`; device-resident weights:
  `sdq/pud/source.py`; handle-based compute: `sdq/pud/device_compute.py`.
  Without a device these raise `DeviceNotPresent`; there is no software
  fallback.

## 6. What is and is not claimed

- Claimed (arithmetic): given the parameter block, this is the interface
  traffic, latency, cycle count, and energy lower bound, and `docs/pud_vectors.json`
  is the expected device behavior for a PUD implementation.
- Claimed (engineering): the digital subsystem elaborates and synthesizes
  (`DESIGNED`), and the host protocol/driver code is real and unit-tested.
- Not claimed: functional RTL behavior (no simulation was run), silicon
  behavior, real DRAM timing of any part, sense-amp accuracy, manufacturability
  by an individual.
- Gated: the analog die-side MAC (needs DRAM-vendor PDK and tape-out), the
  near-memory FPGA tier (needs a board), and real-model measurements (need a
  server).
- Within this `MODEL_ONLY`/`DESIGNED` tier, no simulation output is presented
  as a result or verification. The separate Stage 2 `SIMULATED` tier
  ([PUD_SIM.md](PUD_SIM.md)) is explicitly labeled simulated and never cited
  as silicon.
