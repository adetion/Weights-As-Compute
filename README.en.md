# Weights-As-Compute

[![ci](https://github.com/adetion/Weights-As-Compute/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/adetion/Weights-As-Compute/actions/workflows/ci.yml) [![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE) [![website](https://img.shields.io/badge/website-adetion.github.io-238636)](https://adetion.github.io/Weights-As-Compute/)

**A research testbed for keeping large-model weights in memory/storage and computing on them on demand — instead of baking them into silicon.**

[Website](https://adetion.github.io/Weights-As-Compute/) · [中文说明](README.md) · [Launch kit / media assets](docs/LAUNCH_KIT.md) · [Whitepaper](docs/WHITEPAPER.md) · [Stage 2 results](docs/TOP_VENUE_RESULTS.md)

> **Evidence labels are part of the project.** Results are explicitly tagged `MODEL_ONLY` (closed-form arithmetic), `SIMULATED` (deterministic local simulator), `DESIGNED` (RTL, not simulated on silicon), or hardware/vendor gates. Nothing here is presented as a silicon measurement.

---

## What is this?

A reproducible, single-person-buildable prototype for **weights as compute** on a full-size, unshrunk **DeepSeek V4-Flash**-shaped MoE workload:

- **Architecture:** ~284B total / ~13B active parameters, 43 layers, 256 routed experts, top-6 + 1 shared expert, MXFP4 experts, ~145.5 GiB in this repo's accounting.
- **Software pager:** bounded RAM arena + SSD paging for MoE experts; each token touches only `43 × 6 = 258` routed experts; experts stay in MXFP4 on disk and are dequantized at runtime.
- **Replaceable compute seam:** `PagerSource` exposes `acquire / get_expert / prefetch / stats / close`; GEMV is dispatched through a replaceable compute backend, so an FPGA near-memory engine or a PUD simulator can be swapped in without changing the forward path.
- **Cycle-level DRAM/PIM simulator:** JEDEC-calibrated timing, DRAMPower-style energy accounting, refresh/ECC options, and pre-registered T1–T6 experiments.
- **MXFP4 bit-serial mechanism study:** adaptive bit-plane truncation for group-scaled E2M1/E8M0 experts vs. a strong INT4 group-scaled baseline.

## Architecture at a glance

```mermaid
flowchart LR
    R["MoE router output<br/>43 layers × 6 routed experts + 1 shared"] --> P["PagerSource<br/>bounded RAM arena + SSD paging"]
    P --> S["MXFP4 expert store<br/>on-disk, runtime dequant"]
    P --> D["Replaceable GEMV dispatch<br/>simulator · FPGA · PIM"]
    D --> M["Cycle-level DRAM/PIM model<br/>JEDEC timing + DRAMPower-style energy + refresh/ECC"]
    M --> X["Pre-registered experiments<br/>T1–T6 · 64 seeds · frozen hash"]
```

All results carry an explicit evidence label: `MODEL_ONLY`, `SIMULATED`, or `DESIGNED`.

## Headline results (with evidence labels)

| Result | Status / evidence |
| --- | --- |
| 213 pytest tests; 6 CI scripts green | `已实现` / `测试覆盖` |
| Model-level interface/offload study S1–S4 | S1/S2/S3 pass, S4 negative; `verdict=model_level_exceed` (`MODEL_ONLY`) |
| Stage 2 simulation experiments T1–T6 | T1/T2 trusted; T3/T4/T5 pass; T6 batch-1 = null; `verdict=mechanism_supported` (`SIMULATED`, 64 seeds, pre-registered hash) |
| T1: JEDEC microbenchmarks | 12/12 exact hand-derived checks (`SIMULATED`) |
| T2: energy engine | 8/8 vectors match DRAMPower formulas within `1e-9` (`SIMULATED`) |
| T3: MXFP4 bit-serial vs. INT4 at equal SQNR | SA cycle ratio `1.3333`, energy ratio `1.2244`, 64/64 seeds (`SIMULATED`) |
| T5: with refresh + ECC | makespan ratio `1.1789`; refresh overhead `4.39%`, ECC overhead `30.8%` (`SIMULATED`) |
| Digital subsystem | RTL elaborates/synthesizes statically; **not silicon-verified** (`DESIGNED`) |
| FPGA board / DRAM-PIM die | hardware / vendor gates, not claimed |

![Stage 2 pre-registered results](docs/figures/stage2_results.svg)

**What this is not:** not a silicon measurement, not a reproduction of PAGE's 14.2× circuit result, not a claim that an external memory controller can execute MACs inside a DRAM row buffer, and not a claim of 24-hour hardware stability. See [§0 of README.md](README.md) for the full epistemic boundary.

## Quick start

```bash
git clone https://github.com/adetion/Weights-As-Compute.git
cd Weights-As-Compute
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

# Tests
pytest -q tests/

# Reproduce the pre-registered Stage 2 simulation study
python scripts/experiments_stage2.py \
  --config configs/v4flash.json --dram configs/pud_dram.json \
  --batch 1,8,64 --seeds 64 --out build/stage2.json
```

Other entry points: `scripts/experiments_surpass.py` (model-level S1–S4), `scripts/ci_pud_sim.sh` (fast simulator gate), `scripts/ci_rtl.sh` (static RTL checks), `sdq` CLI for paging and store audits. See README.md §12 for the full command list.

## Repository map

| Path | Purpose |
| --- | --- |
| `sdq/pager/` | Bounded-RAM arena + SSD expert pager, hot-set policy, verification |
| `sdq/store/` | MXFP4 packing/dequantization, storage audits |
| `sdq/backends/` | HF / mock-real / synthetic backends |
| `sdq/pud/` | PUD-MODEL analytical model, cycle-level DRAM/PIM simulator, bit-plane mechanism, workload generator |
| `rtl/` | PUD-DIG SystemVerilog digital subsystem (`DESIGNED`) |
| `scripts/` | Experiment runners, CI gates, vector generation |
| `tests/` | 213 pytest cases covering timing, energy, paging, parity, and reproducibility |
| `docs/` | Whitepaper, spec, pre-registration, calibration, venue results, paper outline, related-work audit |

## Documentation

- [docs/WHITEPAPER.md](docs/WHITEPAPER.md) — system whitepaper and architecture
- [docs/PUD_SPEC.md](docs/PUD_SPEC.md) — PUD command/memory interface spec
- [docs/PUD_SIM.md](docs/PUD_SIM.md) — cycle-level simulator: state machines, timing/energy equations, assumptions
- [docs/CALIBRATION.md](docs/CALIBRATION.md) — JEDEC microbenchmarks and calibration residuals
- [docs/STAGE2_PREREG.md](docs/STAGE2_PREREG.md) — frozen pre-registration for T1–T6
- [docs/TOP_VENUE_RESULTS.md](docs/TOP_VENUE_RESULTS.md) — T1–T6 outcomes and sensitivity
- [docs/PAPER_OUTLINE.md](docs/PAPER_OUTLINE.md) — claim-evidence matrix and submission gates
- [docs/RELATED_WORK_AUDIT.md](docs/RELATED_WORK_AUDIT.md) — prior-work audit
- [docs/ROADMAP.md](docs/ROADMAP.md) — staged roadmap

## Contributing

Issues and PRs are welcome, especially: independent reproduction of T1–T6, calibration against Ramulator2/DRAMPower, real MoE routing traces (with license and SHA256), and critiques of the pre-registration or methodology. Please keep claims tied to an explicit evidence label.

## License

MIT — see [LICENSE](LICENSE).
