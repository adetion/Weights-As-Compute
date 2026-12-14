#!/usr/bin/env bash
# Stage 2 SIMULATED gate: prereg hash, simulator/mechanism tests, tiny smoke.
#
# Fast and deterministic (no seed sweep). Everything here is simulator output
# labeled SIMULATED, never silicon. The full 64-seed experiment is a
# manual/nightly target, not part of this gate:
#   .venv/bin/python scripts/experiments_stage2.py --config configs/v4flash.json \
#     --dram configs/pud_dram.json --units 4 --seeds 64 --batch 1,8,64 \
#     --system-batch 8 --out build/stage2.json
set -euo pipefail
cd "$(dirname "$0")/.."

PY="./.venv/bin/python"
[ -x "$PY" ] || PY="python3"
mkdir -p build

"$PY" scripts/freeze_prereg.py --check

"$PY" -m pytest -q \
  tests/test_pud_dram.py \
  tests/test_pud_dram_energy.py \
  tests/test_pud_calib.py \
  tests/test_pud_workload.py \
  tests/test_pud_bitplane.py \
  tests/test_pud_mxfp4_mech.py

# Tiny end-to-end trace: same code path as the experiment, one small topology.
"$PY" - <<'PY'
from sdq.pud import mxfp4_mech as mech
from sdq.pud.calib import run_energy, run_jedec
from sdq.pud.dram import dram_timing, load_dram_config
from sdq.pud.schedule import chains
from sdq.pud.shapes import ExpertTopology

cfg = load_dram_config()
timing = dram_timing(cfg).replaced(refresh_enabled=False, ecc_enabled=False)
cs = chains(ExpertTopology(hidden=256, inter=128, layers=1, topk=1, shared=0))
out = {m: mech.evaluate_chain_trace(cs, m, 3, 5, timing, cfg, units=1)
       for m in ("mxfp4", "int4")}
again = mech.evaluate_chain_trace(cs, "mxfp4", 3, 5, timing, cfg, units=1)
assert again == out["mxfp4"], "trace evaluation is not deterministic"
ratio = out["int4"]["sa_cycles"] / out["mxfp4"]["sa_cycles"]
assert abs(ratio - 4.0 / 3.0) < 1e-12, ratio
j = run_jedec()
e = run_energy()
assert j["passed"] and e["passed"], (j["passed"], e["passed"])
print("Stage 2 smoke: JEDEC %d/%d exact, energy %d/%d, SA ratio %.4f"
      % (sum(r["passed"] for r in j["benchmarks"]), j["count"],
         sum(r["passed"] for r in e["vectors"]), e["count"], ratio))
PY

echo "CI OK: Stage 2 SIMULATED simulator, mechanism tests, and tiny trace smoke"
