#!/usr/bin/env bash
# PUD-MODEL tier: analytical model + cost-only run + RTL controller if a simulator exists.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=".venv/bin/python"
mkdir -p build

$PY -m pytest -q tests/test_pud_model.py tests/test_pud_sim.py \
  tests/test_pud_fusion.py tests/test_pud_offload.py tests/test_pud_mxfp4.py \
  tests/test_pud_schedule.py tests/test_pud_surpass.py

rm -rf build/pud_model_store
$PY -m sdq.cli run --backend synthetic --config configs/synthetic_tiny.json \
  --store build/pud_model_store --arena-slots 16 --kernel pud-model --tokens 4 \
  --json build/pud_model_run.json
$PY - <<'PY'
import json
r = json.load(open("build/pud_model_run.json"))
p = r["pud_model"]
print("PUD-MODEL run: calls=%d gemv=%d interface_bytes=%d model_latency_ms=%.4f "
      "energy_mj=%.6f saving_x=%.1f numerics=%s"
      % (p["calls"], p["gemv_calls"], p["interface_bytes"],
         p["latency_ns"] / 1e6, p["energy_pj"] / 1e9,
         r["pud_model_projection"]["interface_saving_x"], p["numerics"]))
PY

$PY scripts/experiments_surpass.py --config configs/v4flash.json \
  --hw configs/pud_hw.json --link-gbps 1.6,3.2,6.4,12.8 --units 4 --seed 0 \
  --out build/surpass.json

if command -v iverilog >/dev/null 2>&1 && command -v vvp >/dev/null 2>&1; then
  iverilog -g2012 -o build/pud_tb rtl/pud_controller.sv rtl/tb_pud_controller.sv
  vvp build/pud_tb
else
  echo "SKIP RTL: iverilog/vvp not installed; software model and rtl_ref are still tested"
fi

echo "CI OK: PUD-MODEL model, surpass experiment, and (if available) RTL controller"
