#!/usr/bin/env bash
# Static RTL elaboration/synthesis gate.
#
# This is NOT functional verification. It parses and elaborates the design and
# (with yosys) runs generic synthesis. No testbench is executed, no simulation
# is run, and no simulation result is produced or claimed. Functional
# verification happens in the hardware environment (docs/HW_FPGA.md,
# docs/HW_PIM.md).
#
# Order of preference: verilator --lint-only, then yosys/yowasp-yosys.
set -euo pipefail
cd "$(dirname "$0")/.."

FILES=(
  rtl/pud_pkg.sv
  rtl/pud_controller.sv
  rtl/pud_weight_map.sv
  rtl/pud_mac_port.sv
  rtl/pud_readout.sv
  rtl/pud_engine.sv
  rtl/pud_cmd_queue.sv
  rtl/pud_host_if.sv
  rtl/pud_status_refresh.sv
  rtl/pud_expert_fuse.sv
  rtl/pud_top.sv
)
TOP=pud_top

echo "STATIC ONLY: elaboration/synthesis, not functional simulation"

if command -v verilator >/dev/null 2>&1; then
  verilator --lint-only -Wall --top-module "$TOP" "${FILES[@]}"
  echo "verilator lint OK (static)"
  exit 0
fi

YOSYS=""
if [ -x .venv/bin/yowasp-yosys ]; then
  YOSYS=.venv/bin/yowasp-yosys
elif command -v yowasp-yosys >/dev/null 2>&1; then
  YOSYS=yowasp-yosys
elif command -v yosys >/dev/null 2>&1; then
  YOSYS=yosys
fi

if [ -z "$YOSYS" ]; then
  echo "no static RTL tool found (verilator/yosys/yowasp-yosys)." >&2
  echo "Install one to run the static gate; see docs/HW_FPGA.md." >&2
  exit 2
fi

READ="read_verilog -sv ${FILES[*]}"
echo "using $YOSYS"
"$YOSYS" -p "$READ; hierarchy -check -top $TOP; proc; opt; check; stat" 2>&1 \
  | grep -E "ERROR|Latch inferred|=== pud_top|Number of cells|Number of wire bits" || true

if "$YOSYS" -q -p "$READ; hierarchy -check -top $TOP; proc; opt; check" >/dev/null 2>&1; then
  echo "yosys static check OK (elaboration/synthesis; not simulation)"
else
  echo "yosys static check FAILED" >&2
  exit 1
fi
