#!/usr/bin/env bash
# PUD CI: pure-software protocol/vector tests plus the static RTL gate.
#
# Runs in well under a second and produces no simulation output: the RTL is
# elaborated/synthesized statically, never simulated. Hardware verification is
# a separate, device-required milestone (docs/HW_FPGA.md, docs/HW_PIM.md).
set -euo pipefail
cd "$(dirname "$0")/.."

PY="./.venv/bin/python"
[ -x "$PY" ] || PY="python3"

"$PY" -m pytest -q \
  tests/test_pud_params.py \
  tests/test_pud_protocol.py \
  tests/test_pud_vectors.py \
  tests/test_pud_driver.py \
  tests/test_pud_abi.py

bash scripts/lint_rtl.sh
