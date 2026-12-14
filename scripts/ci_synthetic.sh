#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

PY=".venv/bin/python"
STORE="build/synth_store"
CFG="configs/synthetic_tiny.json"

bash scripts/build_kernels.sh
$PY -m pytest -q tests/

rm -rf "$STORE"
$PY -m sdq.pack --backend synthetic --config "$CFG" --seed 1 --out "$STORE"

# Paged with the C kernel vs the fully-resident oracle: must be bit-exact.
$PY -m sdq.cli run --backend synthetic --config "$CFG" \
  --store "$STORE" --arena-slots 8 --kernel c --tokens 8 \
  --dump-logits build/paged.npy --json build/paged.json

$PY -m sdq.cli run --backend synthetic --config "$CFG" \
  --store "$STORE" --oracle --kernel c --tokens 8 \
  --dump-logits build/oracle.npy --json build/oracle.json

$PY scripts/check_parity.py build/paged.npy build/oracle.npy

# C kernel vs numpy reference on the same paging configuration.
$PY -m sdq.cli run --backend synthetic --config "$CFG" \
  --store "$STORE" --arena-slots 8 --kernel numpy --tokens 8 \
  --dump-logits build/paged_numpy.npy --json build/paged_numpy.json

$PY scripts/check_parity.py build/paged.npy build/paged_numpy.npy

# Prefetch path exercises the parallel loader end to end.
$PY -m sdq.cli run --backend synthetic --config "$CFG" \
  --store "$STORE" --arena-slots 16 --kernel c --prefetch on --tokens 8 \
  --json build/paged_prefetch.json

echo "CI OK: pager logits match oracle; see build/paged.json build/paged_numpy.json"
