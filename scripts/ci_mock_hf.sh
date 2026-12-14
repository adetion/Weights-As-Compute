#!/usr/bin/env bash
# Mock-real path: V4-Flash-shaped safetensors -> pack_hf -> kernel-backed run.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=".venv/bin/python"
CFG="configs/mock_hf.json"
HF="build/mock_hf"
STORE="build/mock_store"

bash scripts/build_kernels.sh
$PY -m pytest -q tests/

rm -rf "$HF" "$STORE"
PYTHONPATH="$PWD" $PY scripts/make_mock_hf.py --config "$CFG" --out "$HF" --seed 11 --shards 3
$PY -m sdq.pack --backend hf --config "$CFG" --model "$HF" --out "$STORE"

$PY -m sdq.cli run --backend mock_hf --config "$CFG" \
  --store "$STORE" --arena-slots 4 --kernel c --tokens 8 \
  --dump-logits build/mock_paged.npy --json build/mock_paged.json

$PY -m sdq.cli run --backend mock_hf --config "$CFG" \
  --store "$STORE" --oracle --kernel c --tokens 8 \
  --dump-logits build/mock_oracle.npy --json build/mock_oracle.json

$PY scripts/check_parity.py build/mock_paged.npy build/mock_oracle.npy

echo "CI OK: real HF file format + packer + C kernel paged run matches oracle"
