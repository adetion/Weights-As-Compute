#!/usr/bin/env bash
# Production path: direct I/O, store audit, crash consistency, concurrency.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=".venv/bin/python"
CFG="configs/synthetic_tiny.json"
STORE="build/prod_store"

mkdir -p build
$PY -m pytest -q tests/test_production.py

rm -rf "$STORE"
$PY -m sdq.pack --backend synthetic --config "$CFG" --seed 1 --out "$STORE"

# Full offline audit: schema, ranges, duplicates, overlaps, every sha256.
$PY scripts/verify_store.py --store "$STORE" --sha all --json build/verify_store.json

# Direct-I/O run. Linux engages O_DIRECT; macOS engages F_NOCACHE; any
# downgrade to buffered I/O is recorded in the JSON "io.fallbacks" list.
$PY -m sdq.cli run --backend synthetic --config "$CFG" \
  --store "$STORE" --arena-slots 8 --kernel numpy --tokens 4 --direct \
  --json build/prod_direct.json

$PY - <<'PY'
import json
r = json.load(open("build/prod_direct.json"))
io = r.get("io", {})
print("I/O mode=%s requested=%s device_bytes=%d fallbacks=%s"
      % (io.get("mode"), io.get("direct_requested"),
         io.get("device_bytes_read", 0), io.get("fallbacks")))
PY

echo "CI OK: direct I/O, store audit, and production tests"
