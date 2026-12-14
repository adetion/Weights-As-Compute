#!/usr/bin/env python
"""E3 (arena sweep) and E4 (prefetch) on the synthetic backend.

These are local, reproducible measurements of the pager on a tiny same-topology
model. They say nothing about real-model hit rates or tok/s; those need M2.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sdq.config import ModelConfig
from sdq.forward.compute import choose_compute
from sdq.forward.model import SyntheticModel, generate
from sdq.metrics import write_json
from sdq.pager.pager import PagerSource
from sdq.store.packer import load_manifest, load_resident, pack_synthetic


def run_case(cfg, resident, store, slots, tokens, prefetch):
    source = PagerSource(store, cfg, slots)
    source.prefetch_enabled = prefetch
    model = SyntheticModel(cfg, resident, source, choose_compute(cfg, "numpy"))
    t0 = time.perf_counter()
    out, _ = generate(model, [1, 2, 3], tokens)
    elapsed = time.perf_counter() - t0
    stats = source.stats()
    source.close()
    return {
        "arena_slots": slots,
        "prefetch": prefetch,
        "tokens": len(out),
        "elapsed_s": elapsed,
        "tok_per_s": (len(out) / elapsed) if elapsed > 0 else 0.0,
        "stats": stats,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="experiments_synthetic")
    ap.add_argument("--config", default="configs/synthetic_tiny.json")
    ap.add_argument("--store", default="build/exp_store")
    ap.add_argument("--tokens", type=int, default=8)
    ap.add_argument("--slots", default="1,2,4,8,16,32,64")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--json", default="build/experiments.json")
    args = ap.parse_args(argv)

    cfg = ModelConfig.from_json(args.config)
    store = Path(args.store)
    if not (store / "manifest.json").exists():
        pack_synthetic(cfg, str(store), seed=args.seed)
    resident = load_resident(store, load_manifest(store))

    sweep = [int(s) for s in args.slots.split(",") if s != ""]
    e3 = [run_case(cfg, resident, str(store), s, args.tokens, False)
          for s in sweep]
    base = min(sweep, key=lambda s: abs(s - 8))
    e4 = [
        run_case(cfg, resident, str(store), base, args.tokens, False),
        run_case(cfg, resident, str(store), base, args.tokens, True),
    ]

    result = {"config": cfg.name, "tokens": args.tokens,
              "E3_arena_sweep": e3, "E4_prefetch": e4,
              "note": "synthetic tiny model; not a real-model measurement"}
    write_json(args.json, result)

    print("E3 arena sweep (synthetic):")
    for r in e3:
        s = r["stats"]
        print("  slots=%3d hit=%.3f evict=%6d bytes/token=%8.0f tok/s=%.1f"
              % (r["arena_slots"], s["hit_rate"], s["evictions"],
                 s["bytes_read"] / r["tokens"], r["tok_per_s"]))
    print("E4 prefetch at slots=%d:" % base)
    for r in e4:
        print("  prefetch=%-5s evict=%6d tok/s=%.1f"
              % (r["prefetch"], r["stats"]["evictions"], r["tok_per_s"]))
    print("wrote %s" % args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
