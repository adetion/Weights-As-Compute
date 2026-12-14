#!/usr/bin/env python
"""Shrink-scaled soak: run the paged synthetic model for N seconds.

Reports throughput, RSS over time, verifier activity, hot-set size, and a
one-token paged-vs-oracle parity check. The plan's E9 asks for a 1h run
extrapolated to 24h; pass --seconds 3600 for that. This is NOT a 24h test.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from sdq.config import ModelConfig
from sdq.forward.compute import choose_compute
from sdq.forward.model import SyntheticModel, prime
from sdq.metrics import current_rss_bytes, peak_rss_bytes, write_json
from sdq.pager.pager import PagerSource
from sdq.pager.verify import Verifier
from sdq.store.packer import load_manifest, load_resident, pack_synthetic


def _fresh_forward(cfg, resident, store, n_slots, token_id, compute):
    source = PagerSource(store, cfg, n_slots)
    try:
        model = SyntheticModel(cfg, resident, source, compute)
        return model.forward_token(token_id), source.stats()
    finally:
        source.close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="soak")
    ap.add_argument("--config", default="configs/synthetic_tiny.json")
    ap.add_argument("--store", default="build/soak_store")
    ap.add_argument("--arena-slots", type=int, default=16)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--verify-interval", type=float, default=5.0)
    ap.add_argument("--kernel", choices=["auto", "c", "numpy"], default="numpy")
    ap.add_argument("--tokens-cycle", default="1,2,3,4")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--json", default="build/soak.json")
    args = ap.parse_args(argv)

    cfg = ModelConfig.from_json(args.config)
    store = Path(args.store)
    if not (store / "manifest.json").exists():
        pack_synthetic(cfg, str(store), seed=args.seed)
    manifest = load_manifest(store)
    resident = load_resident(store, manifest)

    source = PagerSource(store, cfg, args.arena_slots)
    compute = choose_compute(cfg, args.kernel)
    verifier = None
    if args.verify_interval > 0:
        verifier = Verifier(source.arena, source.io, source.index,
                            interval=args.verify_interval)
        verifier.start()

    cycle = [int(t) for t in args.tokens_cycle.split(",") if t != ""]
    model = SyntheticModel(cfg, resident, source, compute)
    prime(model, cycle)

    rss_samples = [current_rss_bytes()]
    tokens = 0
    t0 = time.perf_counter()
    deadline = t0 + max(0.0, args.seconds)
    while time.perf_counter() < deadline:
        model.forward_token(cycle[tokens % len(cycle)])
        tokens += 1
        if tokens % 256 == 0:
            rss_samples.append(current_rss_bytes())
    elapsed = time.perf_counter() - t0
    rss_samples.append(current_rss_bytes())

    if verifier is not None:
        verifier.stop()
        verify_stats = verifier.stats()
    else:
        verify_stats = {"checked": 0, "detections": 0, "reloads": 0}
    pager_stats = source.stats()
    source.close()

    paged, _ = _fresh_forward(cfg, resident, str(store), args.arena_slots, 0,
                              choose_compute(cfg, args.kernel))
    oracle, _ = _fresh_forward(cfg, resident, str(store),
                               int(manifest["n_experts_total"]), 0,
                               choose_compute(cfg, args.kernel))
    max_diff = float(np.max(np.abs(paged - oracle)))

    result = {
        "config": cfg.name,
        "seconds_requested": args.seconds,
        "seconds_actual": round(elapsed, 3),
        "tokens": tokens,
        "tok_per_s": (tokens / elapsed) if elapsed > 0 else 0.0,
        "arena_slots": args.arena_slots,
        "kernel": getattr(compute, "name", "numpy"),
        "verify": verify_stats,
        "pager": pager_stats,
        "rss": {
            "start": rss_samples[0],
            "min": min(rss_samples),
            "max": max(rss_samples),
            "end": rss_samples[-1],
            "peak": peak_rss_bytes(),
            "samples": len(rss_samples),
        },
        "parity": {
            "tokens_compared": 1,
            "max_abs_diff": max_diff,
            "bit_exact": bool(max_diff == 0.0),
        },
        "note": "shrink-scaled soak; not a 24h measurement",
    }
    write_json(args.json, result)
    print("soak: %.1fs %d tokens %.1f tok/s rss %d->%d (peak %d) "
          "verify=%s parity=%g" % (
              elapsed, tokens, result["tok_per_s"],
              rss_samples[0], rss_samples[-1], result["rss"]["peak"],
              verify_stats, max_diff))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
