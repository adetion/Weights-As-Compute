from __future__ import annotations

import argparse

from .config import ModelConfig
from .store.packer import pack_synthetic


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="sdq.pack")
    ap.add_argument("--backend", choices=["synthetic", "hf"], default="synthetic")
    ap.add_argument("--config", default="configs/synthetic_tiny.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--model", default=None, help="directory with *.safetensors shards")
    ap.add_argument("--shards", nargs="*", type=int, default=None,
                    help="pack only these shard indices (sorted *.safetensors)")
    ap.add_argument("--allow-missing-resident", action="store_true",
                    help="write a partial store for codec checks (no full run)")
    args = ap.parse_args(argv)

    cfg = ModelConfig.from_json(args.config)
    if args.backend == "synthetic":
        manifest = pack_synthetic(cfg, args.out, seed=args.seed)
        print(
            "packed synthetic: %d experts, slot_bytes=%d, store=%s"
            % (len(manifest["experts"]), manifest["slot_bytes"], args.out)
        )
        return 0

    if not args.model:
        ap.error("--backend hf requires --model")
    from .backends.hf_v4flash import pack_hf

    manifest = pack_hf(
        cfg, args.model, args.out, shards=args.shards,
        require_resident=not args.allow_missing_resident,
    )
    print(
        "packed hf: %d experts (skipped %d incomplete), slot_bytes=%d, "
        "%d resident tensors, %d unmapped source tensors, store=%s"
        % (
            len(manifest["experts"]),
            manifest["experts_skipped_incomplete"],
            manifest["slot_bytes"],
            len(manifest["resident"]),
            manifest["n_unmapped_tensors"],
            args.out,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
