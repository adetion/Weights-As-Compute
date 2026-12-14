"""Write a tiny V4-Flash-shaped safetensors fixture for CI."""
import argparse
import sys

from sdq.backends.mock_hf import write_mock_hf
from sdq.config import ModelConfig


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/mock_hf.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--shards", type=int, default=3)
    ap.add_argument("--resident-dtype", choices=["fp32", "bf16"], default="fp32")
    args = ap.parse_args(argv)
    cfg = ModelConfig.from_json(args.config)
    paths = write_mock_hf(args.out, cfg, seed=args.seed, n_shards=args.shards,
                          resident_dtype=args.resident_dtype)
    print("wrote %d shards to %s" % (len(paths), args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
