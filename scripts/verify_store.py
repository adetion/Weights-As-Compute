#!/usr/bin/env python
"""Offline integrity audit of a packed expert store.

Validates the manifest schema, expert/resident byte ranges, slot sizing,
duplicates, overlaps, tensor-size consistency, and sha256 digests. Run this
once on a freshly packed real store (and after copying between machines)
before trusting it in a long paged run. Exit code is 1 if any error is found.

  python scripts/verify_store.py --store build/synth_store --sha sample
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sdq.store.audit import audit_store


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="verify_store")
    ap.add_argument("--store", required=True, help="packed store directory")
    ap.add_argument("--sha", choices=["none", "sample", "all"], default="sample",
                    help="checksum coverage: none, sample (default), or all")
    ap.add_argument("--sample", type=int, default=16,
                    help="entries to checksum in sample mode (per table)")
    ap.add_argument("--alignment", type=int, default=4096)
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    result = audit_store(args.store, sha_mode=args.sha, sample=args.sample,
                         alignment=args.alignment)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2, sort_keys=True)
            fh.write("\n")

    for warning in result.get("warnings", []):
        print("WARN: %s" % warning, file=sys.stderr)
    for error in result.get("errors", []):
        print("ERROR: %s" % error, file=sys.stderr)

    if not result.get("ok", False):
        print("STORE INVALID: %s (%d errors)"
              % (args.store, len(result.get("errors", []))), file=sys.stderr)
        return 1
    checked = result.get("sha_checked", {})
    print("STORE OK: %s experts=%s resident=%s slot_bytes=%s "
          "experts_bytes=%s resident_bytes=%s sha[%s: experts=%s resident=%s]"
          % (result.get("store"), result.get("experts"), result.get("resident"),
             result.get("slot_bytes"), result.get("experts_bytes"),
             result.get("resident_bytes"), result.get("sha_mode"),
             checked.get("experts"), checked.get("resident")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
