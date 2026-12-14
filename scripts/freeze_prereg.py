#!/usr/bin/env python
"""Freeze / verify the Stage 2 pre-registration hash.

The pre-registration document is hashed byte-for-byte before any Stage 2
experiment runs. Stage 2 experiment scripts call ``verify()`` (or
``scripts/freeze_prereg.py --check``) and refuse to run on a mismatch.

Usage:
  .venv/bin/python scripts/freeze_prereg.py --write   # writes the hash once
  .venv/bin/python scripts/freeze_prereg.py --check   # required before runs

``--write`` refuses to overwrite a different existing hash unless ``--force``
is passed; a changed document needs a new prereg version, not a silent re-hash.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DOC = ROOT / "docs" / "STAGE2_PREREG.md"
DEFAULT_HASH_FILE = ROOT / "docs" / "STAGE2_PREREG.sha256"
BUILD_COPY = ROOT / "build" / "stage2_prereg_sha.txt"


class PreregMismatch(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _stored_hash(hash_file: Path) -> str:
    line = hash_file.read_text(encoding="utf-8").strip()
    if not line:
        raise PreregMismatch("%s is empty" % hash_file)
    return line.split()[0].lower()


def _line(digest: str, doc: Path) -> str:
    try:
        rel = doc.relative_to(ROOT)
    except ValueError:
        rel = doc
    return "%s  %s\n" % (digest, rel)


def write(doc: Path = DEFAULT_DOC, hash_file: Path = DEFAULT_HASH_FILE,
          force: bool = False, build_copy: Path = BUILD_COPY) -> str:
    if not doc.is_file():
        raise SystemExit("missing pre-registration document: %s" % doc)
    digest = sha256_file(doc)
    if hash_file.exists() and not force:
        if _stored_hash(hash_file) != digest:
            raise SystemExit(
                "refusing to overwrite frozen hash in %s; the document "
                "changed. Create a new STAGE2_PREREG_v2 or pass --force."
                % hash_file)
    hash_file.parent.mkdir(parents=True, exist_ok=True)
    hash_file.write_text(_line(digest, doc), encoding="utf-8")
    build_copy.parent.mkdir(parents=True, exist_ok=True)
    build_copy.write_text(_line(digest, doc), encoding="utf-8")
    return digest


def verify(doc: Path = DEFAULT_DOC, hash_file: Path = DEFAULT_HASH_FILE) -> str:
    if not doc.is_file():
        raise PreregMismatch("missing pre-registration document: %s" % doc)
    if not hash_file.is_file():
        raise PreregMismatch(
            "missing frozen hash %s; run freeze_prereg.py --write first"
            % hash_file)
    actual = sha256_file(doc)
    stored = _stored_hash(hash_file)
    if actual != stored:
        raise PreregMismatch(
            "pre-registration hash mismatch: stored %s, actual %s. The "
            "document was edited after freezing; thresholds are immutable "
            "under this hash." % (stored, actual))
    return actual


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true", help="freeze the hash")
    group.add_argument("--check", action="store_true", help="verify the hash")
    ap.add_argument("--doc", default=str(DEFAULT_DOC))
    ap.add_argument("--hash-file", default=str(DEFAULT_HASH_FILE))
    ap.add_argument("--force", action="store_true",
                    help="allow --write to replace a different frozen hash")
    args = ap.parse_args(argv)

    doc = Path(args.doc)
    hash_file = Path(args.hash_file)

    try:
        if args.write:
            digest = write(doc, hash_file, force=args.force)
            print("froze %s -> %s" % (doc, digest))
            print("  %s" % hash_file)
        else:
            digest = verify(doc, hash_file)
            print("pre-registration hash OK: %s" % digest)
    except PreregMismatch as exc:
        print("PREREG CHECK FAILED: %s" % exc, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
