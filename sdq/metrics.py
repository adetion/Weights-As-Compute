from __future__ import annotations

import json
import os
import resource
import subprocess
import sys


def peak_rss_bytes() -> int:
    """Peak resident set size. ru_maxrss is bytes on Darwin, KiB on Linux."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru) if sys.platform == "darwin" else int(ru) * 1024


def current_rss_bytes() -> int:
    """Current RSS, for drift sampling. ps reports KiB on Darwin and Linux."""
    out = subprocess.check_output(
        ["ps", "-o", "rss=", "-p", str(os.getpid())])
    return int(out.strip() or 0) * 1024


def write_json(path: str, obj: dict) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True)
        fh.write("\n")
