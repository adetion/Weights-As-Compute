from __future__ import annotations

import hashlib
import os
import random
from pathlib import Path

from .packer import RESIDENT_DTYPES, load_manifest


def _pread_sha(path: Path, offset: int, nbytes: int) -> str:
    fd = os.open(str(path), os.O_RDONLY)
    try:
        data = os.pread(fd, nbytes, offset)
    finally:
        os.close(fd)
    if len(data) != nbytes:
        raise IOError("short read: wanted %d at %d, got %d"
                      % (nbytes, offset, len(data)))
    return hashlib.sha256(data).hexdigest()


def _range_checks(errors, kind, entries, file_size, slot_bytes=None):
    """Shared offset/overlap validation for expert and resident records."""
    spans = []
    for entry in entries:
        ident = entry.get("name", "%s/%s" % (entry.get("layer"), entry.get("expert")))
        try:
            offset = int(entry["offset"])
            nbytes = int(entry["nbytes"])
        except (KeyError, TypeError, ValueError):
            errors.append("%s %r: missing/invalid offset or nbytes" % (kind, ident))
            continue
        if offset < 0 or nbytes <= 0:
            errors.append("%s %r: offset=%d nbytes=%d" % (kind, ident, offset, nbytes))
            continue
        if slot_bytes is not None and nbytes != slot_bytes:
            errors.append("%s %r: nbytes %d != slot_bytes %d"
                          % (kind, ident, nbytes, slot_bytes))
        if file_size is not None and offset + nbytes > file_size:
            errors.append("%s %r: [%d, %d) past end of file (%d)"
                          % (kind, ident, offset, offset + nbytes, file_size))
        spans.append((offset, offset + nbytes, ident))
    spans.sort()
    for (s0, e0, i0), (s1, e1, i1) in zip(spans, spans[1:]):
        if s1 < e0:
            errors.append("%s overlap: %r [%d,%d) and %r [%d,%d)"
                          % (kind, i0, s0, e0, i1, s1, e1))


def audit_store(store_dir, sha_mode: str = "sample", sample: int = 16,
                seed: int = 1234, alignment: int = 4096) -> dict:
    """Offline integrity audit of a packed store.

    Validates the manifest schema, expert/resident byte ranges, duplicates,
    overlaps, slot sizing, tensor-size consistency, and (optionally) sha256
    digests. This is the check to run once on a freshly packed real store,
    before trusting it in a long run. sha_mode: none | sample | all.
    """
    if sha_mode not in ("none", "sample", "all"):
        raise ValueError("sha_mode must be none, sample or all")
    store = Path(store_dir)
    errors = []
    warnings = []
    manifest = load_manifest(store)

    required = ("version", "slot_bytes", "n_experts_total", "experts",
                "resident", "experts_bin", "resident_bin")
    for key in required:
        if key not in manifest:
            errors.append("manifest missing key %r" % (key,))
    if errors:
        return {"ok": False, "errors": errors, "warnings": warnings,
                "store": str(store)}

    experts = manifest["experts"]
    resident = manifest["resident"]
    slot_bytes = int(manifest["slot_bytes"])
    if slot_bytes <= 0:
        errors.append("slot_bytes must be positive, got %d" % slot_bytes)

    experts_path = store / manifest["experts_bin"]
    resident_path = store / manifest["resident_bin"]
    missing = [p for p in (experts_path, resident_path) if not p.exists()]
    for path in missing:
        errors.append("missing file %s" % path)
    if missing:
        return {"ok": False, "errors": errors, "warnings": warnings,
                "store": str(store)}

    if int(manifest["n_experts_total"]) != len(experts):
        errors.append("n_experts_total=%s but %d expert records"
                      % (manifest["n_experts_total"], len(experts)))

    experts_size = experts_path.stat().st_size
    resident_size = resident_path.stat().st_size

    cfg = manifest.get("config") or {}
    n_layers = cfg.get("num_hidden_layers")
    n_experts = cfg.get("n_routed_experts")
    seen = set()
    for entry in experts:
        try:
            key = (int(entry["layer"]), int(entry["expert"]))
        except (KeyError, TypeError, ValueError):
            errors.append("expert record with invalid layer/expert: %r" % (entry,))
            continue
        if key in seen:
            errors.append("duplicate expert record %r" % (key,))
        seen.add(key)
        if n_layers is not None and not (0 <= key[0] < int(n_layers)):
            errors.append("expert layer %d outside [0,%d)" % (key[0], int(n_layers)))
        if n_experts is not None and not (0 <= key[1] < int(n_experts)):
            errors.append("expert id %d outside [0,%d)" % (key[1], int(n_experts)))
        if "sha256" not in entry:
            errors.append("expert %r has no sha256" % (key,))

    _range_checks(errors, "expert", experts, experts_size, slot_bytes)

    resident_seen = set()
    for entry in resident:
        name = entry.get("name")
        if name in resident_seen:
            errors.append("duplicate resident name %r" % (name,))
        resident_seen.add(name)
        dtype = entry.get("dtype")
        if dtype not in RESIDENT_DTYPES:
            errors.append("resident %r: unknown dtype %r" % (name, dtype))
            continue
        try:
            count = 1
            for d in entry["shape"]:
                count *= int(d)
            expect = count * 4  # both supported dtypes are 4 bytes
        except (KeyError, TypeError, ValueError):
            errors.append("resident %r: invalid shape" % (name,))
            continue
        if int(entry.get("nbytes", -1)) != expect:
            errors.append("resident %r: nbytes %s != shape bytes %d"
                          % (name, entry.get("nbytes"), expect))
        if "sha256" not in entry:
            errors.append("resident %r has no sha256" % (name,))

    _range_checks(errors, "resident", resident, resident_size)

    for entry in experts:
        try:
            if int(entry["offset"]) % alignment:
                warnings.append(
                    "expert (%s,%s) offset %d is not %d-aligned; direct I/O "
                    "will read a padded window" % (entry.get("layer"),
                                                   entry.get("expert"),
                                                   int(entry["offset"]), alignment))
                break
        except (KeyError, TypeError, ValueError):
            break

    checked = {"experts": 0, "resident": 0}
    if sha_mode != "none":
        rng = random.Random(seed)
        if sha_mode == "all":
            exp_idx = list(range(len(experts)))
            res_idx = list(range(len(resident)))
        else:
            exp_idx = rng.sample(range(len(experts)), min(sample, len(experts)))
            res_idx = rng.sample(range(len(resident)), min(sample, len(resident)))
        for i in exp_idx:
            entry = experts[i]
            try:
                got = _pread_sha(experts_path, int(entry["offset"]),
                                 int(entry["nbytes"]))
            except (IOError, OSError, KeyError, TypeError, ValueError) as exc:
                errors.append("expert sha read failed: %s" % (exc,))
                continue
            checked["experts"] += 1
            if got != entry.get("sha256"):
                errors.append("expert (%s,%s) sha256 mismatch"
                              % (entry.get("layer"), entry.get("expert")))
        for i in res_idx:
            entry = resident[i]
            try:
                got = _pread_sha(resident_path, int(entry["offset"]),
                                 int(entry["nbytes"]))
            except (IOError, OSError, KeyError, TypeError, ValueError) as exc:
                errors.append("resident sha read failed: %s" % (exc,))
                continue
            checked["resident"] += 1
            if got != entry.get("sha256"):
                errors.append("resident %r sha256 mismatch" % (entry.get("name"),))

    return {
        "ok": not errors,
        "store": str(store),
        "manifest_version": manifest.get("version"),
        "experts": len(experts),
        "resident": len(resident),
        "slot_bytes": slot_bytes,
        "experts_bytes": experts_size,
        "resident_bytes": resident_size,
        "sha_mode": sha_mode,
        "sha_checked": checked,
        "errors": errors,
        "warnings": warnings,
    }
