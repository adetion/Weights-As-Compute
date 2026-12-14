from __future__ import annotations

import hashlib
import json
import mmap
import os
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from ..config import EXPERT_ORDER, ModelConfig
from .codec import encode_expert


RESIDENT_DTYPES = {"fp32": "<f4", "int32": "<i4"}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fsync_dir(path) -> None:
    """Persist directory entries so a crash cannot lose a fresh manifest.

    File fsync alone does not make the rename durable; the parent directory
    must also be synced. Failures are ignored where directories cannot be
    opened (this codebase targets Linux/macOS, where they can).
    """
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


class StoreWriter:
    """Writes experts.bin / resident.bin sequentially, then an atomic manifest."""

    def __init__(self, out_dir: str, cfg: ModelConfig):
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.cfg = cfg
        self.slot_bytes = cfg.expert_blob_bytes()
        self._experts_path = self.out / "experts.bin"
        self._resident_path = self.out / "resident.bin"
        self._ef = open(self._experts_path, "wb")
        self._rf = open(self._resident_path, "wb")
        self._eoff = 0
        self._roff = 0
        self.experts = []
        self.resident = []

    def add_expert(self, layer: int, expert: int, payload: bytes) -> None:
        if len(payload) != self.slot_bytes:
            raise ValueError(
                "expert blob size %d != slot_bytes %d" % (len(payload), self.slot_bytes)
            )
        self._ef.write(payload)
        self.experts.append(
            {
                "layer": int(layer),
                "expert": int(expert),
                "offset": self._eoff,
                "nbytes": len(payload),
                "sha256": _sha256(payload),
            }
        )
        self._eoff += len(payload)

    def add_resident(self, name: str, arr: np.ndarray) -> None:
        if arr.dtype == np.int32:
            dtype = "int32"
            raw = np.ascontiguousarray(arr, dtype="<i4").tobytes()
        else:
            dtype = "fp32"
            raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        self._rf.write(raw)
        self.resident.append(
            {
                "name": name,
                "shape": list(arr.shape),
                "dtype": dtype,
                "offset": self._roff,
                "nbytes": len(raw),
                "sha256": _sha256(raw),
            }
        )
        self._roff += len(raw)

    def close(self, extra: Optional[dict] = None) -> dict:
        manifest = None
        try:
            for fh in (self._ef, self._rf):
                fh.flush()
                os.fsync(fh.fileno())
                fh.close()
            _fsync_dir(self.out)
            manifest = {
                "version": 1,
                "config": self.cfg.to_dict(),
                "expert_dtype": self.cfg.expert_dtype,
                "expert_order": list(EXPERT_ORDER),
                "expert_shapes": {k: list(v) for k, v in self.cfg.expert_field_shapes().items()},
                "group_size": 32,
                "slot_bytes": self.slot_bytes,
                "n_experts_total": self.cfg.n_experts_total,
                "experts_bin": "experts.bin",
                "resident_bin": "resident.bin",
                "experts": self.experts,
                "resident": self.resident,
            }
            if extra:
                manifest.update(extra)
            self._write_manifest(manifest)
        finally:
            for fh in (self._ef, self._rf):
                try:
                    fh.close()
                except (OSError, ValueError):
                    pass
        return manifest

    def _write_manifest(self, manifest: dict) -> None:
        final = self.out / "manifest.json"
        tmp = self.out / ("manifest.json.tmp.%d" % os.getpid())
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp), str(final))
        _fsync_dir(self.out)


def pack_synthetic(cfg: ModelConfig, out_dir: str, seed: int = 1) -> dict:
    from ..backends.synthetic import iter_experts, resident_tensors

    writer = StoreWriter(out_dir, cfg)
    for layer, expert, fields in iter_experts(cfg, seed):
        writer.add_expert(layer, expert, encode_expert(cfg, fields))
    resident = resident_tensors(cfg, seed)
    for name in sorted(resident):
        writer.add_resident(name, resident[name])
    return writer.close({"source": "synthetic", "seed": int(seed)})


def load_manifest(store_dir) -> dict:
    path = Path(store_dir) / "manifest.json"
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def load_resident(store_dir, manifest: dict) -> Dict[str, np.ndarray]:
    """Load resident tensors as zero-copy views over one shared buffer.

    Previously every tensor was copied out of a full ``read_bytes()`` buffer,
    so peak resident memory was ~2x the resident set. At real V4-Flash sizes
    that is ~7.3 GiB of waste. Now resident.bin is mapped private
    copy-on-write (ACCESS_COPY keeps it writable without ever writing back),
    and each tensor is a numpy view over the mapping. The mmap stays alive
    because numpy holds a reference through each array's buffer. Falls back to
    a single bytearray if mmap is unavailable.
    """
    path = Path(store_dir) / manifest["resident_bin"]
    entries = manifest.get("resident", [])
    if not entries:
        return {}
    size = path.stat().st_size
    needed = max(int(e["offset"]) + int(e["nbytes"]) for e in entries)
    if needed > size:
        raise ValueError(
            "resident.bin is %d bytes but the manifest needs %d" % (size, needed))
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            buf = mmap.mmap(fd, size, access=mmap.ACCESS_COPY)
        finally:
            os.close(fd)
    except (OSError, ValueError):
        buf = bytearray(path.read_bytes())

    view = memoryview(buf)
    out: Dict[str, np.ndarray] = {}
    for entry in entries:
        dtype = RESIDENT_DTYPES[entry["dtype"]]
        shape = tuple(int(x) for x in entry["shape"])
        count = int(np.prod(shape))
        offset = int(entry["offset"])
        nbytes = int(entry["nbytes"])
        if nbytes != count * np.dtype(dtype).itemsize:
            raise ValueError(
                "resident %r: nbytes %d != shape*dtype %d"
                % (entry["name"], nbytes, count * np.dtype(dtype).itemsize))
        chunk = view[offset:offset + nbytes]
        out[entry["name"]] = np.frombuffer(
            chunk, dtype=dtype, count=count).reshape(shape)
    return out
