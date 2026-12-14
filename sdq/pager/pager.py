from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

from ..config import ModelConfig
from ..store.codec import decode_expert
from ..store.packer import load_manifest
from .arena import Arena, Slot
from .hotset import HotSetTracker
from .io_worker import StoreIO


class IntegrityError(RuntimeError):
    pass


class Lease:
    """A pinned raw expert blob, released back to the arena on release().

    The bytes were checksum-verified against the manifest when they were read
    from the store, so a lease is always a verified-on-load copy.
    """

    __slots__ = ("key", "data", "sha256", "_release")

    def __init__(self, key, data, sha256, release):
        self.key = key
        self.data = data
        self.sha256 = sha256
        self._release = release

    def release(self) -> None:
        rel = self._release
        if rel is None:
            return
        self._release = None
        rel()

    def __enter__(self) -> "Lease":
        return self

    def __exit__(self, *exc) -> None:
        self.release()


class PagerSource:
    """ExpertSource backed by a bounded RAM arena + SSD reads.

    Consumers either take a raw Lease (acquire) or decoded tensors (get_expert).
    Raw MXFP4/FP32 bytes stay cached in the arena for future hits; decoded
    copies are freed by the caller after use.

    Threading: acquire/prefetch are safe to call concurrently. Prefetch is
    best-effort: read or checksum failures are counted and skipped, and the
    subsequent acquire re-raises them with the real error.
    """

    def __init__(self, store_dir, cfg: ModelConfig, n_slots: int, direct: bool = False):
        self.cfg = cfg
        self.store_dir = Path(store_dir)
        manifest = load_manifest(self.store_dir)
        self.index: Dict[Tuple[int, int], dict] = {
            (int(e["layer"]), int(e["expert"])): e for e in manifest["experts"]
        }
        self.io = StoreIO(self.store_dir / manifest["experts_bin"], direct=direct)
        self.arena = Arena(n_slots, cfg.expert_blob_bytes())
        self.hits = 0
        self.misses = 0
        self.prefetches = 0
        self.prefetch_errors = 0
        self.prefetch_enabled = False
        self.hot = HotSetTracker()
        self.faults_by_layer: Dict[int, int] = {}
        self._pool: Optional[ThreadPoolExecutor] = None
        self._pool_workers = 4

    def _read_entry(self, key: Tuple[int, int]) -> Tuple[bytes, str]:
        entry = self.index[key]
        data = self.io.read_at(entry["offset"], entry["nbytes"])
        sha = hashlib.sha256(data).hexdigest()
        if sha != entry["sha256"]:
            raise IntegrityError("checksum mismatch loading %r" % (key,))
        return data, sha

    def _slot_for(self, key: Tuple[int, int]) -> Slot:
        """Resident slot for key, loading it if needed. Caller holds arena.lock."""
        slot = self.arena.get(key)
        if slot is not None:
            self.hits += 1
            self.hot.record(key)
            return slot
        data, sha = self._read_entry(key)
        slot = self.arena.load(key, data, sha)
        self.misses += 1
        self.hot.record(key)
        self.faults_by_layer[key[0]] = self.faults_by_layer.get(key[0], 0) + 1
        return slot

    def acquire(self, layer: int, expert: int) -> Lease:
        key = (int(layer), int(expert))
        with self.arena.lock:
            slot = self._slot_for(key)
            self.arena.pin(slot)
            return Lease(key, slot.data, slot.sha256,
                         lambda: self.arena.unpin(slot))

    def get_expert(self, layer: int, expert: int) -> Dict[str, "object"]:
        with self.acquire(layer, expert) as lease:
            return decode_expert(self.cfg, lease.data)

    def prefetch(self, layer: int, experts: Iterable[int]) -> int:
        """Warm the arena with a layer's routed experts, in parallel.

        Skips experts already resident. Returns the number newly loaded.
        """
        keys = []
        seen = set()
        for e in experts:
            k = (int(layer), int(e))
            if k in seen or k not in self.index or self.arena.contains(k):
                continue
            seen.add(k)
            keys.append(k)
        if not keys:
            return 0
        with self.arena.lock:
            free = self.arena.n_slots - sum(1 for s in self.arena.slots if s.key is not None)
        if free <= 0:
            return 0
        keys = keys[:free]  # warm free capacity only; never evict live residents
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=self._pool_workers)
        futures = [self._pool.submit(self._read_entry, k) for k in keys]
        loaded = 0
        for key, fut in zip(keys, futures):
            try:
                data, sha = fut.result()
            except (IntegrityError, IOError, OSError):
                self.prefetch_errors += 1
                continue
            with self.arena.lock:
                if self.arena.contains(key):
                    continue
                try:
                    self.arena.load(key, data, sha)
                except RuntimeError:
                    break  # arena full of pinned slots; leave the rest cold
            loaded += 1
        self.prefetches += loaded
        return loaded

    def stats(self) -> dict:
        total = self.hits + self.misses
        return {
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.arena.evictions,
            "hit_rate": (self.hits / total) if total else 0.0,
            "bytes_read": self.io.bytes_read,
            "prefetches": self.prefetches,
            "prefetch_errors": self.prefetch_errors,
            "resident_slots": sum(1 for s in self.arena.slots if s.key is not None),
            "arena_slots": self.arena.n_slots,
            "hot_set_size": self.hot.size(),
            "hot_top": [
                {"layer": k[0], "expert": k[1], "score": round(v, 6)}
                for k, v in self.hot.top(5)
            ],
            "io": self.io.stats(),
        }

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        self.io.close()
