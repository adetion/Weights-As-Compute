from __future__ import annotations

import threading
from typing import Dict, Optional, Tuple


class Slot:
    __slots__ = ("index", "key", "data", "sha256", "pin", "last_used")

    def __init__(self, index: int):
        self.index = index
        self.key: Optional[Tuple[int, int]] = None
        self.data: Optional[bytes] = None
        self.sha256: Optional[str] = None
        self.pin = 0
        self.last_used = 0


class Arena:
    """Fixed-capacity, byte-bounded cache of raw expert blobs.

    Invariants:
      - at most n_slots experts are resident;
      - a pinned slot is never evicted;
      - a key maps to at most one slot.
    """

    def __init__(self, n_slots: int, slot_bytes: int):
        if n_slots < 1:
            raise ValueError("arena needs at least one slot")
        self.n_slots = int(n_slots)
        self.slot_bytes = int(slot_bytes)
        self.slots = [Slot(i) for i in range(self.n_slots)]
        self.by_key: Dict[Tuple[int, int], Slot] = {}
        self.clock = 0
        self.evictions = 0
        self.lock = threading.RLock()

    def get(self, key: Tuple[int, int]) -> Optional[Slot]:
        with self.lock:
            slot = self.by_key.get(key)
            if slot is not None:
                self.clock += 1
                slot.last_used = self.clock
            return slot

    def contains(self, key: Tuple[int, int]) -> bool:
        """Resident check that does not disturb LRU recency."""
        with self.lock:
            return key in self.by_key

    def _find_free_or_evict(self) -> Slot:
        for slot in self.slots:
            if slot.key is None:
                return slot
        victim = None
        for slot in self.slots:
            if slot.pin > 0:
                continue
            if victim is None or slot.last_used < victim.last_used:
                victim = slot
        if victim is None:
            raise RuntimeError("arena full and every slot is pinned")
        del self.by_key[victim.key]
        self.evictions += 1
        victim.key = None
        victim.sha256 = None
        victim.data = None
        return victim

    def load(self, key: Tuple[int, int], data: bytes, sha256: str) -> Slot:
        with self.lock:
            if len(data) != self.slot_bytes:
                raise ValueError(
                    "blob size %d != slot_bytes %d" % (len(data), self.slot_bytes)
                )
            slot = self._find_free_or_evict()
            slot.key = key
            slot.data = data
            slot.sha256 = sha256
            self.clock += 1
            slot.last_used = self.clock
            self.by_key[key] = slot
            return slot

    def pin(self, slot: Slot) -> None:
        with self.lock:
            slot.pin += 1

    def unpin(self, slot: Slot) -> None:
        with self.lock:
            if slot.pin <= 0:
                raise RuntimeError("unpin without matching pin")
            slot.pin -= 1

    def resident_bytes(self) -> int:
        with self.lock:
            return sum(1 for s in self.slots if s.key is not None) * self.slot_bytes
