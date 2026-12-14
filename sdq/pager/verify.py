from __future__ import annotations

import hashlib
import threading

from .pager import IntegrityError


class Verifier:
    """Periodic integrity sweep for the "powered-resident + refresh" semantics.

    Every interval it re-hashes each resident slot; a mismatch triggers a reload
    from the store and re-verification. sweep_once() is available for tests.
    """

    def __init__(self, arena, io, index, interval: float = 60.0):
        self.arena = arena
        self.io = io
        self.index = index
        self.interval = float(interval)
        self._stop = threading.Event()
        self._thread = None
        self.checked = 0
        self.detections = 0
        self.reloads = 0

    def sweep_once(self) -> None:
        with self.arena.lock:
            for slot in self.arena.slots:
                if slot.key is None or slot.data is None:
                    continue
                # Never mutate bytes under an active lease: those bytes were
                # verified at load time, and the next sweep will cover the
                # slot once it is idle again.
                if slot.pin > 0:
                    continue
                self.checked += 1
                if hashlib.sha256(slot.data).hexdigest() == slot.sha256:
                    continue
                self.detections += 1
                entry = self.index[slot.key]
                fresh = self.io.read_at(entry["offset"], entry["nbytes"])
                if hashlib.sha256(fresh).hexdigest() != entry["sha256"]:
                    raise IntegrityError("store corrupted for %r" % (slot.key,))
                slot.data = fresh
                slot.sha256 = entry["sha256"]
                self.reloads += 1

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            self.sweep_once()

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def stats(self) -> dict:
        return {"checked": self.checked, "detections": self.detections, "reloads": self.reloads}
