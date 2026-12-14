"""Hot-set tracker for the "active-subset" maintenance semantics.

Counts expert accesses with periodic exponential decay and can report the
current hot set. The arena itself is the physical hot set (bounded slots); this
tracker only records popularity for policy experiments and soak reporting.
"""
from __future__ import annotations

from typing import Dict, List, Tuple


class HotSetTracker:
    def __init__(self, decay: float = 0.98, rescale_every: int = 4096):
        if not (0.0 < float(decay) <= 1.0):
            raise ValueError("decay must be in (0, 1]")
        if int(rescale_every) < 1:
            raise ValueError("rescale_every must be >= 1")
        self.decay = float(decay)
        self.rescale_every = int(rescale_every)
        self.counts: Dict[Tuple[int, int], float] = {}
        self.ops = 0

    def record(self, key: Tuple[int, int], weight: float = 1.0) -> None:
        key = (int(key[0]), int(key[1]))
        self.counts[key] = self.counts.get(key, 0.0) + float(weight)
        self.ops += 1
        if self.ops % self.rescale_every == 0:
            self._rescale()

    def _rescale(self) -> None:
        self.counts = {k: v * self.decay for k, v in self.counts.items()
                       if v * self.decay >= 1e-9}

    def top(self, n: int = 5) -> List[Tuple[Tuple[int, int], float]]:
        ranked = sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked[:max(0, int(n))]

    def size(self) -> int:
        return len(self.counts)

    def reset(self) -> None:
        self.counts.clear()
        self.ops = 0


__all__ = ["HotSetTracker"]
