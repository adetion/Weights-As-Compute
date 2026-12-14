"""Device-resident weight store for the PUD path.

This is the structural difference from the host pager: an expert's weights are
written to device memory once and then addressed only by a 64-bit handle. The
host never holds or resends the weight blob during inference; commands carry
the handle, the activation vector, and the result address (csrc/pud_abi.h).

Handle layout follows configs/pud_hw.json `weight_handle`:
    handle = (layer << (expert_bits + tile_bits)) | (expert << tile_bits) | tile
with bounds checked against the configured bit widths so a malformed layer/
expert/tile cannot silently alias another tile.

STATUS: DESIGNED. The upload path is real device-memory code; with no device it
raises DeviceNotPresent via the driver. Nothing is emulated.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

from .hwconfig import load_hw_config
from .driver import DeviceNotPresent, PudDriver

ALIGN_BYTES = 4096


class PudWeightStore:
    """Device-memory expert store keyed by (layer, expert)."""

    def __init__(self, driver: PudDriver, hw_config: Optional[dict] = None,
                 base_addr: int = 0x0800_0000, capacity_bytes: Optional[int] = None,
                 tiles_per_expert: int = 3):
        self.driver = driver
        self.cfg = hw_config if hw_config is not None else load_hw_config()
        wh = self.cfg["weight_handle"]
        self.layer_bits = int(wh["layer_bits"])
        self.expert_bits = int(wh["expert_bits"])
        self.tile_bits = int(wh["tile_bits"])
        self.tiles_per_expert = int(tiles_per_expert)
        if self.tiles_per_expert < 1:
            raise ValueError("tiles_per_expert must be >= 1")

        self.base_addr = int(base_addr)
        self.capacity_bytes = capacity_bytes
        self._used = 0
        self._slots: Dict[Tuple[int, int], Tuple[int, int]] = {}

    # -- handle arithmetic -------------------------------------------------
    def _check_ids(self, layer: int, expert: int, tile: int) -> None:
        if not 0 <= layer < (1 << self.layer_bits):
            raise ValueError("layer %r outside %d bits" % (layer, self.layer_bits))
        if not 0 <= expert < (1 << self.expert_bits):
            raise ValueError("expert %r outside %d bits" % (expert, self.expert_bits))
        if not 0 <= tile < (1 << self.tile_bits):
            raise ValueError("tile %r outside %d bits" % (tile, self.tile_bits))

    def handle(self, layer: int, expert: int, tile: int = 0) -> int:
        self._check_ids(layer, expert, tile)
        shift_e = self.tile_bits
        shift_l = self.tile_bits + self.expert_bits
        return (int(layer) << shift_l) | (int(expert) << shift_e) | int(tile)

    # -- allocation / upload ----------------------------------------------
    def upload(self, layer: int, expert: int, blob: bytes) -> int:
        """Write one expert's weights to device memory; return its base address."""
        key = (int(layer), int(expert))
        if key in self._slots:
            return self._slots[key][0]
        self._check_ids(layer, expert, 0)

        nbytes = len(blob)
        if nbytes == 0:
            raise ValueError("empty expert blob")
        if nbytes % self.tiles_per_expert:
            raise ValueError(
                "blob of %d bytes is not divisible into %d tiles"
                % (nbytes, self.tiles_per_expert))

        offset = (self._used + ALIGN_BYTES - 1) // ALIGN_BYTES * ALIGN_BYTES
        addr = self.base_addr + offset
        if self.capacity_bytes is not None and offset + nbytes > self.capacity_bytes:
            raise MemoryError("device weight store full: %d + %d > %d bytes"
                              % (offset, nbytes, self.capacity_bytes))
        self.driver.write_mem(addr, blob)
        self._slots[key] = (addr, nbytes)
        self._used = offset + nbytes
        return addr

    def upload_file(self, layer: int, expert: int, path) -> int:
        return self.upload(layer, expert, Path(path).read_bytes())

    # -- lookup ------------------------------------------------------------
    def address(self, layer: int, expert: int, tile: int = 0) -> int:
        key = (int(layer), int(expert))
        if key not in self._slots:
            raise KeyError("expert %r is not resident on the device" % (key,))
        if not 0 <= int(tile) < self.tiles_per_expert:
            raise IndexError("tile %r outside expert's %d tiles"
                             % (tile, self.tiles_per_expert))
        self._check_ids(layer, expert, tile)
        slot_addr, nbytes = self._slots[key]
        tile_bytes = nbytes // self.tiles_per_expert
        return slot_addr + int(tile) * tile_bytes

    def tile_handle(self, layer: int, expert: int, tile: int = 0) -> int:
        if (int(layer), int(expert)) not in self._slots:
            raise KeyError("expert %r is not resident on the device"
                           % ((int(layer), int(expert)),))
        return self.handle(layer, expert, tile)

    @property
    def resident_bytes(self) -> int:
        return self._used

    @property
    def resident_experts(self) -> int:
        return len(self._slots)


__all__ = ["PudWeightStore", "ALIGN_BYTES", "DeviceNotPresent"]
