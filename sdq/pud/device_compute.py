"""Handle-based compute seam for the PUD device.

Unlike the host backends, this path never receives an expert blob. A GEMV is
issued by weight handle: the activation vector is written to device memory, the
command names the resident tile, and the result vector is read back. This is
what "weights are the computation" means at the interface: the weights stay on
the device.

Activation and result payloads are raw device bytes (bf16 in, fp32-width out
per configs/pud_hw.json). Encoding/decoding belongs to the model adapter; this
layer moves bytes exactly as the ABI defines them and records the device's own
cycle/byte/MAC counters.

STATUS: DESIGNED. Real transport code; requires a PUD device. With no device it
cannot be constructed (the driver raises DeviceNotPresent).
"""
from __future__ import annotations

from typing import Optional

from .hwconfig import load_hw_config
from .driver import PudDriver
from .source import PudWeightStore

DEFAULT_ACT_ADDR = 0x1000_0000
DEFAULT_OUT_ADDR = 0x1001_0000


class BlobNotAccepted(RuntimeError):
    """Raised when a caller tries to push expert weights into the PUD path."""


class PudDeviceCompute:
    name = "pud"

    def __init__(self, driver: PudDriver, store: PudWeightStore,
                 hw_config: Optional[dict] = None,
                 act_addr: int = DEFAULT_ACT_ADDR,
                 out_addr: int = DEFAULT_OUT_ADDR):
        self.driver = driver
        self.store = store
        cfg = hw_config if hw_config is not None else (store.cfg or load_hw_config())
        iface = cfg["interface"]
        self.act_w = int(iface["act_stream_bits"])
        self.res_w = int(iface["result_stream_bits"])
        if self.act_w % 8 or self.res_w % 8:
            raise ValueError("stream widths must be byte multiples")
        self.act_addr = int(act_addr)
        self.out_addr = int(out_addr)

        self.commands = 0
        self.cycles = 0
        self.interface_bytes = 0
        self.macs = 0
        self._user = 0

    def gemv(self, handle: int, act_bytes: bytes, rows: int, cols: int,
             out_addr: Optional[int] = None) -> bytes:
        """Issue one ACT_GEMV against device-resident weights; return raw results."""
        expected = int(cols) * (self.act_w // 8)
        if len(act_bytes) != expected:
            raise ValueError("activation is %d bytes, expected %d (cols=%d, %d-bit)"
                             % (len(act_bytes), expected, cols, self.act_w))
        out = self.out_addr if out_addr is None else int(out_addr)

        self.driver.write_mem(self.act_addr, act_bytes)
        self._user = (self._user + 1) & 0xFFFFFFFF
        resp = self.driver.run_gemv(rows, cols, handle, self.act_addr, out,
                                    self._user)
        data = self.driver.read_mem(out, int(rows) * (self.res_w // 8))

        self.commands += 1
        self.cycles += resp.cycles
        self.interface_bytes += resp.interface_bytes
        self.macs += resp.macs
        return data

    def gemv_expert(self, layer: int, expert: int, tile: int,
                    act_bytes: bytes, rows: int, cols: int) -> bytes:
        handle = self.store.tile_handle(layer, expert, tile)
        return self.gemv(handle, act_bytes, rows, cols)

    def swiglu(self, cfg, blob, x):
        raise BlobNotAccepted(
            "the PUD backend is handle-based: it computes from device-resident "
            "weights via gemv(handle, ...) and never accepts an expert blob. "
            "Select --kernel pud only with a PUD device present."
        )

    def stats(self) -> dict:
        return {
            "commands": self.commands,
            "cycles": self.cycles,
            "interface_bytes": self.interface_bytes,
            "macs": self.macs,
        }


__all__ = ["PudDeviceCompute", "BlobNotAccepted", "DEFAULT_ACT_ADDR", "DEFAULT_OUT_ADDR"]
