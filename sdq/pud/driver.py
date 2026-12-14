"""Host driver for a PUD device via a UIO / PCIe BAR memory mapping.

This is the real host side of the ABI in csrc/pud_abi.h: it maps the CSR
window, writes the command registers, rings the doorbell, and polls the
interrupt/counter registers for completion. It performs no simulation and has
no software fallback: if no device node exists it raises DeviceNotPresent.

On this development machine (macOS, no PUD hardware) every construction raises
DeviceNotPresent. That is the intended, honest behavior. The device itself is
the hardware gate documented in docs/HW_FPGA.md (near-memory FPGA) and
docs/HW_PIM.md (die-side MAC).

Counter semantics: the device CSRs count cumulative bytes/macs/cycles since
reset. issue() snapshots them, and wait_response() returns the per-command
deltas, matching protocol.PudResponse and the oracle vectors.
"""
from __future__ import annotations

import mmap
import os
import struct
import time
from typing import Optional, Tuple

from .protocol import (
    MAGIC,
    ABI_VERSION,
    CapabilityBits,
    Csr,
    PudCommand,
    PudResponse,
    StatusBits,
    make_act_gemv,
)

CSR_WINDOW_BYTES = 0x1000
DEFAULT_TIMEOUT_S = 30.0
POLL_INTERVAL_S = 50e-6

_CANDIDATE_NODES = ("/dev/uio0", "/dev/pud0")


class DeviceNotPresent(RuntimeError):
    """No PUD device node is available; nothing is faked in its place."""


class PudDeviceError(RuntimeError):
    """The device reported an error status while a command was outstanding."""


class PudTimeout(TimeoutError):
    """The device did not signal completion before the deadline."""


def find_device(explicit: Optional[str] = None) -> Optional[str]:
    """Return a device node path, or None. Explicit path must exist."""
    if explicit:
        return explicit if os.path.exists(explicit) else None
    for path in _CANDIDATE_NODES:
        if os.path.exists(path):
            return path
    return None


class PudDriver:
    """Mapped AXI4-Lite CSR aperture plus an optional device-memory (DMA) window."""

    def __init__(
        self,
        device: Optional[str] = None,
        csr_bytes: int = CSR_WINDOW_BYTES,
        dma_offset: int = 0,
        dma_bytes: int = 0,
    ):
        path = find_device(device)
        if path is None:
            raise DeviceNotPresent(
                "no PUD device node found (checked --device=%r, %s). "
                "A PUD device is required; there is no software fallback. "
                "See docs/HW_FPGA.md and docs/HW_PIM.md." % (device, ", ".join(_CANDIDATE_NODES))
            )
        if csr_bytes < int(Csr.COUNT_CYCLES_HI) + 4 or csr_bytes % 4:
            raise ValueError("csr_bytes must be a multiple of 4 covering all CSRs")

        self.path = path
        self._fd = os.open(path, os.O_RDWR | os.O_SYNC)
        try:
            self._csr = mmap.mmap(self._fd, csr_bytes, mmap.MAP_SHARED,
                                  mmap.PROT_READ | mmap.PROT_WRITE)
        except Exception:
            os.close(self._fd)
            raise

        self._dma = None
        if dma_bytes > 0:
            self._dma = mmap.mmap(self._fd, dma_bytes, mmap.MAP_SHARED,
                                  mmap.PROT_READ | mmap.PROT_WRITE,
                                  offset=dma_offset)
        self._dma_bytes = dma_bytes
        self._closed = False
        self._baseline: Tuple[int, int, int] = (0, 0, 0)

        if self.read_reg(Csr.MAGIC) != MAGIC:
            self.close()
            raise DeviceNotPresent(
                "device node %s does not expose PUD magic %#x; wrong device or "
                "bitstream not loaded" % (path, MAGIC)
            )

    # -- register access ---------------------------------------------------
    def read_reg(self, reg: int) -> int:
        return struct.unpack_from("<I", self._csr, int(reg))[0]

    def write_reg(self, reg: int, value: int) -> None:
        struct.pack_into("<I", self._csr, int(reg), int(value) & 0xFFFFFFFF)

    def _read64(self, lo: int, hi: int) -> int:
        # lo first is not atomic; device counters are read while idle, so a
        # stable pair is expected. Hosts that need atomicity read twice.
        return self.read_reg(lo) | (self.read_reg(hi) << 32)

    # -- device memory (DMA) ----------------------------------------------
    def _check_window(self, addr: int, nbytes: int) -> None:
        if self._dma is None:
            raise DeviceNotPresent(
                "no device-memory window was mapped; construct PudDriver with "
                "dma_offset/dma_bytes for the board's DMA aperture"
            )
        if addr < 0 or nbytes < 0 or addr + nbytes > self._dma_bytes:
            raise ValueError("access [%#x, %#x) outside DMA window of %#x bytes"
                             % (addr, addr + nbytes, self._dma_bytes))

    def write_mem(self, addr: int, data: bytes) -> None:
        self._check_window(addr, len(data))
        self._dma[addr:addr + len(data)] = data

    def read_mem(self, addr: int, nbytes: int) -> bytes:
        self._check_window(addr, nbytes)
        return bytes(self._dma[addr:addr + nbytes])

    # -- device control ----------------------------------------------------
    def enumerate(self) -> dict:
        return {
            "path": self.path,
            "magic": self.read_reg(Csr.MAGIC),
            "version": self.read_reg(Csr.VERSION),
            "abi_version": ABI_VERSION,
            "capabilities": self.read_reg(Csr.CAPABILITIES),
            "has_mac": bool(self.read_reg(Csr.CAPABILITIES) & CapabilityBits.MAC),
            "has_counters": bool(self.read_reg(Csr.CAPABILITIES) & CapabilityBits.COUNTERS),
            "has_ecc": bool(self.read_reg(Csr.CAPABILITIES) & CapabilityBits.ECC),
        }

    def _snapshot(self) -> Tuple[int, int, int]:
        return (
            self._read64(Csr.COUNT_BYTES_LO, Csr.COUNT_BYTES_HI),
            self._read64(Csr.COUNT_MACS_LO, Csr.COUNT_MACS_HI),
            self._read64(Csr.COUNT_CYCLES_LO, Csr.COUNT_CYCLES_HI),
        )

    def issue(self, cmd: PudCommand) -> None:
        """Write a command's CSR fields and ring the doorbell."""
        if self._closed:
            raise ValueError("driver is closed")
        self._baseline = self._snapshot()
        self.write_reg(Csr.IRQ_CLEAR, 1)
        self.write_reg(Csr.CMD_OPCODE, int(cmd.opcode))
        self.write_reg(Csr.CMD_ROWS, cmd.rows)
        self.write_reg(Csr.CMD_COLS, cmd.cols)
        self.write_reg(Csr.CMD_FLAGS, cmd.flags)
        self.write_reg(Csr.CMD_HANDLE_LO, cmd.weight_handle & 0xFFFFFFFF)
        self.write_reg(Csr.CMD_HANDLE_HI, (cmd.weight_handle >> 32) & 0xFFFFFFFF)
        self.write_reg(Csr.CMD_ACT_LO, cmd.act_addr & 0xFFFFFFFF)
        self.write_reg(Csr.CMD_ACT_HI, (cmd.act_addr >> 32) & 0xFFFFFFFF)
        self.write_reg(Csr.CMD_OUT_LO, cmd.out_addr & 0xFFFFFFFF)
        self.write_reg(Csr.CMD_OUT_HI, (cmd.out_addr >> 32) & 0xFFFFFFFF)
        self.write_reg(Csr.CMD_GO, 1)

    def wait_response(self, user: int = 0,
                      timeout_s: float = DEFAULT_TIMEOUT_S) -> PudResponse:
        """Block until the command completes; return per-command deltas."""
        deadline = time.monotonic() + timeout_s
        while True:
            if self.read_reg(Csr.IRQ_STATUS) != 0:
                break
            if time.monotonic() > deadline:
                raise PudTimeout("PUD command did not complete in %.3fs"
                                 % timeout_s)
            time.sleep(POLL_INTERVAL_S)

        status = self.read_reg(Csr.STATUS)
        if status & (StatusBits.ERROR | StatusBits.ECC):
            raise PudDeviceError("device status %#x after command" % status)

        b0, m0, c0 = self._baseline
        b1, m1, c1 = self._snapshot()
        return PudResponse(status=status, cycles=(c1 - c0) & 0xFFFFFFFF,
                           interface_bytes=b1 - b0, macs=m1 - m0,
                           user=user)

    def run_gemv(self, rows: int, cols: int, weight_handle: int,
                 act_addr: int, out_addr: int, user: int = 0,
                 timeout_s: float = DEFAULT_TIMEOUT_S) -> PudResponse:
        self.issue(make_act_gemv(rows, cols, weight_handle, act_addr, out_addr,
                                 user))
        return self.wait_response(user=user, timeout_s=timeout_s)

    # -- lifecycle ---------------------------------------------------------
    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._dma is not None:
            self._dma.close()
        self._csr.close()
        os.close(self._fd)

    def __enter__(self) -> "PudDriver":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


__all__ = [
    "DeviceNotPresent", "PudDeviceError", "PudTimeout",
    "find_device", "PudDriver", "CSR_WINDOW_BYTES",
]
