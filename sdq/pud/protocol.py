"""Wire protocol for the PUD host<->device command interface.

Byte-compatible with csrc/pud_abi.h. This module is pure encode/decode: it
touches no hardware and runs no model, so it is fully testable on any host.
The device semantics (timing/energy/interface bytes) live in hwconfig/model and
are exercised as oracle vectors in docs/pud_vectors.json.

STATUS: DESIGNED. Encoding/decoding is real and unit-tested; the device itself
is a hardware gate (docs/HW_PIM.md).
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Dict

MAGIC = 0x50554431  # "PUD1"
ABI_VERSION = 1

# Packet layouts (little-endian, no implicit padding).
CMD = struct.Struct("<IIIIQQQQ")   # 48 bytes
RESP = struct.Struct("<IIQQQ")     # 32 bytes

CMD_SIZE = CMD.size
RESP_SIZE = RESP.size


class Opcode(IntEnum):
    NOP = 0x0
    ENUMERATE = 0x1
    CAPABILITIES = 0x2
    UPLOAD = 0x3
    ACT_GEMV = 0x4
    READOUT = 0x5
    STATUS = 0x6
    RESET = 0x7
    COUNTERS = 0x8
    FUSED_EXPERT_GEMV = 0x9


class Csr(IntEnum):
    MAGIC = 0x000
    VERSION = 0x004
    CAPABILITIES = 0x008
    STATUS = 0x00C
    CMD_OPCODE = 0x010
    CMD_ROWS = 0x014
    CMD_COLS = 0x018
    CMD_HANDLE_LO = 0x01C
    CMD_HANDLE_HI = 0x020
    CMD_ACT_LO = 0x024
    CMD_ACT_HI = 0x028
    CMD_OUT_LO = 0x02C
    CMD_OUT_HI = 0x030
    CMD_FLAGS = 0x034
    CMD_GO = 0x038
    IRQ_STATUS = 0x03C
    IRQ_CLEAR = 0x040
    COUNT_BYTES_LO = 0x044
    COUNT_BYTES_HI = 0x048
    COUNT_MACS_LO = 0x04C
    COUNT_MACS_HI = 0x050
    COUNT_CYCLES_LO = 0x054
    COUNT_CYCLES_HI = 0x058


class StatusBits(IntEnum):
    BUSY = 1 << 0
    DONE = 1 << 1
    ERROR = 1 << 2
    ECC = 1 << 3


class CapabilityBits(IntEnum):
    MAC = 1 << 0
    COUNTERS = 1 << 1
    ECC = 1 << 2
    FUSED = 1 << 3


class Flags(IntEnum):
    ACCUMULATE = 1 << 0        # on-die weighted expert merge
    ROUTING_WEIGHTS = 1 << 1   # host supplies fp32 routing weights


@dataclass(frozen=True)
class PudCommand:
    opcode: int
    rows: int = 0
    cols: int = 0
    flags: int = 0
    weight_handle: int = 0
    act_addr: int = 0
    out_addr: int = 0
    user: int = 0

    def encode(self) -> bytes:
        return CMD.pack(
            int(self.opcode) & 0xFFFFFFFF,
            int(self.rows) & 0xFFFFFFFF,
            int(self.cols) & 0xFFFFFFFF,
            int(self.flags) & 0xFFFFFFFF,
            int(self.weight_handle) & 0xFFFFFFFFFFFFFFFF,
            int(self.act_addr) & 0xFFFFFFFFFFFFFFFF,
            int(self.out_addr) & 0xFFFFFFFFFFFFFFFF,
            int(self.user) & 0xFFFFFFFFFFFFFFFF,
        )

    @classmethod
    def decode(cls, buf: bytes) -> "PudCommand":
        if len(buf) != CMD_SIZE:
            raise ValueError("command buffer must be %d bytes, got %d"
                             % (CMD_SIZE, len(buf)))
        op, rows, cols, flags, handle, act, out, user = CMD.unpack(buf)
        return cls(opcode=op, rows=rows, cols=cols, flags=flags,
                   weight_handle=handle, act_addr=act, out_addr=out, user=user)

    def to_dict(self) -> Dict[str, int]:
        return {
            "opcode": int(self.opcode), "rows": int(self.rows),
            "cols": int(self.cols), "flags": int(self.flags),
            "weight_handle": int(self.weight_handle),
            "act_addr": int(self.act_addr), "out_addr": int(self.out_addr),
            "user": int(self.user),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PudCommand":
        return cls(opcode=int(data["opcode"]), rows=int(data.get("rows", 0)),
                   cols=int(data.get("cols", 0)),
                   flags=int(data.get("flags", 0)),
                   weight_handle=int(data.get("weight_handle", 0)),
                   act_addr=int(data.get("act_addr", 0)),
                   out_addr=int(data.get("out_addr", 0)),
                   user=int(data.get("user", 0)))


@dataclass(frozen=True)
class PudResponse:
    status: int
    cycles: int
    interface_bytes: int
    macs: int
    user: int = 0

    def encode(self) -> bytes:
        return RESP.pack(int(self.status) & 0xFFFFFFFF,
                         int(self.cycles) & 0xFFFFFFFF,
                         int(self.interface_bytes) & 0xFFFFFFFFFFFFFFFF,
                         int(self.macs) & 0xFFFFFFFFFFFFFFFF,
                         int(self.user) & 0xFFFFFFFFFFFFFFFF)

    @classmethod
    def decode(cls, buf: bytes) -> "PudResponse":
        if len(buf) != RESP_SIZE:
            raise ValueError("response buffer must be %d bytes, got %d"
                             % (RESP_SIZE, len(buf)))
        status, cycles, nbytes, macs, user = RESP.unpack(buf)
        return cls(status=status, cycles=cycles, interface_bytes=nbytes,
                   macs=macs, user=user)


def make_act_gemv(rows: int, cols: int, weight_handle: int,
                  act_addr: int, out_addr: int, user: int = 0) -> PudCommand:
    """Build an ACT_GEMV command: one GEMV request against device-resident weights.

    Note there is no weight payload field: weights stay on the device, addressed
    by handle. Only the activation (act_addr) crosses in and the result
    (out_addr) crosses out.
    """
    return PudCommand(opcode=Opcode.ACT_GEMV, rows=rows, cols=cols,
                      weight_handle=weight_handle, act_addr=act_addr,
                      out_addr=out_addr, user=user)


def make_fused_expert_gemv(hidden: int, inter: int, weight_handle: int,
                           act_addr: int, out_addr: int,
                           routing_addr: int) -> PudCommand:
    """Fused routed expert: w1/w3/w2 + SwiGLU + weighted merge on-die.

    `routing_addr` points at one fp32 routing weight per expert; it travels in
    the `user` field, which the response echoes. The baseline ACT_GEMV keeps
    `user` opaque. DESIGNED only: no device implements this yet.
    """
    flags = int(Flags.ACCUMULATE) | int(Flags.ROUTING_WEIGHTS)
    return PudCommand(opcode=Opcode.FUSED_EXPERT_GEMV, rows=hidden,
                      cols=inter, flags=flags, weight_handle=weight_handle,
                      act_addr=act_addr, out_addr=out_addr,
                      user=routing_addr)


__all__ = [
    "MAGIC", "ABI_VERSION", "CMD", "RESP", "CMD_SIZE", "RESP_SIZE",
    "Opcode", "Csr", "StatusBits", "CapabilityBits", "Flags",
    "PudCommand", "PudResponse", "make_act_gemv", "make_fused_expert_gemv",
]
