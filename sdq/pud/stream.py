"""L1 near-memory streaming model (model-only, no hardware).

Models an FPGA-on-board streaming GEMV engine that is fed an expert blob and
performs all three expert GEMVs with a fixed lane array. The engine overlaps
blob streaming with compute, so per-expert time is max(io, compute), and the
serial time is their sum.

This is a dataflow/throughput model. It does not claim an implementation; the
board and its DDR interface are the gate for the real thing (see
docs/PUD_SPEC.md). Functionally it wraps NumpyCompute, so results stay exact.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

from ..config import ModelConfig
from ..forward.compute import NumpyCompute


@dataclass(frozen=True)
class StreamParams:
    lanes: int = 4096              # MAC lanes in the streaming array
    clock_ghz: float = 0.5
    io_gbps: float = 3.5           # effective blob feed bandwidth, GB/s (decimal)
    e_byte_pj: float = 20.0
    e_mac_pj: float = 0.0

    def validate(self) -> None:
        for name in ("lanes",):
            if int(getattr(self, name)) <= 0:
                raise ValueError("%s must be positive" % name)
        for name in ("clock_ghz", "io_gbps"):
            if float(getattr(self, name)) <= 0:
                raise ValueError("%s must be positive" % name)
        if self.e_byte_pj < 0 or self.e_mac_pj < 0:
            raise ValueError("energy coefficients must be >= 0")

    def to_dict(self) -> dict:
        return asdict(self)

    def replaced(self, **overrides) -> "StreamParams":
        from dataclasses import replace
        p = replace(self, **overrides)
        p.validate()
        return p


def _cost(params: StreamParams, macs: int, blob_bytes: int) -> dict:
    io_ns = blob_bytes / params.io_gbps
    compute_ns = macs / (params.lanes * params.clock_ghz)
    return {
        "blob_bytes": blob_bytes,
        "macs": macs,
        "io_ns": io_ns,
        "compute_ns": compute_ns,
        "overlap_ns": max(io_ns, compute_ns),
        "serial_ns": io_ns + compute_ns,
        "energy_pj": blob_bytes * params.e_byte_pj + macs * params.e_mac_pj,
    }


def gemv_stream_cost(params: StreamParams, rows: int, cols: int,
                     activation_bytes: int, result_bytes: int) -> dict:
    params.validate()
    rows, cols = int(rows), int(cols)
    if rows <= 0 or cols <= 0:
        raise ValueError("rows and cols must be positive")
    return _cost(params, rows * cols, int(activation_bytes) + int(result_bytes))


def expert_stream_cost(params: StreamParams, hidden: int, inter: int,
                       blob_bytes: int) -> dict:
    params.validate()
    hidden, inter = int(hidden), int(inter)
    if hidden <= 0 or inter <= 0 or blob_bytes <= 0:
        raise ValueError("hidden, inter, blob_bytes must be positive")
    return _cost(params, 3 * hidden * inter, int(blob_bytes))


class StreamCompute:
    """Functional compute plus the streaming cost accounting."""

    name = "stream"

    def __init__(self, params: Optional[StreamParams] = None,
                 inner: Optional[NumpyCompute] = None):
        self.params = params or StreamParams()
        self.params.validate()
        self.inner = inner or NumpyCompute()
        self.calls = 0
        self.bytes_streamed = 0
        self.macs = 0
        self.io_ns = 0.0
        self.compute_ns = 0.0
        self.overlap_ns = 0.0
        self.serial_ns = 0.0
        self.energy_pj = 0.0

    def swiglu(self, cfg: ModelConfig, blob: bytes, x):
        if len(blob) != cfg.expert_blob_bytes():
            raise ValueError("blob size %d != expert_blob_bytes %d"
                             % (len(blob), cfg.expert_blob_bytes()))
        out = self.inner.swiglu(cfg, blob, x)
        cost = expert_stream_cost(self.params, cfg.hidden_size,
                                  cfg.moe_intermediate_size, len(blob))
        self.calls += 1
        self.bytes_streamed += cost["blob_bytes"]
        self.macs += cost["macs"]
        self.io_ns += cost["io_ns"]
        self.compute_ns += cost["compute_ns"]
        self.overlap_ns += cost["overlap_ns"]
        self.serial_ns += cost["serial_ns"]
        self.energy_pj += cost["energy_pj"]
        return out

    def stats(self) -> dict:
        return {
            "params": self.params.to_dict(),
            "calls": self.calls,
            "bytes_streamed": self.bytes_streamed,
            "macs": self.macs,
            "io_ns": round(self.io_ns, 6),
            "compute_ns": round(self.compute_ns, 6),
            "overlap_ns": round(self.overlap_ns, 6),
            "serial_ns": round(self.serial_ns, 6),
            "energy_pj": round(self.energy_pj, 6),
        }


__all__ = ["StreamParams", "StreamCompute", "gemv_stream_cost",
           "expert_stream_cost"]
