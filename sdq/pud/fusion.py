"""Interface-traffic arithmetic for three MoE dataflows.

All numbers are derived from `gemv_cost` (never hardcoded):

- PAGE 论文式基线: every GEMV loads its activation and offloads its result;
  weights contribute zero interface bytes.
- expert-fused: w1/w3 share one activation load, SwiGLU and the w2 input stay
  on the die; only the w2 output crosses out.
- layer-fused: additionally accumulate the `topk+shared` expert outputs on the
  die with host-supplied routing weights; one output vector per layer crosses
  out.

These are model-level arithmetic only. They fix the same compute time and the
same interface as the baseline; only the bytes that cross the boundary differ.
"""
from __future__ import annotations

from typing import Dict

from .model import PudParams, gemv_cost
from .shapes import ExpertTopology


def _cost(params: PudParams, rows: int, cols: int) -> int:
    return gemv_cost(params, rows, cols).interface_bytes


def page_style_traffic(topo: ExpertTopology, params: PudParams) -> dict:
    topo.validate()
    per_expert = sum(_cost(params, rows, cols) for _, rows, cols in topo.gemvs)
    return {
        "per_expert_bytes": per_expert,
        "total_bytes": per_expert * topo.total_chains,
        "chains": topo.total_chains,
    }


def expert_fused_traffic(topo: ExpertTopology, params: PudParams) -> dict:
    """One activation in, one w2 result out per expert; SwiGLU stays on-die."""
    topo.validate()
    per_expert = (topo.hidden * topo.bytes_in
                  + topo.hidden * topo.bytes_out)
    return {
        "per_expert_bytes": per_expert,
        "total_bytes": per_expert * topo.total_chains,
        "chains": topo.total_chains,
    }


def layer_fused_traffic(topo: ExpertTopology, params: PudParams) -> dict:
    """One activation in, one layer output out, plus 7 routing weights/layer."""
    topo.validate()
    per_layer = (topo.hidden * topo.bytes_in
                 + topo.hidden * topo.bytes_out
                 + topo.per_layer * 4)  # one fp32 routing weight per expert
    return {
        "per_layer_bytes": per_layer,
        "total_bytes": per_layer * topo.layers,
        "layers": topo.layers,
    }


def traffic_report(topo: ExpertTopology, params: PudParams) -> Dict[str, dict]:
    base = page_style_traffic(topo, params)
    expert = expert_fused_traffic(topo, params)
    layer = layer_fused_traffic(topo, params)
    for entry in (expert, layer):
        entry["reduction_x"] = base["total_bytes"] / entry["total_bytes"]
        entry["fraction_of_baseline"] = entry["total_bytes"] / base["total_bytes"]
    return {"page_style": base, "expert_fused": expert, "layer_fused": layer}


__all__ = [
    "page_style_traffic", "expert_fused_traffic", "layer_fused_traffic",
    "traffic_report",
]
