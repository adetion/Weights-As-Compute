"""Pre-registered synthetic MoE routing workload (Stage 2).

Frozen by ``docs/STAGE2_PREREG.md`` §5. Deterministic given ``seed``:

- routed expert popularity ``p_e ∝ exp(sigma * z_e)``, ``z_e ~ N(0,1)`` drawn
  once per seed;
- layer correlation ``p_l ∝ (1-rho) * p_base + rho * p_{l-1}``, ``p_{-1}=p_base``;
- per token and layer, ``topk`` distinct routed experts sampled without
  replacement, plus one always-active shared expert;
- ``batch`` independent tokens per layer.

Arrival is uniform in the primary study. The Poisson helper is for a
sensitivity report only and never feeds a verdict.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

import numpy as np

from .schedule import Chain
from .sim import GemvRequest


@dataclass(frozen=True)
class WorkloadParams:
    layers: int = 43
    experts: int = 256
    topk: int = 6
    shared: int = 1
    hidden: int = 4096
    inter: int = 2048
    sigma: float = 1.0
    rho: float = 0.5
    batch: int = 1
    seed: int = 0

    def validate(self) -> None:
        for name in ("layers", "experts", "topk", "shared", "hidden",
                     "inter", "batch"):
            if int(getattr(self, name)) <= 0:
                raise ValueError("%s must be positive" % name)
        if self.topk > self.experts:
            raise ValueError("topk cannot exceed routed experts")
        if self.sigma < 0:
            raise ValueError("sigma must be >= 0")
        if not (0.0 <= self.rho <= 1.0):
            raise ValueError("rho must be in [0, 1]")

    @property
    def chains_per_token(self) -> int:
        return self.layers * (self.topk + self.shared)

    @property
    def gemvs_per_token(self) -> int:
        return self.chains_per_token * 3

    def to_dict(self) -> dict:
        return asdict(self)


def base_popularity(p: WorkloadParams) -> np.ndarray:
    p.validate()
    rng = np.random.RandomState(p.seed)
    z = rng.normal(size=p.experts)
    w = np.exp(p.sigma * z)
    return w / w.sum()


def layer_popularities(p: WorkloadParams) -> List[np.ndarray]:
    """p_{-1}=p_base, then p_l=(1-rho)p_base+rho p_{l-1}, normalized."""
    base = base_popularity(p)
    out = []
    prev = base
    for _ in range(p.layers):
        cur = (1.0 - p.rho) * base + p.rho * prev
        cur = cur / cur.sum()
        out.append(cur)
        prev = cur
    return out


def sample_routes(p: WorkloadParams,
                  seed_offset: int = 0) -> List[List[Dict]]:
    """Return per-token per-layer routed expert lists (sorted, deterministic)."""
    p.validate()
    layers = layer_popularities(p)
    rng = np.random.RandomState(p.seed * 100003 + seed_offset)
    routed: List[List[Dict]] = []
    for token in range(p.batch):
        per_layer = []
        for layer in range(p.layers):
            picks = rng.choice(p.experts, size=p.topk, replace=False,
                               p=layers[layer])
            per_layer.append({
                "layer": layer,
                "routed": sorted(int(x) for x in picks),
                "shared": int(p.experts),
            })
        routed.append(per_layer)
    return routed


def build_workload(p: WorkloadParams) -> dict:
    routes = sample_routes(p)
    payload = {
        "params": p.to_dict(),
        "routes": routes,
        "chains_per_token": p.chains_per_token,
        "gemvs_per_token": p.gemvs_per_token,
        "total_chains": p.chains_per_token * p.batch,
        "total_gemvs": p.gemvs_per_token * p.batch,
    }
    canon = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    payload["manifest_sha256"] = hashlib.sha256(canon.encode()).hexdigest()
    return payload


def chains_for_token(workload: dict, token: int) -> List[Chain]:
    """Chain list for one sampled token, reusing schedule.Chain/GemvRequest."""
    p = workload["params"]
    hidden, inter = int(p["hidden"]), int(p["inter"])
    out: List[Chain] = []
    for layer_rec in workload["routes"][token]:
        experts = [(e, False) for e in layer_rec["routed"]]
        experts.append((int(layer_rec["shared"]), True))
        for expert, shared in experts:
            prefix = "L%d.%s%d." % (layer_rec["layer"],
                                    "s" if shared else "e", expert)
            out.append(Chain(
                layer=int(layer_rec["layer"]), expert=int(expert),
                shared=bool(shared),
                requests=tuple([
                    GemvRequest(prefix + "w1", inter, hidden),
                    GemvRequest(prefix + "w3", inter, hidden),
                    GemvRequest(prefix + "w2", hidden, inter),
                ])))
    return out


def token_chains(workload: dict) -> List[List[Chain]]:
    return [chains_for_token(workload, t)
            for t in range(len(workload["routes"]))]


def poisson_waves(batch: int, seed: int, mean: float = 1.0) -> List[int]:
    """Sensitivity-only arrival multiplicity (never used for a verdict)."""
    if batch <= 0 or mean <= 0:
        raise ValueError("batch and mean must be positive")
    rng = np.random.RandomState(int(seed) + 7919)
    return [int(x) for x in rng.poisson(mean, size=batch)]


def verify_manifest(workload: dict) -> bool:
    payload = {k: v for k, v in workload.items() if k != "manifest_sha256"}
    canon = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return (hashlib.sha256(canon.encode()).hexdigest()
            == workload.get("manifest_sha256"))


__all__ = ["WorkloadParams", "base_popularity", "layer_popularities",
           "sample_routes", "build_workload", "chains_for_token",
           "token_chains", "poisson_waves", "verify_manifest"]
