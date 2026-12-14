from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from ..config import ModelConfig
from .compute import default_compute


def _softplus(z: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(-np.abs(z))) + np.maximum(z, 0.0)


def _silu(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -60.0, 60.0)
    return x / (1.0 + np.exp(-x))


def router_topk(h: np.ndarray, router_w: np.ndarray, cfg: ModelConfig) -> Tuple[np.ndarray, np.ndarray]:
    z = (router_w @ h).astype(np.float32)
    if cfg.scoring_func == "sqrtsoftplus":
        scores = np.sqrt(_softplus(z))
    elif cfg.scoring_func == "sigmoid":
        scores = 1.0 / (1.0 + np.exp(-z))
    else:
        scores = z
    k = cfg.num_experts_per_tok
    idx = np.argsort(-scores, kind="stable")[:k]
    weights = scores[idx]
    if cfg.norm_topk_prob:
        weights = weights / (np.sum(weights) + np.float32(1e-9))
    weights = (weights * np.float32(cfg.routed_scaling_factor)).astype(np.float32)
    return idx.astype(np.int64), weights


def moe_forward(h, layer, token_id, res: Dict[str, np.ndarray], source, cfg: ModelConfig,
                compute=None) -> np.ndarray:
    if compute is None:
        compute = default_compute()
    p = "layers.%d." % layer
    if layer < cfg.num_hash_layers:
        idx = res[p + "tid2eid"][:, int(token_id)].astype(np.int64)
        weights = np.full(cfg.num_experts_per_tok, 1.0 / cfg.num_experts_per_tok, dtype=np.float32)
    else:
        idx, weights = router_topk(h, res[p + "router.weight"], cfg)

    if getattr(source, "prefetch_enabled", False):
        source.prefetch(layer, [int(e) for e in idx])

    out = np.zeros(cfg.hidden_size, dtype=np.float32)
    for expert, weight in zip(idx, weights):
        with source.acquire(layer, int(expert)) as lease:
            y = compute.swiglu(cfg, lease.data, h)
        out += np.float32(weight) * y

    gate = res[p + "shared.w1"] @ h
    up = res[p + "shared.w3"] @ h
    out += res[p + "shared.w2"] @ (_silu(gate) * up)
    return out.astype(np.float32)
