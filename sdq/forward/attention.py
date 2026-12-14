from __future__ import annotations

from typing import Dict, List

import numpy as np

from ..config import ModelConfig


def mqa_attention(h: np.ndarray, w: Dict[str, np.ndarray], cache: Dict[str, List], cfg: ModelConfig) -> np.ndarray:
    """Minimal causal multi-query attention for the synthetic backend.

    One token at a time; K/V history is appended to the per-layer cache.
    """
    q = (h @ w["wq"].T).astype(np.float32)
    k = (h @ w["wk"].T).astype(np.float32)
    v = (h @ w["wv"].T).astype(np.float32)
    cache["k"].append(k)
    cache["v"].append(v)
    keys = np.stack(cache["k"])  # [t, kv_dim]
    vals = np.stack(cache["v"])  # [t, kv_dim]

    heads = cfg.num_attention_heads
    kv_heads = cfg.num_key_value_heads
    hd = cfg.head_dim
    q = q.reshape(heads, hd)
    inv_sqrt = np.float32(1.0 / np.sqrt(float(hd)))

    outs = []
    for hi in range(heads):
        khi = (hi * kv_heads) // heads
        kh = keys[:, khi * hd:(khi + 1) * hd]
        vh = vals[:, khi * hd:(khi + 1) * hd]
        scores = (q[hi] @ kh.T) * inv_sqrt
        scores = scores - np.max(scores)
        probs = np.exp(scores)
        probs = probs / np.sum(probs)
        outs.append(probs @ vh)
    o = np.concatenate(outs)  # [heads*hd]
    return (o @ w["wo"].T).astype(np.float32)
