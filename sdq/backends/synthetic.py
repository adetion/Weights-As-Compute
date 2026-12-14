from __future__ import annotations

from typing import Dict, Iterator, Tuple

import numpy as np

from ..config import ModelConfig


def _mix(seed: int, *parts: int) -> int:
    s = int(seed) & 0x7FFFFFFF
    for p in parts:
        s = (s * 1000003 + int(p)) & 0x7FFFFFFF
    return s


def expert_fields(cfg: ModelConfig, seed: int, layer: int, expert: int) -> Dict[str, np.ndarray]:
    rng = np.random.RandomState(_mix(seed, layer, expert))
    shapes = cfg.expert_field_shapes()
    return {
        name: (rng.standard_normal(shapes[name]) * np.float32(0.05)).astype(np.float32)
        for name in ("w1", "w3", "w2")
    }


def iter_experts(cfg: ModelConfig, seed: int) -> Iterator[Tuple[int, int, Dict[str, np.ndarray]]]:
    """Stream experts deterministically, one at a time (no full-model residency)."""
    for layer in range(cfg.num_hidden_layers):
        for expert in range(cfg.n_routed_experts):
            yield layer, expert, expert_fields(cfg, seed, layer, expert)


def resident_tensors(cfg: ModelConfig, seed: int) -> Dict[str, np.ndarray]:
    rng = np.random.RandomState(_mix(seed, 0x5EED))
    h = cfg.hidden_size
    i = cfg.moe_intermediate_size
    v = cfg.vocab_size
    kv = cfg.num_key_value_heads * cfg.head_dim
    qdim = cfg.num_attention_heads * cfg.head_dim

    out: Dict[str, np.ndarray] = {
        "embed.weight": (rng.standard_normal((v, h)) * np.float32(0.1)).astype(np.float32),
        "lm_head.weight": (rng.standard_normal((v, h)) * np.float32(0.1)).astype(np.float32),
        "norm_final.weight": np.ones(h, dtype=np.float32),
    }
    for layer in range(cfg.num_hidden_layers):
        p = "layers.%d." % layer
        out[p + "attn.wq"] = (rng.standard_normal((qdim, h)) * np.float32(0.05)).astype(np.float32)
        out[p + "attn.wk"] = (rng.standard_normal((kv, h)) * np.float32(0.05)).astype(np.float32)
        out[p + "attn.wv"] = (rng.standard_normal((kv, h)) * np.float32(0.05)).astype(np.float32)
        out[p + "attn.wo"] = (rng.standard_normal((h, qdim)) * np.float32(0.05)).astype(np.float32)
        out[p + "norm1.weight"] = np.ones(h, dtype=np.float32)
        out[p + "norm2.weight"] = np.ones(h, dtype=np.float32)
        out[p + "router.weight"] = (
            rng.standard_normal((cfg.n_routed_experts, h)) * np.float32(0.05)
        ).astype(np.float32)
        out[p + "shared.w1"] = (rng.standard_normal((i, h)) * np.float32(0.05)).astype(np.float32)
        out[p + "shared.w3"] = (rng.standard_normal((i, h)) * np.float32(0.05)).astype(np.float32)
        out[p + "shared.w2"] = (rng.standard_normal((h, i)) * np.float32(0.05)).astype(np.float32)
        if layer < cfg.num_hash_layers:
            out[p + "tid2eid"] = rng.randint(
                0, cfg.n_routed_experts, size=(cfg.num_experts_per_tok, v)
            ).astype(np.int32)
    return out
