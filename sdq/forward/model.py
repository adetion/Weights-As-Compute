from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from ..config import ModelConfig
from .attention import mqa_attention
from .moe import moe_forward


def _rmsnorm(x: np.ndarray, g: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return ((x / np.sqrt(np.mean(x * x) + np.float32(eps))) * g).astype(np.float32)


class SyntheticModel:
    """Config-driven decoder used for the M0 synthetic demonstration."""

    def __init__(self, cfg: ModelConfig, resident: Dict[str, np.ndarray], source,
                 compute=None):
        self.cfg = cfg
        self.res = resident
        self.source = source
        self.compute = compute
        self.caches: List[Dict[str, List[np.ndarray]]] = [
            {"k": [], "v": []} for _ in range(cfg.num_hidden_layers)
        ]

    def forward_token(self, token_id: int, pos: int = 0) -> np.ndarray:
        cfg = self.cfg
        res = self.res
        x = res["embed.weight"][int(token_id)].astype(np.float32)
        for layer in range(cfg.num_hidden_layers):
            p = "layers.%d." % layer
            h = _rmsnorm(x, res[p + "norm1.weight"])
            w = {
                "wq": res[p + "attn.wq"],
                "wk": res[p + "attn.wk"],
                "wv": res[p + "attn.wv"],
                "wo": res[p + "attn.wo"],
            }
            x = x + mqa_attention(h, w, self.caches[layer], cfg)
            h = _rmsnorm(x, res[p + "norm2.weight"])
            x = x + moe_forward(h, layer, int(token_id), res, self.source, cfg,
                                self.compute)
        x = _rmsnorm(x, res["norm_final.weight"])
        return (res["lm_head.weight"] @ x).astype(np.float32)


def prime(model: SyntheticModel, prompt_ids: List[int]) -> np.ndarray:
    last = None
    for token in prompt_ids:
        last = model.forward_token(token)
    return last


def decode_loop(model: SyntheticModel, last: np.ndarray, n_new: int) -> Tuple[List[int], np.ndarray]:
    tokens: List[int] = []
    logits: List[np.ndarray] = []
    for _ in range(n_new):
        nxt = int(np.argmax(last))
        tokens.append(nxt)
        logits.append(last.copy())
        last = model.forward_token(nxt)
    stacked = np.stack(logits) if logits else np.zeros((0, model.cfg.vocab_size), np.float32)
    return tokens, stacked


def generate(model: SyntheticModel, prompt_ids: List[int], n_new: int) -> Tuple[List[int], np.ndarray]:
    return decode_loop(model, prime(model, prompt_ids), n_new)
