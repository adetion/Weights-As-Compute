from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from typing import Dict, Tuple


EXPERT_ORDER: Tuple[str, ...] = ("w1", "w3", "w2")


@dataclass
class ModelConfig:
    """Structural config shared by the synthetic and real backends.

    Defaults describe the tiny synthetic model. The real DeepSeek-V4-Flash
    values live in configs/v4flash.json and must be reconciled against the
    downloaded config.json at M1.
    """

    name: str = "synthetic_tiny"
    attn_kind: str = "synthetic_mqa"
    hidden_size: int = 32
    num_hidden_layers: int = 43
    n_routed_experts: int = 256
    n_shared_experts: int = 1
    num_experts_per_tok: int = 6
    moe_intermediate_size: int = 32
    vocab_size: int = 64
    num_hash_layers: int = 3
    scoring_func: str = "sqrtsoftplus"
    topk_method: str = "noaux_tc"
    norm_topk_prob: bool = True
    routed_scaling_factor: float = 1.5
    num_attention_heads: int = 2
    num_key_value_heads: int = 1
    head_dim: int = 16
    sliding_window: int = 128
    rope_theta: float = 10000.0
    expert_dtype: str = "fp32"  # fp32 | mxfp4
    resident_dtype: str = "fp32"

    def expert_field_shapes(self) -> Dict[str, Tuple[int, int]]:
        h = self.hidden_size
        i = self.moe_intermediate_size
        return {"w1": (i, h), "w3": (i, h), "w2": (h, i)}

    def expert_params(self) -> int:
        return sum(r * c for r, c in self.expert_field_shapes().values())

    def expert_blob_bytes(self) -> int:
        n = self.expert_params()
        if self.expert_dtype == "fp32":
            return n * 4
        if self.expert_dtype == "bf16":
            return n * 2
        if self.expert_dtype == "mxfp4":
            if n % 32 != 0:
                raise ValueError("mxfp4 requires params divisible by group size 32")
            return n // 2 + n // 32
        raise ValueError("unknown expert_dtype: %r" % (self.expert_dtype,))

    @property
    def n_experts_total(self) -> int:
        return self.num_hidden_layers * self.n_routed_experts

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        allowed = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in allowed})

    @classmethod
    def from_json(cls, path: str) -> "ModelConfig":
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))

    def save_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2, sort_keys=True)
            fh.write("\n")
