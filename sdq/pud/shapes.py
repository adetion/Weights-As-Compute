"""Expert topology for MoE interface-traffic arithmetic.

A routed expert is three GEMVs: w1(inter, hidden), w3(inter, hidden), and
w2(hidden, inter). Every layer has `topk` routed experts plus `shared` shared
experts. All counters here are pure arithmetic and carry no measurement claim.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from ..config import ModelConfig


@dataclass(frozen=True)
class ExpertTopology:
    hidden: int
    inter: int
    layers: int
    topk: int
    shared: int = 1
    bytes_in: int = 2      # activation element (bf16)
    bytes_out: int = 4     # result element (fp32-width)

    @classmethod
    def from_config(cls, cfg: ModelConfig, bytes_in: int = 2,
                    bytes_out: int = 4) -> "ExpertTopology":
        topo = cls(hidden=int(cfg.hidden_size),
                   inter=int(cfg.moe_intermediate_size),
                   layers=int(cfg.num_hidden_layers),
                   topk=int(cfg.num_experts_per_tok),
                   shared=int(cfg.n_shared_experts),
                   bytes_in=int(bytes_in), bytes_out=int(bytes_out))
        topo.validate()
        return topo

    def validate(self) -> None:
        for name in ("hidden", "inter", "layers", "bytes_in", "bytes_out"):
            if int(getattr(self, name)) <= 0:
                raise ValueError("%s must be positive" % name)
        if self.topk < 0 or self.shared < 0:
            raise ValueError("topk/shared must be >= 0")
        if self.topk + self.shared < 1:
            raise ValueError("each layer needs at least one expert")

    @property
    def per_layer(self) -> int:
        return self.topk + self.shared

    @property
    def routed_chains(self) -> int:
        return self.layers * self.topk

    @property
    def shared_chains(self) -> int:
        return self.layers * self.shared

    @property
    def total_chains(self) -> int:
        return self.layers * self.per_layer

    @property
    def gemvs(self) -> List[Tuple[str, int, int]]:
        """(name, rows, cols) for one expert."""
        return [("w1", self.inter, self.hidden),
                ("w3", self.inter, self.hidden),
                ("w2", self.hidden, self.inter)]


__all__ = ["ExpertTopology"]
