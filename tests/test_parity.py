import numpy as np
import pytest

from sdq.config import ModelConfig
from sdq.forward.model import SyntheticModel, generate
from sdq.pager.pager import PagerSource
from sdq.store.packer import load_manifest, load_resident, pack_synthetic


def _cfg(dtype):
    return ModelConfig(
        hidden_size=16,
        moe_intermediate_size=16,
        num_hidden_layers=4,
        n_routed_experts=8,
        vocab_size=16,
        num_hash_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        num_experts_per_tok=6,
        expert_dtype=dtype,
    )


@pytest.mark.parametrize("dtype", ["fp32", "mxfp4"])
def test_paged_matches_oracle(tmp_path, dtype):
    cfg = _cfg(dtype)
    store = str(tmp_path / "store")
    pack_synthetic(cfg, store, seed=7)
    manifest = load_manifest(store)
    resident = load_resident(store, manifest)

    prompt = [1, 2, 3]
    n_new = 6

    small = PagerSource(store, cfg, n_slots=2)
    tok_small, log_small = generate(SyntheticModel(cfg, resident, small), prompt, n_new)

    oracle = PagerSource(store, cfg, n_slots=cfg.n_experts_total)
    tok_oracle, log_oracle = generate(SyntheticModel(cfg, resident, oracle), prompt, n_new)

    assert small.arena.evictions > 0            # pager really paged
    assert oracle.arena.evictions == 0          # oracle stayed resident
    assert tok_small == tok_oracle              # H1: greedy tokens agree
    np.testing.assert_allclose(log_small, log_oracle, rtol=0, atol=1e-5)
