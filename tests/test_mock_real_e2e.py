import numpy as np

from sdq.backends.hf_v4flash import pack_hf
from sdq.backends.mock_hf import write_mock_hf
from sdq.config import ModelConfig
from sdq.forward.compute import KernelCompute, NumpyCompute
from sdq.forward.model import SyntheticModel, generate
from sdq.pager.pager import PagerSource
from sdq.store.packer import load_manifest, load_resident


def e2e_cfg():
    return ModelConfig(
        hidden_size=32,
        moe_intermediate_size=32,
        num_hidden_layers=3,
        n_routed_experts=8,
        vocab_size=16,
        num_hash_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        expert_dtype="mxfp4",
        resident_dtype="fp32",
    )


def make_store(tmp_path):
    cfg = e2e_cfg()
    write_mock_hf(str(tmp_path / "hf"), cfg, seed=13, n_shards=3)
    pack_hf(cfg, str(tmp_path / "hf"), str(tmp_path / "store"))
    manifest = load_manifest(str(tmp_path / "store"))
    return cfg, str(tmp_path / "store"), load_resident(str(tmp_path / "store"), manifest)


def run(store, cfg, resident, n_slots, compute, n_new=6):
    source = PagerSource(store, cfg, n_slots=n_slots)
    model = SyntheticModel(cfg, resident, source, compute)
    tokens, logits = generate(model, [1, 2, 3], n_new)
    return source, tokens, logits


def test_paged_kernel_matches_oracle(tmp_path, kernel_lib):
    cfg, store, resident = make_store(tmp_path)
    small, tok_small, log_small = run(store, cfg, resident, 2, KernelCompute())
    oracle, tok_oracle, log_oracle = run(store, cfg, resident,
                                         cfg.n_experts_total, KernelCompute())
    assert small.arena.evictions > 0
    assert oracle.arena.evictions == 0
    assert tok_small == tok_oracle
    np.testing.assert_array_equal(log_small, log_oracle)


def test_kernel_matches_numpy_tokens(tmp_path, kernel_lib):
    cfg, store, resident = make_store(tmp_path)
    kernel = KernelCompute()
    np_source, tok_k, log_k = run(store, cfg, resident, 2, kernel)
    _, tok_n, log_n = run(store, cfg, resident, 2, NumpyCompute())
    assert kernel.used_kernel > 0 and kernel.used_fallback == 0
    assert tok_k == tok_n
    np.testing.assert_allclose(log_k, log_n, rtol=0, atol=1e-5)
