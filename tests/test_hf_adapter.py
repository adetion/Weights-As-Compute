import types

import numpy as np
import pytest

from sdq.backends.hf_forward import AdapterError, describe, install_paged_mlp
from sdq.config import ModelConfig
from sdq.forward.compute import NumpyCompute
from sdq.forward.moe import moe_forward
from sdq.pager.pager import PagerSource
from sdq.store.packer import load_manifest, load_resident, pack_synthetic


class _MLP:
    def __init__(self, n_experts):
        self.gate = object()
        self.router = object()
        self.experts = [object() for _ in range(n_experts)]

    def forward(self, hidden_states):
        raise AssertionError("original forward must be replaced")


def make_model(cfg):
    layers = [types.SimpleNamespace(mlp=_MLP(cfg.n_routed_experts))
              for _ in range(cfg.num_hidden_layers)]
    return types.SimpleNamespace(model=types.SimpleNamespace(layers=layers))


def make_fixture(tmp_path):
    cfg = ModelConfig(
        hidden_size=16,
        moe_intermediate_size=16,
        num_hidden_layers=2,
        n_routed_experts=8,
        vocab_size=16,
        num_hash_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
    )
    store = str(tmp_path / "store")
    pack_synthetic(cfg, store, seed=3)
    resident = load_resident(store, load_manifest(store))
    return cfg, store, resident


def test_describe_and_refuse_unverified(tmp_path):
    cfg, store, resident = make_fixture(tmp_path)
    model = make_model(cfg)
    report = describe(model)
    assert report["n_layers"] == cfg.num_hidden_layers
    assert report["layers"][0]["has_gate"] and report["layers"][0]["has_experts"]

    source = PagerSource(store, cfg, n_slots=4)
    with pytest.raises(AdapterError):
        install_paged_mlp(model, cfg, source, resident)


def test_layer_count_mismatch(tmp_path):
    cfg, store, resident = make_fixture(tmp_path)
    model = make_model(cfg)
    model.model.layers = model.model.layers[:1]
    source = PagerSource(store, cfg, n_slots=4)
    with pytest.raises(AdapterError):
        install_paged_mlp(model, cfg, source, resident, accept_unverified=True)


def test_patched_forward_matches_moe_forward(tmp_path):
    cfg, store, resident = make_fixture(tmp_path)
    model = make_model(cfg)
    source = PagerSource(store, cfg, n_slots=4)
    compute = NumpyCompute()
    patched = install_paged_mlp(model, cfg, source, resident, compute=compute,
                                accept_unverified=True)
    assert patched == list(range(cfg.num_hidden_layers))

    h = np.random.RandomState(1).standard_normal(cfg.hidden_size).astype(np.float32)

    # Hash-routed layer needs token ids.
    with pytest.raises(AdapterError):
        model.model.layers[0].mlp.forward(h)

    model._sdq_token_ids = [3]
    got0 = model.model.layers[0].mlp.forward(h)
    ref0 = moe_forward(h, 0, 3, resident, source, cfg, compute)
    np.testing.assert_array_equal(got0, ref0)

    got1 = model.model.layers[1].mlp.forward(h)
    ref1 = moe_forward(h, 1, -1, resident, source, cfg, compute)
    np.testing.assert_array_equal(got1, ref1)

    # Multi-token prefill: each row routed independently.
    hs = np.stack([h, h * 0.5])
    got = model.model.layers[0].mlp.forward(hs, token_ids=[3, 4])
    assert got.shape == hs.shape
    np.testing.assert_array_equal(
        got[0], moe_forward(h, 0, 3, resident, source, cfg, compute))
    np.testing.assert_array_equal(
        got[1], moe_forward(h * 0.5, 0, 4, resident, source, cfg, compute))
