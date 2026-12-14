import numpy as np
import pytest

from sdq.config import ModelConfig
from sdq.forward.compute import NumpyCompute
from sdq.forward.model import SyntheticModel
from sdq.pud.compute import ANALOG, EXACT, PudModelCompute
from sdq.pud.model import PudParams, expert_cost, gemv_cost, projection
from sdq.pud.rtl_ref import request_cycles
from sdq.pager.pager import PagerSource
from sdq.store.codec import encode_expert
from sdq.store.packer import load_manifest, load_resident, pack_synthetic


def _tiny_cfg():
    return ModelConfig(
        hidden_size=16,
        moe_intermediate_size=16,
        num_hidden_layers=2,
        n_routed_experts=16,
        vocab_size=16,
        num_hash_layers=0,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        expert_dtype="fp32",
    )


def _blob(cfg, seed=0):
    rng = np.random.RandomState(seed)
    fields = {k: (rng.randn(*v) * 0.05).astype(np.float32)
              for k, v in cfg.expert_field_shapes().items()}
    return encode_expert(cfg, fields)


def test_gemv_cost_arithmetic():
    p = PudParams()
    c = gemv_cost(p, 64, 256)
    assert (c.mac_steps, c.groups) == (4, 1)
    assert c.latency_ns == 94.0
    assert c.cycles == 151
    assert c.interface_bytes == 768
    assert c.macs == 64 * 256
    assert c.energy_pj == 768 * 20.0


def test_expert_cost_and_v4_projection():
    p = PudParams()
    per = expert_cost(p, 4096, 2048)
    assert per["per_gemv"]["w1"]["rows"] == 2048
    assert per["per_gemv"]["w1"]["cols"] == 4096
    assert per["total"]["interface_bytes"] == 53248

    cfg = ModelConfig(hidden_size=4096, moe_intermediate_size=2048,
                      num_hidden_layers=43, n_routed_experts=256,
                      num_experts_per_tok=6, expert_dtype="mxfp4")
    proj = projection(cfg, p, tokens=1)
    assert proj["routed_experts"] == 258
    assert proj["modeled_interface_bytes"] == 53248 * 258
    assert proj["interface_saving_x"] > 200
    assert proj["numerics"] == "exact_reference"

    noisy = projection(cfg, p.replaced(noise_sigma_rel=0.01), tokens=1)
    assert noisy["numerics"] == "analog_error_model"


def test_rtl_reference_matches_controller_expectations():
    assert request_cycles(64, 256) == {
        "groups": 1, "mac_steps": 4, "per_group": 12, "cycles": 12}
    rc = request_cycles(4096, 2048)
    assert rc["groups"] == 16 and rc["mac_steps"] == 32 and rc["cycles"] == 640
    with pytest.raises(ValueError):
        request_cycles(0, 256)


def test_pud_model_compute_exact_matches_numpy():
    cfg = _tiny_cfg()
    blob = _blob(cfg)
    x = np.random.RandomState(5).randn(cfg.hidden_size).astype(np.float32)
    np.testing.assert_array_equal(
        PudModelCompute().swiglu(cfg, blob, x), NumpyCompute().swiglu(cfg, blob, x))


def test_pud_model_compute_cost_identity(tmp_path):
    cfg = _tiny_cfg()
    store = str(tmp_path / "store")
    pack_synthetic(cfg, store, seed=7)
    resident = load_resident(store, load_manifest(store))
    source = PagerSource(store, cfg, n_slots=8)
    compute = PudModelCompute()
    model = SyntheticModel(cfg, resident, source, compute)

    n_tokens = 3
    for token in range(n_tokens):
        model.forward_token(token)
    source.close()

    stats = compute.stats()
    per_expert = compute.expert_interface_bytes(cfg)
    expected = n_tokens * cfg.num_hidden_layers * cfg.num_experts_per_tok
    assert stats["calls"] == expected
    assert stats["gemv_calls"] == 3 * expected
    assert stats["interface_bytes"] == expected * per_expert
    assert stats["macs"] == expected * cfg.expert_params()
    assert stats["numerics"] == EXACT

    per = expert_cost(compute.params, cfg.hidden_size,
                      cfg.moe_intermediate_size)["total"]
    assert stats["latency_ns"] == pytest.approx(expected * per["latency_ns"])
    assert stats["energy_pj"] == pytest.approx(expected * per["energy_pj"])


def test_pud_model_compute_analog_modes_are_finite_and_seeded():
    cfg = _tiny_cfg()
    blob = _blob(cfg)
    x = np.random.RandomState(11).randn(cfg.hidden_size).astype(np.float32)
    base = PudModelCompute().swiglu(cfg, blob, x)

    noisy_params = PudParams(noise_sigma_rel=0.01, seed=123)
    a = PudModelCompute(noisy_params).swiglu(cfg, blob, x)
    b = PudModelCompute(noisy_params).swiglu(cfg, blob, x)
    assert np.all(np.isfinite(a))
    assert not np.array_equal(a, base)
    np.testing.assert_array_equal(a, b)

    quant = PudModelCompute(PudParams(adc_bits=8)).swiglu(cfg, blob, x)
    assert np.all(np.isfinite(quant))
    assert not np.array_equal(quant, base)
    assert PudModelCompute(PudParams(adc_bits=8)).stats()["numerics"] == ANALOG


def test_pud_params_validation():
    with pytest.raises(ValueError):
        PudParams(banks=0).validate()
    with pytest.raises(ValueError):
        PudParams(adc_bits=33).validate()
    with pytest.raises(ValueError):
        PudModelCompute(PudParams(adc_bits=0))
    assert PudParams.from_dict({"banks": 16, "bogus": 1}).banks == 16
