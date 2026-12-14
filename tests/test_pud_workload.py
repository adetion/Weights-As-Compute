import numpy as np
import pytest

from sdq.pud.workload import (WorkloadParams, base_popularity, build_workload,
                              chains_for_token, layer_popularities,
                              poisson_waves, sample_routes, token_chains,
                              verify_manifest)


def test_default_inventory_matches_prereg():
    w = build_workload(WorkloadParams(batch=1))
    assert w["chains_per_token"] == 301
    assert w["gemvs_per_token"] == 903
    assert w["total_chains"] == 301
    assert w["total_gemvs"] == 903
    assert len(w["routes"]) == 1
    assert len(w["routes"][0]) == 43


def test_routing_is_deterministic():
    a = build_workload(WorkloadParams(batch=4, seed=7))
    b = build_workload(WorkloadParams(batch=4, seed=7))
    assert a["manifest_sha256"] == b["manifest_sha256"]
    assert a["routes"] == b["routes"]


def test_different_seeds_change_routes():
    a = build_workload(WorkloadParams(batch=2, seed=0))
    b = build_workload(WorkloadParams(batch=2, seed=1))
    assert a["manifest_sha256"] != b["manifest_sha256"]


def test_manifest_detects_tampering():
    w = build_workload(WorkloadParams(batch=2))
    assert verify_manifest(w)
    w["routes"][0][0]["routed"][0] = 255
    assert not verify_manifest(w)


def test_topk_distinct_without_replacement_and_shared_present():
    w = build_workload(WorkloadParams(batch=8, seed=3))
    for token in w["routes"]:
        for layer in token:
            routed = layer["routed"]
            assert len(routed) == 6
            assert len(set(routed)) == 6
            assert all(0 <= e < 256 for e in routed)
            assert layer["shared"] == 256


def test_popularity_is_normalized():
    p = WorkloadParams(seed=5)
    base = base_popularity(p)
    assert base.shape == (256,)
    assert np.isclose(base.sum(), 1.0)
    assert (base > 0).all()


def test_sigma_zero_is_uniform_popularity():
    p = WorkloadParams(sigma=0.0)
    base = base_popularity(p)
    assert np.allclose(base, 1.0 / 256.0)


def test_rho_zero_makes_every_layer_equal_to_base():
    p = WorkloadParams(rho=0.0, layers=4)
    layers = layer_popularities(p)
    base = base_popularity(p)
    for lp in layers:
        assert np.allclose(lp, base)


def test_rho_one_freezes_the_first_layer():
    p = WorkloadParams(rho=1.0, layers=4)
    layers = layer_popularities(p)
    for lp in layers[1:]:
        assert np.allclose(lp, layers[0])


def test_chains_for_token_has_expected_shapes():
    w = build_workload(WorkloadParams(batch=1))
    cs = chains_for_token(w, 0)
    assert len(cs) == 301
    assert {c.shared for c in cs} == {False, True}
    for c in cs:
        assert [r.name[-2:] for r in c.requests] == ["w1", "w3", "w2"]
        assert (c.requests[0].rows, c.requests[0].cols) == (2048, 4096)
        assert (c.requests[2].rows, c.requests[2].cols) == (4096, 2048)


def test_token_chains_count_matches_batch():
    w = build_workload(WorkloadParams(batch=3))
    toks = token_chains(w)
    assert len(toks) == 3
    assert all(len(t) == 301 for t in toks)


def test_poisson_arrivals_are_deterministic_and_sensitivity_only():
    a = poisson_waves(16, seed=2)
    b = poisson_waves(16, seed=2)
    assert a == b
    assert len(a) == 16
    assert all(x >= 0 for x in a)
    with pytest.raises(ValueError):
        poisson_waves(0, seed=0)


def test_invalid_parameters_rejected():
    with pytest.raises(ValueError):
        WorkloadParams(topk=300).validate()
    with pytest.raises(ValueError):
        WorkloadParams(rho=1.5).validate()
    with pytest.raises(ValueError):
        WorkloadParams(sigma=-1.0).validate()
