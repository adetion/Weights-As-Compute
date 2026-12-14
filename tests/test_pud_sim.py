import numpy as np
import pytest

from sdq.config import ModelConfig
from sdq.forward.compute import NumpyCompute
from sdq.metrics import current_rss_bytes
from sdq.pud.sim import GemvRequest, SimConfig, expert_requests, simulate
from sdq.pud.stream import (StreamCompute, StreamParams, expert_stream_cost,
                            gemv_stream_cost)
from sdq.pager.hotset import HotSetTracker
from sdq.pager.pager import PagerSource
from sdq.store.codec import encode_expert
from sdq.store.packer import load_manifest, load_resident, pack_synthetic


def test_sim_single_request_matches_rtl_ref():
    r = simulate([GemvRequest("w2", 4096, 2048)])
    assert r["makespan_cycles"] == 640
    req = r["per_request"][0]
    assert (req["groups"], req["mac_steps"], req["cycles"]) == (16, 32, 640)
    assert r["units"] == 1 and r["banks_per_unit"] == 32
    assert r["utilization"] == 1.0


def test_sim_fcfs_and_parallel_units():
    reqs = [GemvRequest("a", 4096, 2048), GemvRequest("b", 4096, 2048)]
    one = simulate(reqs, SimConfig(units=1))
    assert one["makespan_cycles"] == 1280
    assert [r["start_cycle"] for r in one["per_request"]] == [0, 640]

    two = simulate(reqs, SimConfig(units=2))
    assert two["banks_per_unit"] == 16
    # Half the banks per engine doubles the groups, so each request is 1280.
    assert [r["cycles"] for r in two["per_request"]] == [1280, 1280]
    assert two["makespan_cycles"] == 1280
    assert [r["start_cycle"] for r in two["per_request"]] == [0, 0]

    with pytest.raises(ValueError):
        simulate(reqs, SimConfig(units=3))
    with pytest.raises(ValueError):
        simulate([GemvRequest("bad", 0, 256)])


def test_sim_aggregate_costs():
    r = simulate([GemvRequest("w", 64, 256)])
    assert r["interface_bytes"] == 768
    assert r["macs"] == 64 * 256
    assert r["energy_pj"] == 768 * 20.0
    assert r["requests"] == 1


def test_expert_requests_shapes():
    reqs = expert_requests(4096, 2048)
    assert [q.name for q in reqs] == ["w1", "w3", "w2"]
    assert [(q.rows, q.cols) for q in reqs] == [
        (2048, 4096), (2048, 4096), (4096, 2048)]


def test_stream_costs():
    p = StreamParams()
    c = gemv_stream_cost(p, 64, 256, activation_bytes=512, result_bytes=256)
    assert c["blob_bytes"] == 768 and c["macs"] == 64 * 256
    assert c["io_ns"] == pytest.approx(768 / 3.5)
    assert c["compute_ns"] == pytest.approx(64 * 256 / (4096 * 0.5))
    assert c["overlap_ns"] == pytest.approx(max(c["io_ns"], c["compute_ns"]))
    assert c["serial_ns"] == pytest.approx(c["io_ns"] + c["compute_ns"])
    assert c["energy_pj"] == pytest.approx(768 * 20.0)

    e = expert_stream_cost(p, 4096, 2048, 13369344)
    assert e["macs"] == 3 * 4096 * 2048
    assert e["blob_bytes"] == 13369344
    assert e["overlap_ns"] == pytest.approx(e["io_ns"])  # feed-bound here


def _tiny_cfg():
    return ModelConfig(hidden_size=16, moe_intermediate_size=16,
                       num_hidden_layers=2, n_routed_experts=16,
                       vocab_size=16, num_hash_layers=0,
                       expert_dtype="fp32")


def test_stream_compute_exact_and_accounted():
    cfg = _tiny_cfg()
    rng = np.random.RandomState(0)
    fields = {k: (rng.randn(*v) * 0.05).astype(np.float32)
              for k, v in cfg.expert_field_shapes().items()}
    blob = encode_expert(cfg, fields)
    x = rng.randn(cfg.hidden_size).astype(np.float32)

    compute = StreamCompute()
    out = compute.swiglu(cfg, blob, x)
    np.testing.assert_array_equal(out, NumpyCompute().swiglu(cfg, blob, x))

    s = compute.stats()
    assert s["calls"] == 1
    assert s["bytes_streamed"] == cfg.expert_blob_bytes()
    assert s["macs"] == cfg.expert_params()
    assert s["io_ns"] == pytest.approx(cfg.expert_blob_bytes() / 3.5)
    assert s["compute_ns"] == pytest.approx(
        cfg.expert_params() / (4096 * 0.5))

    with pytest.raises(ValueError):
        StreamCompute().swiglu(cfg, blob[:-1], x)


def test_hotset_tracker_ranking_and_rescale():
    t = HotSetTracker(decay=0.5, rescale_every=2)
    t.record((0, 1))
    t.record((0, 1))
    t.record((0, 2))
    assert t.top(1)[0][0] == (0, 1)
    assert t.size() == 2
    t.reset()
    assert t.size() == 0

    t2 = HotSetTracker(decay=0.5, rescale_every=2)
    t2.record((1, 0))
    t2.record((1, 1))  # triggers rescale at op 2
    assert t2.counts[(1, 0)] == pytest.approx(0.5)
    assert t2.counts[(1, 1)] == pytest.approx(0.5)


def test_hotset_wired_into_pager(tmp_path):
    cfg = _tiny_cfg()
    store = str(tmp_path / "store")
    pack_synthetic(cfg, store, seed=3)
    src = PagerSource(store, cfg, n_slots=8)
    src.get_expert(0, 3)
    src.get_expert(0, 3)
    src.get_expert(0, 4)
    src.prefetch(0, [5])  # prefetch is a prediction, not an access

    stats = src.stats()
    assert stats["hot_set_size"] == 2
    assert stats["hot_top"][0] == {"layer": 0, "expert": 3, "score": 2.0}
    src.close()


def test_current_rss_positive():
    assert current_rss_bytes() > 0
