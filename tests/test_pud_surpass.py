"""End-to-end check of the surpass experiment JSON contract and verdict."""
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from sdq.config import ModelConfig

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "experiments_surpass.py"


def _tiny_config(tmp_path) -> str:
    cfg = ModelConfig(name="surpass_tiny", hidden_size=64,
                      moe_intermediate_size=32, num_hidden_layers=2,
                      n_routed_experts=8, num_experts_per_tok=2,
                      n_shared_experts=1, expert_dtype="mxfp4")
    path = tmp_path / "tiny.json"
    cfg.save_json(str(path))
    return str(path)


def _run(tmp_path, out_name="surpass.json") -> dict:
    out = tmp_path / out_name
    subprocess.run(
        [sys.executable, str(SCRIPT), "--config", _tiny_config(tmp_path),
         "--hw", str(ROOT / "configs" / "pud_hw.json"),
         "--link-gbps", "1.6,12.8", "--units", "2", "--seed", "4",
         "--out", str(out)],
        cwd=str(ROOT), check=True, capture_output=True, text=True)
    text = out.read_text(encoding="utf-8")
    return json.loads(text, parse_constant=lambda c: pytest.fail(
        "non-finite JSON constant: %s" % c))


def test_surpass_schema_and_verdict(tmp_path):
    r = _run(tmp_path)
    assert r["schema"] == "pud_surpass/v1"
    assert r["model_only"] is True
    assert r["verdict"] in ("model_level_exceed", "negative")
    assert set(r["hypotheses"]) == {"S1", "S2", "S3", "S4"}
    for key in ("S1", "S2", "S3"):
        assert isinstance(r["hypotheses"][key]["passed"], bool)
    assert r["hypotheses"]["S4"]["required_for_verdict"] is False
    assert r["topology"]["total_chains"] == 2 * (2 + 1)
    assert r["traffic"]["page_style"]["total_bytes"] == (
        r["traffic"]["page_style"]["per_expert_bytes"]
        * r["topology"]["total_chains"])


def test_verdict_follows_thresholds(tmp_path):
    r = _run(tmp_path)
    h = r["hypotheses"]
    core = h["S1"]["passed"] and h["S2"]["passed"] and h["S3"]["passed"]
    assert r["verdict"] == ("model_level_exceed" if core else "negative")
    assert h["S1"]["layer_fused_fraction"] <= h["S1"]["expert_fused_fraction"]
    assert h["S3"]["bytes_per_element"] == pytest.approx(0.53125)
    assert h["S3"]["host_weight_bytes"] == 0


def test_all_numbers_finite_and_positive(tmp_path):
    r = _run(tmp_path)
    assert r["latency"]["compute_ns"] > 0
    assert len(r["latency"]["bands"]) == 2
    for band in r["latency"]["bands"]:
        for variant in band["variants"].values():
            for key in ("io_ns", "compute_ns", "digital_ns", "serial_ns",
                        "overlapped_ns"):
                assert math.isfinite(variant[key]) and variant[key] >= 0
    assert r["schedule"]["macs_equal"] is True
    assert r["schedule"]["expert_fcfs"]["macs"] == \
        r["schedule"]["dependency_aware"]["macs"]


def test_run_is_reproducible(tmp_path):
    a = _run(tmp_path, "a.json")
    b = _run(tmp_path, "b.json")
    assert a == b
