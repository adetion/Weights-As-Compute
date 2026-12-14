"""Host-side tests for the PUD driver/store/compute seams.

No hardware and no emulated device: these assert the honest failure path
(DeviceNotPresent), the handle arithmetic, and that blob input is rejected.
"""
from __future__ import annotations

import pytest

from sdq.pud.hwconfig import load_hw_config
from sdq.pud.device_compute import BlobNotAccepted, PudDeviceCompute
from sdq.pud.driver import DeviceNotPresent, PudDriver, find_device
from sdq.pud.source import PudWeightStore


def test_find_device_missing(tmp_path):
    assert find_device(str(tmp_path / "nope")) is None


def test_driver_raises_without_device(tmp_path):
    with pytest.raises(DeviceNotPresent):
        PudDriver(device=str(tmp_path / "missing_node"))


def test_driver_default_raises_when_no_candidates(monkeypatch):
    monkeypatch.setattr("sdq.pud.driver._CANDIDATE_NODES", ())
    with pytest.raises(DeviceNotPresent):
        PudDriver()


def test_handle_arithmetic_matches_config():
    cfg = load_hw_config()
    wh = cfg["weight_handle"]
    tb, eb, lb = int(wh["tile_bits"]), int(wh["expert_bits"]), int(wh["layer_bits"])
    store = PudWeightStore(driver=None, hw_config=cfg)

    assert store.handle(0, 0, 0) == 0
    assert store.handle(0, 0, 1) == 1
    assert store.handle(0, 1, 0) == (1 << tb)
    assert store.handle(1, 0, 0) == (1 << (tb + eb))
    assert store.handle(1, 7, 2) == (1 << (tb + eb)) | (7 << tb) | 2

    with pytest.raises(ValueError):
        store.handle(1 << lb, 0, 0)
    with pytest.raises(ValueError):
        store.handle(0, 1 << eb, 0)
    with pytest.raises(ValueError):
        store.handle(0, 0, 1 << tb)


def test_upload_rejects_uneven_blob():
    cfg = load_hw_config()
    store = PudWeightStore(driver=None, hw_config=cfg)
    with pytest.raises(ValueError):
        store.upload(0, 0, bytes(100))  # not divisible into 3 tiles


def test_gemv_expert_requires_resident_weights():
    cfg = load_hw_config()
    store = PudWeightStore(driver=None, hw_config=cfg)
    compute = PudDeviceCompute(driver=None, store=store, hw_config=cfg)
    with pytest.raises(KeyError):
        compute.gemv_expert(0, 0, 0, bytes(8), rows=2, cols=4)


def test_swiglu_rejects_blob():
    cfg = load_hw_config()
    store = PudWeightStore(driver=None, hw_config=cfg)
    compute = PudDeviceCompute(driver=None, store=store, hw_config=cfg)
    with pytest.raises(BlobNotAccepted):
        compute.swiglu(cfg=None, blob=b"\x00", x=None)


def test_activation_length_checked():
    cfg = load_hw_config()
    store = PudWeightStore(driver=None, hw_config=cfg)
    compute = PudDeviceCompute(driver=None, store=store, hw_config=cfg)
    # cols=4, act_w=16 -> 8 bytes required; driver=None would raise on write,
    # so the length check must fire first.
    with pytest.raises(ValueError):
        compute.gemv(handle=0, act_bytes=b"\x00" * 7, rows=2, cols=4)


def test_cli_pud_kernel_exits_clearly(monkeypatch):
    monkeypatch.setattr("sdq.pud.driver._CANDIDATE_NODES", ())
    from sdq.cli import main
    with pytest.raises(SystemExit) as ei:
        main(["run", "--kernel", "pud"])
    assert "PUD" in str(ei.value)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__]))
