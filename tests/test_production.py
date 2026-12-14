import glob
import hashlib
import json
import os
import random
import sys
import threading

import numpy as np
import pytest

from sdq.config import ModelConfig
from sdq.pager.io_worker import StoreIO, aligned_window
from sdq.pager.pager import PagerSource
from sdq.pager.verify import Verifier
from sdq.store.audit import audit_store
from sdq.store.packer import load_manifest, load_resident, pack_synthetic


def make_store(tmp_path, dtype="fp32"):
    cfg = ModelConfig(
        hidden_size=16,
        moe_intermediate_size=16,
        num_hidden_layers=2,
        n_routed_experts=8,
        vocab_size=16,
        num_hash_layers=0,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        expert_dtype=dtype,
    )
    store = str(tmp_path / "store")
    pack_synthetic(cfg, store, seed=3)
    return cfg, store


def test_aligned_window_math():
    assert aligned_window(0, 10, 4096) == (0, 4096, 0)
    assert aligned_window(100, 50, 4096) == (0, 4096, 100)
    assert aligned_window(4095, 2, 4096) == (0, 8192, 4095)
    assert aligned_window(4096, 4096, 4096) == (4096, 4096, 0)
    with pytest.raises(ValueError):
        aligned_window(0, 0)
    with pytest.raises(ValueError):
        aligned_window(0, 1, 0)


def test_direct_and_buffered_bytes_match(tmp_path):
    cfg, store = make_store(tmp_path)
    manifest = load_manifest(store)
    entry = manifest["experts"][0]
    path = os.path.join(store, "experts.bin")
    buffered = StoreIO(path, direct=False)
    direct = StoreIO(path, direct=True)
    try:
        want = buffered.read_at(entry["offset"], entry["nbytes"])
        got = direct.read_at(entry["offset"], entry["nbytes"])
        mid = direct.read_at(entry["offset"] + 5, 7)
        mid_ref = buffered.read_at(entry["offset"] + 5, 7)
    finally:
        buffered.close()
        direct.close()
    assert got == want
    assert hashlib.sha256(got).hexdigest() == entry["sha256"]
    assert mid == mid_ref
    stats = direct.stats()
    assert stats["direct_requested"] is True
    assert stats["mode"] in ("o_direct", "nocache", "buffered")
    if stats["mode"] == "o_direct":
        assert stats["device_bytes_read"] >= entry["nbytes"]
    if sys.platform == "darwin":
        assert stats["mode"] == "nocache", stats


def test_pager_reports_io_mode(tmp_path):
    cfg, store = make_store(tmp_path)
    src = PagerSource(store, cfg, n_slots=4, direct=True)
    try:
        src.get_expert(0, 0)
        io = src.stats()["io"]
        assert io["direct_requested"] is True
        assert io["mode"] in ("o_direct", "nocache", "buffered")
    finally:
        src.close()


def test_truncated_store_raises_on_read(tmp_path):
    cfg, store = make_store(tmp_path)
    manifest = load_manifest(store)
    last = max(manifest["experts"], key=lambda e: e["offset"])
    path = os.path.join(store, "experts.bin")
    size = os.path.getsize(path)
    with open(path, "r+b") as fh:
        fh.truncate(size - 1)
    src = PagerSource(store, cfg, n_slots=4)
    try:
        with pytest.raises(IOError):
            src.acquire(int(last["layer"]), int(last["expert"]))
    finally:
        src.close()


def test_audit_clean_store(tmp_path):
    cfg, store = make_store(tmp_path)
    result = audit_store(store, sha_mode="all")
    assert result["ok"], result["errors"]
    assert result["sha_checked"]["experts"] == result["experts"]
    assert result["sha_checked"]["resident"] == result["resident"]


def test_audit_detects_corruption(tmp_path):
    cfg, store = make_store(tmp_path)
    manifest = load_manifest(store)
    entry = manifest["experts"][0]
    path = os.path.join(store, "experts.bin")
    with open(path, "r+b") as fh:
        fh.seek(entry["offset"])
        byte = fh.read(1)
        fh.seek(entry["offset"])
        fh.write(bytes([byte[0] ^ 0xFF]))
    result = audit_store(store, sha_mode="all")
    assert not result["ok"]
    assert any("sha256 mismatch" in e for e in result["errors"])


def test_audit_detects_truncation(tmp_path):
    cfg, store = make_store(tmp_path)
    path = os.path.join(store, "experts.bin")
    size = os.path.getsize(path)
    with open(path, "r+b") as fh:
        fh.truncate(size - 10)
    result = audit_store(store, sha_mode="none")
    assert not result["ok"]
    assert any("past end" in e for e in result["errors"])


def test_audit_detects_duplicates_and_bad_offsets(tmp_path):
    cfg, store = make_store(tmp_path)
    manifest = load_manifest(store)
    manifest["experts"].append(dict(manifest["experts"][0]))
    manifest["experts"][1]["offset"] = 10 ** 9
    with open(os.path.join(store, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh)
    result = audit_store(store, sha_mode="none")
    assert not result["ok"]
    assert any("duplicate expert" in e for e in result["errors"])
    assert any("past end" in e for e in result["errors"])


def test_concurrent_acquire_release_with_verifier(tmp_path):
    cfg, store = make_store(tmp_path)
    src = PagerSource(store, cfg, n_slots=8)
    verifier = Verifier(src.arena, src.io, src.index, interval=0.01)
    verifier.start()
    failures = []

    def worker(seed):
        rng = random.Random(seed)
        try:
            for _ in range(40):
                layer = rng.randrange(cfg.num_hidden_layers)
                expert = rng.randrange(cfg.n_routed_experts)
                with src.acquire(layer, expert) as lease:
                    assert len(lease.data) == cfg.expert_blob_bytes()
                    assert hashlib.sha256(lease.data).hexdigest() == lease.sha256
        except Exception as exc:  # surfaced below
            failures.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    verifier.stop()
    try:
        assert not any(t.is_alive() for t in threads)
        assert not failures, failures
        with src.arena.lock:
            assert all(slot.pin == 0 for slot in src.arena.slots)
            keys = [slot.key for slot in src.arena.slots if slot.key is not None]
            assert len(keys) == len(set(keys))
            assert len(keys) <= src.arena.n_slots
        assert verifier.detections == 0
    finally:
        src.close()


def _backing_buffer(arr):
    base = arr.base
    while isinstance(base, np.ndarray):
        base = base.base
    return getattr(base, "obj", base)


def test_resident_is_zero_copy_and_writable(tmp_path):
    cfg, store = make_store(tmp_path)
    manifest = load_manifest(store)
    resident = load_resident(store, manifest)
    names = sorted(resident)
    a, b = resident[names[0]], resident[names[1]]
    assert a.base is not None and b.base is not None
    assert _backing_buffer(a) is _backing_buffer(b)  # one shared mapping
    assert a.flags.writeable

    path = os.path.join(store, "resident.bin")
    raw = open(path, "rb").read()
    entries = {e["name"]: e for e in manifest["resident"]}
    for name in names[:3]:
        ent = entries[name]
        blob = raw[ent["offset"]:ent["offset"] + ent["nbytes"]]
        assert resident[name].tobytes() == blob

    before = hashlib.sha256(raw).hexdigest()
    a.reshape(-1)[0] = a.reshape(-1)[0] + 1.0
    assert hashlib.sha256(open(path, "rb").read()).hexdigest() == before


def test_pack_leaves_no_manifest_tmp(tmp_path):
    cfg, store = make_store(tmp_path)
    assert not glob.glob(os.path.join(store, "manifest.json.tmp*"))
    with open(os.path.join(store, "manifest.json"), "r", encoding="utf-8") as fh:
        assert json.load(fh)["version"] == 1
