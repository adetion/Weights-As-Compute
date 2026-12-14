import json
import os

import numpy as np
import pytest

from sdq.config import ModelConfig
from sdq.pager.pager import IntegrityError, PagerSource
from sdq.pager.verify import Verifier
from sdq.store.packer import pack_synthetic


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


def test_eviction_and_hits(tmp_path):
    cfg, store = make_store(tmp_path)
    src = PagerSource(store, cfg, n_slots=2)
    src.get_expert(0, 0)
    src.get_expert(0, 1)
    src.get_expert(0, 2)
    assert src.arena.evictions >= 1
    src.get_expert(0, 2)  # still resident -> hit
    stats = src.stats()
    assert stats["misses"] == 3
    assert stats["hits"] == 1
    assert stats["bytes_read"] == 3 * cfg.expert_blob_bytes()


def test_pinned_slot_not_evicted(tmp_path):
    cfg, store = make_store(tmp_path)
    src = PagerSource(store, cfg, n_slots=1)
    src.get_expert(0, 0)
    slot = src.arena.get((0, 0))
    src.arena.pin(slot)
    with pytest.raises(RuntimeError):
        src.get_expert(0, 1)
    src.arena.unpin(slot)
    src.get_expert(0, 1)
    assert src.arena.evictions >= 1


def test_verifier_detects_and_reloads(tmp_path):
    cfg, store = make_store(tmp_path)
    src = PagerSource(store, cfg, n_slots=4)
    src.get_expert(0, 0)
    slot = src.arena.get((0, 0))
    original = slot.data
    corrupted = bytearray(original)
    corrupted[0] ^= 0xFF
    slot.data = bytes(corrupted)

    verifier = Verifier(src.arena, src.io, src.index, interval=1.0)
    verifier.sweep_once()

    assert verifier.detections == 1
    assert verifier.reloads == 1
    assert slot.data == original


def test_integrity_error_on_corrupt_store(tmp_path):
    cfg, store = make_store(tmp_path)
    with open(os.path.join(store, "manifest.json"), "r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    entry = [e for e in manifest["experts"] if e["layer"] == 0 and e["expert"] == 5][0]
    path = os.path.join(store, "experts.bin")
    with open(path, "r+b") as fh:
        fh.seek(entry["offset"])
        byte = fh.read(1)
        fh.seek(entry["offset"])
        fh.write(bytes([byte[0] ^ 0xFF]))

    src = PagerSource(store, cfg, n_slots=4)
    with pytest.raises(IntegrityError):
        src.get_expert(0, 5)
