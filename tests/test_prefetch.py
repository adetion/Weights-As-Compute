from sdq.config import ModelConfig
from sdq.pager.pager import PagerSource
from sdq.pager.verify import Verifier
from sdq.store.packer import pack_synthetic


def make_store(tmp_path, dtype="fp32", n_experts=16):
    cfg = ModelConfig(
        hidden_size=16,
        moe_intermediate_size=16,
        num_hidden_layers=2,
        n_routed_experts=n_experts,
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


def test_prefetch_fills_and_then_hits(tmp_path):
    cfg, store = make_store(tmp_path)
    src = PagerSource(store, cfg, n_slots=8)
    blob = cfg.expert_blob_bytes()
    assert src.prefetch(0, [0, 1, 2, 3]) == 4
    assert src.io.bytes_read == 4 * blob
    assert src.prefetch(0, [0, 1]) == 0  # already resident

    src.acquire(0, 2).release()
    stats = src.stats()
    assert stats["prefetches"] == 4
    assert stats["hits"] == 1 and stats["misses"] == 0
    assert stats["bytes_read"] == 4 * blob


def test_prefetch_never_evicts_and_warms_free_capacity(tmp_path):
    cfg, store = make_store(tmp_path)
    src = PagerSource(store, cfg, n_slots=2)
    src.get_expert(0, 9)  # one resident, must survive prefetch
    assert src.prefetch(0, [0, 1, 2, 3]) == 1
    assert src.arena.evictions == 0
    assert src.arena.contains((0, 9))
    resident = [s.key for s in src.arena.slots if s.key is not None]
    assert len(resident) == 2


def test_prefetch_enabled_in_forward_path(tmp_path):
    from sdq.forward.model import SyntheticModel, generate

    cfg, store = make_store(tmp_path)
    src = PagerSource(store, cfg, n_slots=8)
    src.prefetch_enabled = True
    from sdq.store.packer import load_manifest, load_resident
    resident = load_resident(store, load_manifest(store))
    tokens, _ = generate(SyntheticModel(cfg, resident, src), [1, 2], 4)
    stats = src.stats()
    assert stats["prefetches"] > 0
    assert len(tokens) == 4


def test_verifier_defers_pinned_slot(tmp_path):
    cfg, store = make_store(tmp_path)
    src = PagerSource(store, cfg, n_slots=4)
    lease = src.acquire(0, 0)
    slot = src.arena.get((0, 0))
    original = slot.data
    slot.data = bytes([original[0] ^ 0xFF]) + original[1:]

    verifier = Verifier(src.arena, src.io, src.index, interval=1.0)
    verifier.sweep_once()
    assert verifier.detections == 0  # active lease is not mutated

    lease.release()
    verifier.sweep_once()
    assert verifier.detections == 1
    assert verifier.reloads == 1
    assert slot.data == original
