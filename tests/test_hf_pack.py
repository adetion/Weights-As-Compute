import json

import numpy as np

from sdq.backends.hf_v4flash import pack_hf
from sdq.backends.mock_hf import write_mock_hf
from sdq.backends.synthetic import expert_fields, resident_tensors
from sdq.config import ModelConfig
from sdq.pager.pager import PagerSource
from sdq.store.dequant import dequant_mxfp4, encode_mxfp4
from sdq.store.packer import load_manifest, load_resident
from sdq.store.safe_tensors import SafeTensorsFile, bf16_to_f32, f32_to_bf16, save_file


def mock_cfg(resident_dtype="fp32"):
    return ModelConfig(
        hidden_size=32,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        n_routed_experts=8,
        vocab_size=16,
        num_hash_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        expert_dtype="mxfp4",
        resident_dtype=resident_dtype,
    )


def test_safetensors_roundtrip(tmp_path):
    tensors = {
        "a.f32": np.arange(12, dtype=np.float32).reshape(3, 4),
        "b.i32": np.arange(6, dtype=np.int32),
        "c.u8": np.arange(8, dtype=np.uint8),
    }
    path = save_file(tensors, tmp_path / "t.safetensors")
    tf = SafeTensorsFile(path)
    for name, arr in tensors.items():
        np.testing.assert_array_equal(tf.tensor(name), arr)


def test_bf16_bits_roundtrip():
    f = np.array([1.0, -2.5, 0.0, 3.25], dtype=np.float32)
    back = bf16_to_f32(f32_to_bf16(f))
    np.testing.assert_array_equal(back, f)


def test_pack_mock_hf_mxfp4(tmp_path):
    cfg = mock_cfg()
    seed = 5
    write_mock_hf(str(tmp_path / "hf"), cfg, seed=seed, n_shards=3)
    manifest = pack_hf(cfg, str(tmp_path / "hf"), str(tmp_path / "store"))

    assert manifest["slot_bytes"] == cfg.expert_blob_bytes()
    assert len(manifest["experts"]) == cfg.num_hidden_layers * cfg.n_routed_experts
    assert manifest["n_unmapped_tensors"] == 0
    assert manifest["missing_resident"] == []

    resident = load_resident(str(tmp_path / "store"), manifest)
    ref_resident = resident_tensors(cfg, seed)
    np.testing.assert_array_equal(resident["embed.weight"], ref_resident["embed.weight"])
    np.testing.assert_array_equal(resident["layers.0.tid2eid"], ref_resident["layers.0.tid2eid"])

    src = PagerSource(str(tmp_path / "store"), cfg, n_slots=4)
    dec = src.get_expert(1, 5)
    ref = expert_fields(cfg, seed, 1, 5)
    shapes = cfg.expert_field_shapes()
    for field in ("w1", "w3", "w2"):
        packed, scales = encode_mxfp4(ref[field])
        expected = dequant_mxfp4(packed, scales, shapes[field])
        np.testing.assert_array_equal(dec[field], expected)


def test_pack_mock_hf_bf16_resident(tmp_path):
    cfg = mock_cfg(resident_dtype="bf16")
    seed = 6
    write_mock_hf(str(tmp_path / "hf"), cfg, seed=seed, n_shards=2,
                  resident_dtype="bf16")
    manifest = pack_hf(cfg, str(tmp_path / "hf"), str(tmp_path / "store"))
    resident = load_resident(str(tmp_path / "store"), manifest)
    ref = resident_tensors(cfg, seed)
    np.testing.assert_allclose(resident["embed.weight"], ref["embed.weight"],
                               rtol=0, atol=0.01)


def test_pack_fp8_resident_block_scales(tmp_path):
    cfg = mock_cfg()
    hf = tmp_path / "hf"
    hf.mkdir()
    name = "model.layers.0.self_attn.q_proj.weight"
    q = np.full((4, 4), 0x38, dtype=np.uint8)  # E4M3 1.0
    scale = np.array([[1.0]], dtype=np.float32)
    save_file({name: q, name + "_scale_inv": scale}, hf / "model-00001.safetensors",
              dtype_overrides={name: "F8_E4M3"})
    manifest = pack_hf(cfg, str(hf), str(tmp_path / "store"),
                       require_resident=False)
    resident = load_resident(str(tmp_path / "store"), manifest)
    np.testing.assert_array_equal(resident["layers.0.attn.wq"], np.ones((4, 4), np.float32))


def test_partial_shard_pack_requires_flag(tmp_path):
    cfg = mock_cfg()
    write_mock_hf(str(tmp_path / "hf"), cfg, seed=7, n_shards=4)
    import pytest
    from sdq.backends.hf_v4flash import PackError

    with pytest.raises(PackError):
        pack_hf(cfg, str(tmp_path / "hf"), str(tmp_path / "bad"), shards=[0])
    manifest = pack_hf(cfg, str(tmp_path / "hf"), str(tmp_path / "store"),
                       shards=[0], require_resident=False)
    with open(str(tmp_path / "store" / "manifest.json"), "r", encoding="utf-8") as fh:
        assert json.load(fh)["experts"] == manifest["experts"]
    assert 0 < len(manifest["experts"]) < cfg.num_hidden_layers * cfg.n_routed_experts
