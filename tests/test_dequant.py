import numpy as np
import pytest

from sdq.config import ModelConfig
from sdq.store.codec import decode_expert, encode_expert
from sdq.store.dequant import (
    E2M1_TABLE,
    dequant_fp8_block,
    dequant_mxfp4,
    e8m0_to_float,
    fp8_e4m3_to_float,
    pack_fp4,
)


def test_e2m1_all_codes_exact():
    codes = np.arange(16, dtype=np.uint8)
    packed = pack_fp4(codes)
    scales = np.array([127], dtype=np.uint8)  # scale = 1.0
    out = dequant_mxfp4(packed, scales, (16,), group_size=16)
    np.testing.assert_array_equal(out, E2M1_TABLE)


def test_e8m0_semantics():
    v = e8m0_to_float(np.array([127, 128, 126, 0, 254, 255], dtype=np.uint8))
    assert v[0] == np.float32(1.0)
    assert v[1] == np.float32(2.0)
    assert v[2] == np.float32(0.5)
    assert np.isclose(v[3], np.float32(np.exp2(np.float32(-127))))
    assert np.isclose(v[4], np.float32(np.exp2(np.float32(127))))
    assert np.isnan(v[5])


def test_fp8_e4m3_known_values():
    q = np.array([0x38, 0x40, 0x7E, 0x00, 0xB8], dtype=np.uint8)
    v = fp8_e4m3_to_float(q)
    assert v[0] == np.float32(1.0)
    assert v[1] == np.float32(2.0)
    assert v[2] == np.float32(448.0)
    assert v[3] == np.float32(0.0)
    assert v[4] == np.float32(-1.0)
    assert np.isnan(fp8_e4m3_to_float(np.array([0x7F], dtype=np.uint8))[0])


def test_fp8_block_scales():
    # 4x4 values, 2x2 block scales, all q = 1.0 (0x38)
    q = np.full((4, 4), 0x38, dtype=np.uint8)
    scale = np.array([[1.0, 2.0], [4.0, 8.0]], dtype=np.float32)
    out = dequant_fp8_block(q, scale, (4, 4), block=2)
    assert out[0, 0] == np.float32(1.0)
    assert out[0, 3] == np.float32(2.0)
    assert out[3, 0] == np.float32(4.0)
    assert out[3, 3] == np.float32(8.0)


@pytest.mark.parametrize("dtype", ["fp32", "mxfp4"])
def test_codec_deterministic(dtype):
    cfg = ModelConfig(hidden_size=32, moe_intermediate_size=32, expert_dtype=dtype)
    rng = np.random.RandomState(0)
    shapes = cfg.expert_field_shapes()
    fields = {k: (rng.randn(*v) * 0.05).astype(np.float32) for k, v in shapes.items()}
    blob_a = encode_expert(cfg, fields)
    blob_b = encode_expert(cfg, fields)
    assert blob_a == blob_b
    assert len(blob_a) == cfg.expert_blob_bytes()
    dec_a = decode_expert(cfg, blob_a)
    dec_b = decode_expert(cfg, blob_a)
    for name in ("w1", "w3", "w2"):
        assert dec_a[name].shape == shapes[name]
        np.testing.assert_array_equal(dec_a[name], dec_b[name])


def test_bf16_expert_roundtrip():
    cfg = ModelConfig(hidden_size=32, moe_intermediate_size=32, expert_dtype="bf16")
    rng = np.random.RandomState(1)
    shapes = cfg.expert_field_shapes()
    fields = {k: (rng.randn(*v) * 0.05).astype(np.float32) for k, v in shapes.items()}
    blob = encode_expert(cfg, fields)
    assert len(blob) == cfg.expert_blob_bytes()
    dec = decode_expert(cfg, blob)
    for name in ("w1", "w3", "w2"):
        np.testing.assert_allclose(dec[name], fields[name], rtol=0, atol=1e-3)


def test_mxfp4_blob_size_matches_budget():
    cfg = ModelConfig(hidden_size=4096, moe_intermediate_size=2048, expert_dtype="mxfp4")
    # 3 * 2048 * 4096 params -> 12.75 MiB per expert
    assert cfg.expert_blob_bytes() == 13369344
