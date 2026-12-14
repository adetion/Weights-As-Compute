import numpy as np

from sdq import kernels
from sdq.config import ModelConfig
from sdq.forward.compute import KernelCompute, NumpyCompute
from sdq.store.codec import encode_expert
from sdq.store.dequant import dequant_mxfp4, encode_mxfp4


def _mxfp4_fields(rows_hidden, rows_inter, seed=0):
    rng = np.random.RandomState(seed)
    shapes = {"w1": (rows_inter, rows_hidden),
              "w3": (rows_inter, rows_hidden),
              "w2": (rows_hidden, rows_inter)}
    return {k: (rng.standard_normal(s) * 0.3).astype(np.float32) for k, s in shapes.items()}


def test_mxfp4_matvec_matches_numpy(kernel_lib):
    hidden, inter = 64, 32
    fields = _mxfp4_fields(hidden, inter)
    x = np.random.RandomState(1).standard_normal(hidden).astype(np.float32)
    packed, scales = encode_mxfp4(fields["w1"])
    got = kernels.mxfp4_matvec(packed, scales, x, (inter, hidden))
    ref = dequant_mxfp4(packed, scales, (inter, hidden)) @ x
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)


def test_mxfp4_swiglu_matches_numpy(kernel_lib):
    hidden, inter = 64, 32
    fields = _mxfp4_fields(hidden, inter, seed=2)
    q = {k: encode_mxfp4(v) for k, v in fields.items()}
    x = np.random.RandomState(3).standard_normal(hidden).astype(np.float32)
    got = kernels.swiglu_mxfp4(q["w1"], q["w3"], q["w2"], x, hidden, inter,
                               prefer_kernel=True)
    ref = kernels.swiglu_mxfp4(q["w1"], q["w3"], q["w2"], x, hidden, inter,
                               prefer_kernel=False)
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)


def test_fp32_swiglu_matches_numpy(kernel_lib):
    hidden, inter = 48, 24
    fields = _mxfp4_fields(hidden, inter, seed=4)
    x = np.random.RandomState(5).standard_normal(hidden).astype(np.float32)
    got = kernels.swiglu_fp32(fields["w1"], fields["w3"], fields["w2"], x,
                              hidden, inter, prefer_kernel=True)
    ref = kernels.swiglu_fp32(fields["w1"], fields["w3"], fields["w2"], x,
                              hidden, inter, prefer_kernel=False)
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)


def test_kernel_compute_reads_raw_blob(kernel_lib):
    cfg = ModelConfig(hidden_size=32, moe_intermediate_size=32, expert_dtype="mxfp4")
    fields = _mxfp4_fields(cfg.hidden_size, cfg.moe_intermediate_size, seed=6)
    blob = encode_expert(cfg, fields)
    x = np.random.RandomState(7).standard_normal(cfg.hidden_size).astype(np.float32)
    kernel = KernelCompute()
    numpy = NumpyCompute()
    got = kernel.swiglu(cfg, blob, x)
    ref = numpy.swiglu(cfg, blob, x)
    assert kernel.used_kernel == 1 and kernel.used_fallback == 0
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)


def test_kernel_compute_falls_back_for_unaligned_dims(kernel_lib):
    cfg = ModelConfig(hidden_size=16, moe_intermediate_size=16, expert_dtype="mxfp4")
    fields = _mxfp4_fields(16, 16, seed=8)
    blob = encode_expert(cfg, fields)
    x = np.random.RandomState(9).standard_normal(16).astype(np.float32)
    kernel = KernelCompute(allow_fallback=True)
    got = kernel.swiglu(cfg, blob, x)
    ref = NumpyCompute().swiglu(cfg, blob, x)
    assert kernel.used_fallback == 1 and kernel.used_kernel == 0
    np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-6)
