from __future__ import annotations

from typing import Tuple

import numpy as np


# MXFP4 E2M1 representable magnitudes (exp bias 1, 1 mantissa bit).
# Index is the 4-bit code; bit 3 is the sign.
E2M1_TABLE = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)
E2M1_MAGS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)


def e8m0_to_float(b: np.ndarray, bias: int = 127) -> np.ndarray:
    """OCP E8M0 scale byte -> float. 255 encodes NaN.

    NOTE: MXFP4 expert scales and FP8-block scales are both E8M0-family but are
    historically decoded with different exponent conventions in the wild. This
    implementation uses the standard 2**(bias-127). Reconcile against the real
    checkpoints at M1 before trusting magnitudes.
    """
    b = np.asarray(b, dtype=np.int32)
    valid = b != 255
    exp = np.where(valid, b - bias, 0).astype(np.float32)
    out = np.exp2(exp)
    return np.where(valid, out, np.float32(np.nan)).astype(np.float32)


def unpack_fp4(packed: np.ndarray) -> np.ndarray:
    """Split packed bytes into 4-bit codes. Low nibble first."""
    packed = np.ascontiguousarray(packed, dtype=np.uint8)
    out = np.empty(packed.size * 2, dtype=np.uint8)
    out[0::2] = packed & 0x0F
    out[1::2] = (packed >> 4) & 0x0F
    return out


def pack_fp4(codes: np.ndarray) -> np.ndarray:
    codes = np.ascontiguousarray(codes, dtype=np.uint8)
    if codes.size % 2 != 0:
        raise ValueError("MXFP4 requires an even number of codes")
    pairs = codes.reshape(-1, 2)
    return ((pairs[:, 0] & 0x0F) | ((pairs[:, 1] & 0x0F) << 4)).astype(np.uint8)


def _nearest_e2m1_code(v: np.ndarray) -> np.ndarray:
    """Nearest E2M1 code for float values (round to nearest grid point)."""
    v = np.asarray(v, dtype=np.float32)
    sign = v < 0
    a = np.abs(v)
    hi = np.clip(np.searchsorted(E2M1_MAGS, a), 0, E2M1_MAGS.size - 1)
    lo = np.clip(hi - 1, 0, E2M1_MAGS.size - 1)
    pick_hi = np.abs(E2M1_MAGS[hi] - a) <= np.abs(E2M1_MAGS[lo] - a)
    mag_code = np.where(pick_hi, hi, lo).astype(np.uint8)
    return np.where(sign, mag_code + 8, mag_code).astype(np.uint8)


def encode_mxfp4(x: np.ndarray, group_size: int = 32) -> Tuple[np.ndarray, np.ndarray]:
    """Quantize float weights to MXFP4 (group_size, E2M1, E8M0 scale).

    Returns (packed_uint8, scale_uint8). Used for tests and optional synthetic
    quantization; real checkpoints ship their own packed tensors.
    """
    x = np.ascontiguousarray(x, dtype=np.float32).reshape(-1)
    n = x.size
    if n % group_size != 0 or group_size % 2 != 0:
        raise ValueError("size must be a multiple of an even group_size")
    n_groups = n // group_size
    packed = np.empty(n // 2, dtype=np.uint8)
    scales = np.empty(n_groups, dtype=np.uint8)
    for g in range(n_groups):
        seg = x[g * group_size:(g + 1) * group_size]
        amax = float(np.max(np.abs(seg))) if seg.size else 0.0
        if amax == 0.0:
            exp = 0
        else:
            exp = int(np.ceil(np.log2(amax / 6.0)))
        exp = max(-127, min(127, exp))
        scale = np.float32(np.exp2(np.float32(exp)))
        scales[g] = np.uint8(exp + 127)
        codes = _nearest_e2m1_code(seg / scale)
        base = (g * group_size) // 2
        packed[base:base + group_size // 2] = pack_fp4(codes)
    return packed, scales


def dequant_mxfp4(
    packed: np.ndarray, scales: np.ndarray, shape: Tuple[int, ...], group_size: int = 32
) -> np.ndarray:
    codes = unpack_fp4(packed)
    n = codes.size
    if n != int(np.prod(shape)):
        raise ValueError("packed element count does not match shape")
    sf = e8m0_to_float(scales)
    if sf.size * group_size != n:
        raise ValueError("scale count does not cover elements")
    vals = E2M1_TABLE[codes] * np.repeat(sf, group_size)
    return vals.reshape(shape).astype(np.float32)


def fp8_e4m3_to_float(q: np.ndarray) -> np.ndarray:
    """Decode OCP FP8 E4M3 (bias 7, NaN at E=15,M=7) to float32."""
    q = np.ascontiguousarray(q, dtype=np.uint8)
    s = ((q >> 7) & 1).astype(np.int32)
    e = ((q >> 3) & 0x0F).astype(np.int32)
    m = (q & 0x07).astype(np.int32)
    normal = (1.0 + m / 8.0) * np.exp2((e - 7).astype(np.float32))
    subnormal = (m / 8.0) * np.exp2(np.float32(-6.0))
    out = np.where(e == 0, subnormal, normal).astype(np.float32)
    out = np.where((e == 15) & (m == 7), np.float32(np.nan), out)
    return np.where(s == 1, -out, out).astype(np.float32)


def dequant_fp8_block(
    q: np.ndarray, scale: np.ndarray, shape: Tuple[int, int], block: int = 128
) -> np.ndarray:
    """Dequantize FP8 E4M3 with one scale per block x block tile."""
    rows, cols = shape
    vals = fp8_e4m3_to_float(q).reshape(shape)
    scale = np.asarray(scale, dtype=np.float32)
    if scale.ndim != 2:
        raise ValueError("block scale must be 2-D")
    expanded = np.repeat(np.repeat(scale, block, axis=0), block, axis=1)[:rows, :cols]
    return (vals * expanded).astype(np.float32)
