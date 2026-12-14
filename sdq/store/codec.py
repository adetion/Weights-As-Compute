from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from ..config import EXPERT_ORDER, ModelConfig
from .dequant import dequant_mxfp4, encode_mxfp4


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Reinterpret bfloat16 bits as float32 (low 16 mantissa bits zeroed)."""
    u = np.ascontiguousarray(u16, dtype=np.uint16).astype(np.uint32)
    return (u << 16).view(np.float32)


def f32_to_bf16(f32: np.ndarray) -> np.ndarray:
    """Truncating float32 -> bfloat16 (round-to-zero; fine for our purposes)."""
    u = np.ascontiguousarray(f32, dtype=np.float32).view(np.uint32)
    return (u >> 16).astype(np.uint16)


def field_sizes(cfg: ModelConfig) -> Dict[str, Tuple[str, int]]:
    """Per-field (dtype, byte_length) inside an expert blob."""
    out = {}
    for name, shape in cfg.expert_field_shapes().items():
        n = int(np.prod(shape))
        if cfg.expert_dtype == "fp32":
            out[name] = ("fp32", n * 4)
        elif cfg.expert_dtype == "bf16":
            out[name] = ("bf16", n * 2)
        elif cfg.expert_dtype == "mxfp4":
            out[name] = ("mxfp4", n // 2 + n // 32)
        else:
            raise ValueError(cfg.expert_dtype)
    return out


def expert_layout(cfg: ModelConfig) -> Dict[str, dict]:
    """Byte layout of an expert blob, field by field, in EXPERT_ORDER.

    The C kernel indexes MXFP4 scales per row as (c / group), which requires
    cols % group == 0; expert_layout reports the same row/col shapes so the
    caller can enforce that precondition.
    """
    shapes = cfg.expert_field_shapes()
    layout: Dict[str, dict] = {}
    offset = 0
    for name in EXPERT_ORDER:
        shape = shapes[name]
        n = int(np.prod(shape))
        if cfg.expert_dtype == "fp32":
            layout[name] = {"dtype": "fp32", "offset": offset, "n": n, "shape": shape}
            offset += n * 4
        elif cfg.expert_dtype == "bf16":
            layout[name] = {"dtype": "bf16", "offset": offset, "n": n, "shape": shape}
            offset += n * 2
        elif cfg.expert_dtype == "mxfp4":
            pn, sn = n // 2, n // 32
            layout[name] = {
                "dtype": "mxfp4", "offset": offset, "n": n,
                "pn": pn, "sn": sn, "group": 32, "shape": shape,
            }
            offset += pn + sn
        else:
            raise ValueError(cfg.expert_dtype)
    return layout


def expert_views(cfg: ModelConfig, data: bytes) -> Dict[str, dict]:
    """Zero-copy numpy views into a raw expert blob (see expert_layout)."""
    views: Dict[str, dict] = {}
    for name, ent in expert_layout(cfg).items():
        offset = ent["offset"]
        if ent["dtype"] == "fp32":
            arr = np.frombuffer(data, dtype="<f4", count=ent["n"], offset=offset)
            views[name] = {"dtype": "fp32", "weight": arr.reshape(ent["shape"])}
        elif ent["dtype"] == "bf16":
            arr = np.frombuffer(data, dtype="<u2", count=ent["n"], offset=offset)
            views[name] = {"dtype": "bf16", "weight": bf16_to_f32(arr).reshape(ent["shape"])}
        elif ent["dtype"] == "mxfp4":
            packed = np.frombuffer(data, dtype=np.uint8, count=ent["pn"], offset=offset)
            scales = np.frombuffer(
                data, dtype=np.uint8, count=ent["sn"], offset=offset + ent["pn"]
            )
            views[name] = {
                "dtype": "mxfp4", "packed": packed, "scales": scales,
                "group": ent["group"], "shape": ent["shape"],
            }
        else:
            raise ValueError(ent["dtype"])
    return views


def encode_expert(cfg: ModelConfig, fields: Dict[str, np.ndarray]) -> bytes:
    chunks = []
    for name in EXPERT_ORDER:
        arr = np.ascontiguousarray(fields[name], dtype=np.float32)
        if cfg.expert_dtype == "fp32":
            chunks.append(arr.astype("<f4").tobytes())
        elif cfg.expert_dtype == "bf16":
            chunks.append(f32_to_bf16(arr).astype("<u2").tobytes())
        elif cfg.expert_dtype == "mxfp4":
            packed, scales = encode_mxfp4(arr, group_size=32)
            chunks.append(packed.tobytes())
            chunks.append(scales.tobytes())
        else:
            raise ValueError(cfg.expert_dtype)
    blob = b"".join(chunks)
    expected = cfg.expert_blob_bytes()
    if len(blob) != expected:
        raise ValueError("expert blob size %d != expected %d" % (len(blob), expected))
    return blob


def decode_expert(cfg: ModelConfig, data: bytes) -> Dict[str, np.ndarray]:
    shapes = cfg.expert_field_shapes()
    offset = 0
    out = {}
    for name in EXPERT_ORDER:
        shape = shapes[name]
        n = int(np.prod(shape))
        if cfg.expert_dtype == "fp32":
            nb = n * 4
            arr = np.frombuffer(data, dtype="<f4", count=n, offset=offset)
            offset += nb
            out[name] = np.array(arr, dtype=np.float32).reshape(shape)
        elif cfg.expert_dtype == "bf16":
            nb = n * 2
            arr = np.frombuffer(data, dtype="<u2", count=n, offset=offset)
            offset += nb
            out[name] = bf16_to_f32(arr).reshape(shape)
        elif cfg.expert_dtype == "mxfp4":
            pn = n // 2
            sn = n // 32
            packed = np.frombuffer(data, dtype=np.uint8, count=pn, offset=offset)
            offset += pn
            scales = np.frombuffer(data, dtype=np.uint8, count=sn, offset=offset)
            offset += sn
            out[name] = dequant_mxfp4(packed, scales, shape, group_size=32)
        else:
            raise ValueError(cfg.expert_dtype)
    if offset != len(data):
        raise ValueError("trailing bytes in expert blob: %d != %d" % (offset, len(data)))
    return out
