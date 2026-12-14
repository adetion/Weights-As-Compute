"""Tiny HF-style fixture so the real packing/run path is exercised end to end.

Writes deterministic safetensors shards that use DeepSeek-V4-Flash tensor names:
MXFP4 expert weights/scales as U8, everything else float32 (or bf16). This is
not a model; it is a file-format and naming-shape double for CI.
"""
from __future__ import annotations

import re
import zlib
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from ..config import EXPERT_ORDER, ModelConfig
from ..store.safe_tensors import f32_to_bf16, save_file
from .synthetic import expert_fields, resident_tensors

_LAYER_RE = re.compile(r"^layers\.(\d+)\.(.+)$")

_LAYER_ATTR = {
    "norm1.weight": "input_layernorm.weight",
    "norm2.weight": "post_attention_layernorm.weight",
    "attn.wq": "self_attn.q_proj.weight",
    "attn.wk": "self_attn.k_proj.weight",
    "attn.wv": "self_attn.v_proj.weight",
    "attn.wo": "self_attn.o_proj.weight",
    "router.weight": "mlp.gate.weight",
    "shared.w1": "mlp.shared_experts.gate_proj.weight",
    "shared.w3": "mlp.shared_experts.up_proj.weight",
    "shared.w2": "mlp.shared_experts.down_proj.weight",
    "tid2eid": "ffn.gate_tid2eid",
}


def hf_resident_name(canonical: str) -> str:
    if canonical == "embed.weight":
        return "model.embed_tokens.weight"
    if canonical == "lm_head.weight":
        return "lm_head.weight"
    if canonical == "norm_final.weight":
        return "model.norm.weight"
    m = _LAYER_RE.match(canonical)
    if m is None:
        raise ValueError("no HF alias for %r" % canonical)
    layer, attr = m.group(1), m.group(2)
    return "model.layers.%s.%s" % (layer, _LAYER_ATTR[attr])


def write_mock_hf(out_dir, cfg: ModelConfig, seed: int = 11, n_shards: int = 3,
                  resident_dtype: str = "fp32") -> List[str]:
    """Write shards and return their paths. Deterministic for a given seed."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    buckets: List[Dict[str, np.ndarray]] = [dict() for _ in range(max(1, n_shards))]
    overrides: List[Dict[str, str]] = [dict() for _ in range(max(1, n_shards))]

    def assign(name: str, arr: np.ndarray, dtype_name: Optional[str] = None,
               bucket: Optional[int] = None) -> None:
        idx = bucket if bucket is not None else zlib.crc32(name.encode("ascii")) % len(buckets)
        buckets[idx][name] = arr
        if dtype_name:
            overrides[idx][name] = dtype_name

    resident = resident_tensors(cfg, seed)
    for canon in sorted(resident):
        arr = resident[canon]
        name = hf_resident_name(canon)
        if resident_dtype == "bf16" and arr.dtype == np.float32:
            assign(name, f32_to_bf16(arr), "BF16")
        else:
            assign(name, arr.astype(np.float32))

    # Quantize experts exactly as the real checkpoint ships them (MXFP4 U8).
    from ..store.dequant import encode_mxfp4

    shapes = cfg.expert_field_shapes()
    for layer in range(cfg.num_hidden_layers):
        for expert in range(cfg.n_routed_experts):
            fields = expert_fields(cfg, seed, layer, expert)
            base = "model.layers.%d.ffn.experts.%d." % (layer, expert)
            bucket = (layer * cfg.n_routed_experts + expert) % len(buckets)
            for field in EXPERT_ORDER:
                rows, cols = shapes[field]
                packed, scales = encode_mxfp4(fields[field])
                assign(base + field + ".weight", packed.reshape(rows, cols // 2),
                       bucket=bucket)
                assign(base + field + ".scale", scales.reshape(rows, cols // 32),
                       bucket=bucket)

    paths: List[str] = []
    weight_map: Dict[str, str] = {}
    for i, (bucket, over) in enumerate(zip(buckets, overrides)):
        if not bucket:
            continue
        fname = "model-%05d-of-%05d.safetensors" % (i + 1, len(buckets))
        path = save_file(bucket, out / fname, metadata={"format": "pt"},
                         dtype_overrides=over)
        paths.append(path)
        for name in bucket:
            weight_map[name] = fname
    with open(out / "model.safetensors.index.json", "w", encoding="utf-8") as fh:
        import json
        json.dump({"metadata": {"format": "pt"}, "weight_map": weight_map},
                  fh, indent=2, sort_keys=True)
        fh.write("\n")
    return paths
