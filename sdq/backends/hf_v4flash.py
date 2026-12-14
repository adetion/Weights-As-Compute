"""Pack DeepSeek-V4-Flash (or mock) safetensors shards into the SDQ store.

Only routed-expert tensors stay quantized on disk (MXFP4 as shipped); attention,
routers, shared experts and embeddings are converted to float32 resident tensors.
Field/tensor naming follows the V4 plan and common HF aliases; anything
unrecognized is reported in the manifest rather than silently dropped.

NOTE: real-checkpoint tensor names are UNVERIFIED until reconciled at M1. Pass
--shards to pack a subset for codec checks without the full 145 GiB.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..config import EXPERT_ORDER, ModelConfig
from ..store.dequant import dequant_fp8_block
from ..store.packer import StoreWriter
from ..store.safe_tensors import SafeTensorsFile

EXPERT_RE = re.compile(
    r"^(?:model\.)?layers\.(\d+)\.(?:ffn|mlp)\.experts\.(\d+)\."
    r"(w1|w2|w3|gate_proj|up_proj|down_proj)\.(weight|weight_scale_inv|scale)$"
)
FIELD_ALIAS = {"w1": "w1", "gate_proj": "w1",
               "w3": "w3", "up_proj": "w3",
               "w2": "w2", "down_proj": "w2"}

RESIDENT_RULES: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"^(?:model\.)?embed_tokens\.weight$"), "embed.weight"),
    (re.compile(r"^lm_head\.weight$"), "lm_head.weight"),
    (re.compile(r"^(?:model\.)?norm\.weight$"), "norm_final.weight"),
    (re.compile(r"^(?:model\.)?layers\.(\d+)\.input_layernorm\.weight$"), "layers.{0}.norm1.weight"),
    (re.compile(r"^(?:model\.)?layers\.(\d+)\.post_attention_layernorm\.weight$"), "layers.{0}.norm2.weight"),
    (re.compile(r"^(?:model\.)?layers\.(\d+)\.self_attn\.q_proj\.weight$"), "layers.{0}.attn.wq"),
    (re.compile(r"^(?:model\.)?layers\.(\d+)\.self_attn\.k_proj\.weight$"), "layers.{0}.attn.wk"),
    (re.compile(r"^(?:model\.)?layers\.(\d+)\.self_attn\.v_proj\.weight$"), "layers.{0}.attn.wv"),
    (re.compile(r"^(?:model\.)?layers\.(\d+)\.self_attn\.o_proj\.weight$"), "layers.{0}.attn.wo"),
    (re.compile(r"^(?:model\.)?layers\.(\d+)\.(?:mlp|ffn)\.(?:gate|router)\.weight$"), "layers.{0}.router.weight"),
    (re.compile(r"^(?:model\.)?layers\.(\d+)\.(?:mlp|ffn)\.shared_experts\.gate_proj\.weight$"), "layers.{0}.shared.w1"),
    (re.compile(r"^(?:model\.)?layers\.(\d+)\.(?:mlp|ffn)\.shared_experts\.up_proj\.weight$"), "layers.{0}.shared.w3"),
    (re.compile(r"^(?:model\.)?layers\.(\d+)\.(?:mlp|ffn)\.shared_experts\.down_proj\.weight$"), "layers.{0}.shared.w2"),
    (re.compile(r"^(?:model\.)?layers\.(\d+)\.(?:mlp|ffn)\.(?:gate_tid2eid|tid2eid)$"), "layers.{0}.tid2eid"),
]

FP8_DTYPES = ("F8_E4M3", "F8_E5M2")


class PackError(RuntimeError):
    pass


def resident_canonical(name: str) -> Optional[str]:
    for pattern, canon in RESIDENT_RULES:
        m = pattern.match(name)
        if m:
            groups = m.groups()
            return canon.format(*groups) if groups else canon
    return None


def _fp8_scale_candidates(name: str) -> List[str]:
    base = name[:-len(".weight")] if name.endswith(".weight") else name
    return [base + ".weight_scale_inv", base + ".scale_inv", base + ".scale"]


def _required_resident(cfg: ModelConfig) -> List[str]:
    names = ["embed.weight", "lm_head.weight", "norm_final.weight"]
    for layer in range(cfg.num_hidden_layers):
        p = "layers.%d." % layer
        names.extend([
            p + "norm1.weight", p + "norm2.weight",
            p + "attn.wq", p + "attn.wk", p + "attn.wv", p + "attn.wo",
            p + "router.weight", p + "shared.w1", p + "shared.w3", p + "shared.w2",
        ])
        if layer < cfg.num_hash_layers:
            names.append(p + "tid2eid")
    return names


def discover_shards(model_dir, shards: Optional[List[int]] = None) -> List[Path]:
    files = sorted(Path(model_dir).glob("*.safetensors"))
    if not files:
        raise PackError("no *.safetensors files under %s" % model_dir)
    if shards is not None:
        chosen = []
        for idx in shards:
            if idx < 0 or idx >= len(files):
                raise PackError("shard index %d out of range (0..%d)" % (idx, len(files) - 1))
            chosen.append(files[idx])
        files = chosen
    return files


def _expert_payload(name_map: Dict[str, SafeTensorsFile], weight_name: str,
                    scale_name: Optional[str], cfg: ModelConfig,
                    shape: Tuple[int, int]) -> bytes:
    n = int(np.prod(shape))
    tf = name_map[weight_name]
    ent = tf.entry(weight_name)
    dtype = ent["dtype"]
    if cfg.expert_dtype == "mxfp4":
        if dtype != "U8":
            raise PackError("%s: MXFP4 experts need U8 packed weights, got %s"
                            % (weight_name, dtype))
        if shape[1] % 32 != 0:
            raise PackError("%s: rows of %d cols are not whole 32-element groups"
                            % (weight_name, shape[1]))
        if scale_name is None:
            raise PackError("%s: missing MXFP4 scale tensor" % weight_name)
        w = tf.raw(weight_name)
        s = name_map[scale_name].raw(scale_name)
        if len(w) != n // 2 or len(s) != n // 32:
            raise PackError("%s: packed/scales size %d/%d != %d/%d"
                            % (weight_name, len(w), len(s), n // 2, n // 32))
        return w + s
    if cfg.expert_dtype == "fp32":
        arr = tf.as_float32(weight_name)
        if arr.size != n:
            raise PackError("%s: %d values != %d" % (weight_name, arr.size, n))
        return np.ascontiguousarray(arr.reshape(shape), dtype="<f4").tobytes()
    if cfg.expert_dtype == "bf16":
        if dtype not in ("BF16", "F16", "F32"):
            raise PackError("%s: cannot produce bf16 from %s" % (weight_name, dtype))
        arr = tf.as_float32(weight_name)
        u = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
        return (u >> 16).astype("<u2").tobytes()
    raise PackError("unknown expert_dtype %r" % (cfg.expert_dtype,))


def _resident_value(name: str, name_map: Dict[str, SafeTensorsFile],
                    cfg: ModelConfig) -> np.ndarray:
    tf = name_map[name]
    dtype = tf.entry(name)["dtype"]
    if dtype in FP8_DTYPES:
        scale_name = None
        for cand in _fp8_scale_candidates(name):
            if cand in name_map:
                scale_name = cand
                break
        if scale_name is None:
            raise PackError("%s: FP8 tensor is missing its block scale" % name)
        q = tf.tensor(name)
        scale = name_map[scale_name].tensor(scale_name).astype(np.float32)
        return dequant_fp8_block(q, scale, tuple(tf.entry(name)["shape"]), block=128)
    if dtype in ("F32", "F16", "BF16", "F64"):
        return tf.as_float32(name)
    if dtype in ("I32", "I64", "I16"):
        return tf.tensor(name).astype(np.int32)
    raise PackError("%s: unsupported resident dtype %r" % (name, dtype))


def pack_hf(cfg: ModelConfig, model_dir, out_dir,
            shards: Optional[List[int]] = None,
            require_resident: bool = True) -> dict:
    files = discover_shards(model_dir, shards)
    tfs = [SafeTensorsFile(f) for f in files]

    name_map: Dict[str, SafeTensorsFile] = {}
    inventory: Dict[str, dict] = {}
    for tf in tfs:
        for name, info in tf.info().items():
            if name in name_map:
                raise PackError("tensor %s appears in more than one shard" % name)
            name_map[name] = tf
            inventory[name] = info

    expert_parts: Dict[Tuple[int, int], Dict[Tuple[str, str], str]] = {}
    resident_src: Dict[str, str] = {}
    consumed_scales = set()
    unmapped: List[str] = []

    for name in sorted(name_map):
        m = EXPERT_RE.match(name)
        if m:
            layer, expert, field, kind = int(m.group(1)), int(m.group(2)), m.group(3), m.group(4)
            if layer >= cfg.num_hidden_layers or expert >= cfg.n_routed_experts:
                raise PackError(
                    "%s: (layer=%d, expert=%d) outside config (%d layers, %d experts)"
                    % (name, layer, expert, cfg.num_hidden_layers, cfg.n_routed_experts)
                )
            bucket = expert_parts.setdefault((layer, expert), {})
            bucket[(FIELD_ALIAS[field], "scale" if "scale" in kind else "weight")] = name
            continue
        canon = resident_canonical(name)
        if canon is not None:
            if canon in resident_src:
                raise PackError("two source tensors map to %s: %s and %s"
                                % (canon, resident_src[canon], name))
            resident_src[canon] = name
            consumed_scales.update(_fp8_scale_candidates(name))
            continue
        if name.endswith((".weight_scale_inv", ".scale_inv")):
            continue  # paired with a consumed FP8 weight
        unmapped.append(name)

    missing_resident = [n for n in _required_resident(cfg) if n not in resident_src]
    if missing_resident and require_resident:
        raise PackError(
            "missing %d required resident tensors (first 8: %s); pass "
            "--allow-missing-resident to pack a partial store for codec checks"
            % (len(missing_resident), missing_resident[:8])
        )

    writer = StoreWriter(out_dir, cfg)
    shapes = cfg.expert_field_shapes()
    packed = 0
    skipped = []
    for (layer, expert) in sorted(expert_parts):
        parts = expert_parts[(layer, expert)]
        need = []
        for field in EXPERT_ORDER:
            need.append((field, "weight"))
            if cfg.expert_dtype == "mxfp4":
                need.append((field, "scale"))
        if any(k not in parts for k in need):
            skipped.append((layer, expert))
            continue
        chunks = []
        for field in EXPERT_ORDER:
            scale_name = parts.get((field, "scale"))
            chunks.append(_expert_payload(name_map, parts[(field, "weight")],
                                          scale_name, cfg, shapes[field]))
        writer.add_expert(layer, expert, b"".join(chunks))
        packed += 1

    for canon in sorted(resident_src):
        value = _resident_value(resident_src[canon], name_map, cfg)
        writer.add_resident(canon, value)

    extra = {
        "source": "hf",
        "model_dir": str(Path(model_dir).resolve()),
        "hf_files": [str(f) for f in files],
        "experts_packed": packed,
        "experts_skipped_incomplete": len(skipped),
        "missing_resident": missing_resident,
        "unmapped_tensors": unmapped[:50],
        "n_unmapped_tensors": len(unmapped),
        "n_source_tensors": len(name_map),
    }
    return writer.close(extra)
