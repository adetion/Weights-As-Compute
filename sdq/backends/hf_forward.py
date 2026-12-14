"""Guarded integration with the official DeepSeek-V4-Flash forward pass.

STATUS: structure-checked but UNVERIFIED against the real checkpoint. The
router (sqrtsoftplus + noaux_tc), hash routing, and layer contract below are
reconstructed from the config/plan; they must be reconciled with the official
model code on the server (M2) before trusting this adapter. It refuses to patch
anything unless accept_unverified=True.

Contract:
  model.model.layers[i].mlp  (or .ffn) is a module with:
    mlp.gate or mlp.router      -- present (routing is reproduced from our
                                   packed router weights, not the module's)
    mlp.experts                 -- optional; its module count, if present,
                                   must match cfg.n_routed_experts
  mlp.forward(hidden_states) -> MoE delta of shape [*, hidden].

The patched forward reads routing weights from the packed resident dict, so the
model's own expert weights are not used and can be freed.
"""
from __future__ import annotations

from typing import List

import numpy as np

from ..config import ModelConfig
from ..forward.compute import choose_compute
from ..forward.moe import moe_forward


class AdapterError(RuntimeError):
    pass


def _find_layers(model):
    for path in (("model", "layers"), ("transformer", "h"), ("layers",)):
        obj = model
        ok = True
        for part in path:
            obj = getattr(obj, part, None)
            if obj is None:
                ok = False
                break
        if ok and len(obj):
            return obj
    raise AdapterError(
        "cannot locate decoder layers; tried model.layers, transformer.h, layers"
    )


def _get_mlp(layer):
    mlp = getattr(layer, "mlp", None)
    if mlp is None:
        mlp = getattr(layer, "ffn", None)
    return mlp


def describe(model) -> dict:
    layers = _find_layers(model)
    report = {"n_layers": len(layers), "layers": []}
    for idx, layer in enumerate(layers):
        mlp = _get_mlp(layer)
        entry = {
            "layer": idx,
            "layer_type": type(layer).__name__,
            "mlp_type": type(mlp).__name__ if mlp is not None else None,
        }
        if mlp is not None:
            entry["has_gate"] = hasattr(mlp, "gate") or hasattr(mlp, "router")
            entry["has_experts"] = hasattr(mlp, "experts")
            entry["has_shared_experts"] = hasattr(mlp, "shared_experts")
            if hasattr(mlp, "__dict__"):
                entry["mlp_attrs"] = sorted(k for k in vars(mlp) if not k.startswith("_"))
        report["layers"].append(entry)
    return report


def _token_id(token_ids, i: int) -> int:
    if token_ids is None:
        return -1
    return int(token_ids[i])


def _to_numpy(x) -> np.ndarray:
    if hasattr(x, "detach"):  # torch.Tensor
        return x.detach().cpu().float().numpy()
    return np.asarray(x, dtype=np.float32)


def _from_numpy(arr: np.ndarray, like):
    if hasattr(like, "new_tensor"):
        import torch
        return torch.from_numpy(np.ascontiguousarray(arr)).to(
            device=like.device, dtype=like.dtype
        ).clone()
    return arr


def _mlp_delta(layer_idx: int, hidden_states, token_ids, cfg: ModelConfig,
               resident, source, compute) -> np.ndarray:
    arr = _to_numpy(hidden_states)
    if arr.shape[-1] != cfg.hidden_size:
        raise AdapterError("layer %d: hidden %d != config %d"
                           % (layer_idx, arr.shape[-1], cfg.hidden_size))
    rows = arr.reshape(-1, cfg.hidden_size)
    out = np.empty_like(rows)
    for i in range(rows.shape[0]):
        out[i] = moe_forward(rows[i], layer_idx, _token_id(token_ids, i),
                             resident, source, cfg, compute)
    return out.reshape(arr.shape)


def _make_forward(layer_idx: int, model, cfg: ModelConfig, resident, source, compute):
    def forward(hidden_states, *args, **kwargs):
        token_ids = kwargs.pop("token_ids", None)
        if token_ids is None:
            token_ids = getattr(model, "_sdq_token_ids", None)
        if layer_idx < cfg.num_hash_layers and token_ids is None:
            raise AdapterError(
                "layer %d is hash-routed and needs token ids; set "
                "model._sdq_token_ids before each forward" % layer_idx
            )
        delta = _mlp_delta(layer_idx, hidden_states, token_ids, cfg, resident,
                           source, compute)
        return _from_numpy(delta, hidden_states)
    return forward


def install_paged_mlp(model, cfg: ModelConfig, source, resident, compute=None,
                      accept_unverified: bool = False) -> List[int]:
    layers = _find_layers(model)
    if len(layers) != cfg.num_hidden_layers:
        raise AdapterError("model has %d layers, config expects %d"
                           % (len(layers), cfg.num_hidden_layers))

    problems = []
    for idx, layer in enumerate(layers):
        mlp = _get_mlp(layer)
        if mlp is None:
            problems.append("layer %d: no mlp/ffn module" % idx)
            continue
        if not hasattr(mlp, "gate") and not hasattr(mlp, "router"):
            problems.append("layer %d: no gate/router module" % idx)
        experts = getattr(mlp, "experts", None)
        if experts is not None:
            try:
                n = len(experts)
            except TypeError:
                n = None
            if n is not None and n != cfg.n_routed_experts:
                problems.append("layer %d: %d expert modules != config %d"
                                % (idx, n, cfg.n_routed_experts))
    if problems:
        raise AdapterError("structure check failed:\n  " + "\n  ".join(problems[:10]))

    if not accept_unverified:
        raise AdapterError(
            "refusing to patch: the paged MLP reproduces V4 router/scoring "
            "semantics that are UNVERIFIED for the real checkpoint. %d layers "
            "passed the structural check; pass accept_unverified=True only "
            "after reconciling router, hash routing and layer contract with the "
            "official model code." % len(layers)
        )

    compute = compute if compute is not None else choose_compute(cfg, "auto")
    patched = []
    for idx, layer in enumerate(layers):
        mlp = _get_mlp(layer)
        mlp.forward = _make_forward(idx, model, cfg, resident, source, compute)
        patched.append(idx)
    return patched


def load_hf_model(model_dir: str, trust_remote_code: bool = False):
    """Load the causal LM. Real usage needs transformers + torch installed."""
    try:
        import torch  # noqa: F401
        from transformers import AutoModelForCausalLM
    except ImportError as exc:
        raise AdapterError(
            "hf backend needs torch and transformers: %s" % exc
        )
    return AutoModelForCausalLM.from_pretrained(
        model_dir,
        trust_remote_code=trust_remote_code,
        low_cpu_mem_usage=True,
        torch_dtype="auto",
    )
