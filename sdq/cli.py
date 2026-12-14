from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .config import ModelConfig
from .forward.compute import choose_compute
from .forward.model import SyntheticModel, decode_loop, prime
from .metrics import peak_rss_bytes, write_json
from .pud.compute import PudModelCompute
from .pud.hwconfig import load_hw_config, pud_params
from .pud.model import projection
from .pud.stream import StreamCompute
from .pager.pager import PagerSource
from .pager.verify import Verifier
from .store.packer import load_manifest, load_resident, pack_synthetic

GIB = 1024 ** 3


def _make_compute(args, cfg):
    if args.kernel == "pud-model":
        params = pud_params(load_hw_config()).replaced(
            noise_sigma_rel=args.pud_model_noise,
            adc_bits=args.pud_model_adc_bits,
            seed=args.seed,
        )
        return PudModelCompute(params)
    if args.kernel == "stream":
        return StreamCompute()
    return choose_compute(cfg, args.kernel)


def _add_model_result(result, cfg, compute, n_tokens):
    if hasattr(compute, "stats"):
        result[compute.name] = compute.stats()
        if compute.name == "pud_model":
            result["pud_model_projection"] = projection(
                cfg, compute.params, tokens=n_tokens)
    return result


def _build_source(store, cfg, manifest, args):
    slot_bytes = cfg.expert_blob_bytes()
    if args.oracle:
        n_slots = int(manifest["n_experts_total"])
    elif args.arena_slots:
        n_slots = int(args.arena_slots)
    else:
        n_slots = max(1, int(args.arena_gib * GIB) // slot_bytes)
    source = PagerSource(store, cfg, n_slots, direct=getattr(args, "direct", False))
    if args.prefetch == "on":
        source.prefetch_enabled = True
    return source, n_slots, slot_bytes


def _base_result(args, cfg, n_slots, slot_bytes, stats, gen_bytes, n_tokens,
                 elapsed, compute):
    return {
        "backend": args.backend,
        "config": cfg.name,
        "kernel": getattr(compute, "name", "numpy"),
        "prefetch": args.prefetch == "on",
        "oracle": bool(args.oracle),
        "arena_slots": n_slots,
        "slot_bytes": slot_bytes,
        "arena_bytes": n_slots * slot_bytes,
        "prompt": [int(x) for x in args.prompt.split(",") if x != ""],
        "tokens_generated": n_tokens,
        "elapsed_s": elapsed,
        "tok_per_s": (n_tokens / elapsed) if elapsed > 0 else 0.0,
        "peak_rss_bytes": peak_rss_bytes(),
        "hits": stats["hits"],
        "misses": stats["misses"],
        "hit_rate": stats["hit_rate"],
        "evictions": stats["evictions"],
        "prefetches": stats["prefetches"],
        "bytes_read": stats["bytes_read"],
        "bytes_read_generation": gen_bytes,
        "bytes_per_token": (gen_bytes / n_tokens) if n_tokens else 0.0,
        "io": stats.get("io", {}),
    }


def _run_pud(args) -> int:
    from .pud.driver import DeviceNotPresent, PudDriver

    try:
        driver = PudDriver(device=args.device)
    except DeviceNotPresent as exc:
        raise SystemExit(
            "PUD: %s\n"
            "The PUD kernel requires a real device; this build has no software "
            "fallback. Hardware/environment specifications: docs/HW_FPGA.md "
            "(near-memory FPGA) and docs/HW_PIM.md (die-side MAC)." % exc)
    try:
        info = driver.enumerate()
    finally:
        driver.close()
    print(json.dumps({"kernel": "pud", "device": info}, indent=2))
    raise SystemExit(
        "PUD device enumerated. Running the model forward on the device is the "
        "FPGA bring-up milestone described in docs/HW_FPGA.md; it is not "
        "executed by this host build.")


def cmd_run(args) -> int:
    if args.kernel == "pud":
        return _run_pud(args)
    if args.backend == "hf":
        return cmd_run_hf(args)
    cfg = ModelConfig.from_json(args.config)
    store = Path(args.store)
    if not (store / "manifest.json").exists():
        if args.backend == "synthetic":
            pack_synthetic(cfg, str(store), seed=args.seed)
        else:
            raise SystemExit("--backend %s needs an existing store; pack it first "
                             "with sdq.pack --backend hf" % args.backend)

    manifest = load_manifest(store)
    resident = load_resident(store, manifest)
    compute = _make_compute(args, cfg)
    source, n_slots, slot_bytes = _build_source(store, cfg, manifest, args)

    verifier = None
    if args.verify_interval > 0:
        verifier = Verifier(source.arena, source.io, source.index, interval=args.verify_interval)
        verifier.start()

    prompt = [int(x) for x in args.prompt.split(",") if x != ""]
    model = SyntheticModel(cfg, resident, source, compute)
    last = prime(model, prompt)
    bytes_before = source.io.bytes_read
    t0 = time.perf_counter()
    tokens, logits = decode_loop(model, last, args.tokens)
    elapsed = time.perf_counter() - t0
    gen_bytes = source.io.bytes_read - bytes_before

    if verifier is not None:
        verifier.stop()
    stats = source.stats()
    result = _base_result(args, cfg, n_slots, slot_bytes, stats, gen_bytes,
                          len(tokens), elapsed, compute)
    result["tokens"] = tokens
    result["faults_by_layer"] = {str(k): v for k, v in sorted(source.faults_by_layer.items())}
    if verifier is not None:
        result["verify"] = verifier.stats()
    _add_model_result(result, cfg, compute, len(tokens))

    if args.dump_logits:
        np.save(args.dump_logits, logits)
    source.close()

    if args.json:
        write_json(args.json, result)
        print("wrote %s" % args.json)
    else:
        print(json.dumps(result, indent=2))
    return 0


def cmd_run_hf(args) -> int:
    cfg = ModelConfig.from_json(args.config)
    store = Path(args.store)
    if not (store / "manifest.json").exists():
        if not args.model:
            raise SystemExit("store %s has no manifest.json; pass --model to pack it" % store)
        from .backends.hf_v4flash import pack_hf
        pack_hf(cfg, args.model, str(store), require_resident=True)

    if not args.accept_unverified:
        raise SystemExit(
            "--backend hf drives the official transformer forward through a paged "
            "MLP adapter whose router/hash/layer semantics are UNVERIFIED for the "
            "real checkpoint; pass --accept-unverified after reconciling them"
        )
    try:
        import torch
        from .backends.hf_forward import AdapterError, install_paged_mlp, load_hf_model
    except ImportError as exc:
        raise SystemExit("--backend hf needs torch and transformers: %s" % exc)

    manifest = load_manifest(store)
    resident = load_resident(store, manifest)
    compute = _make_compute(args, cfg)
    source, n_slots, slot_bytes = _build_source(store, cfg, manifest, args)

    try:
        model = load_hf_model(args.model, trust_remote_code=args.trust_remote_code)
        install_paged_mlp(model, cfg, source, resident, compute,
                          accept_unverified=True)
    except AdapterError as exc:
        source.close()
        raise SystemExit("hf adapter: %s" % exc)

    prompt = [int(x) for x in args.prompt.split(",") if x != ""]
    device = next(model.parameters()).device
    model.eval()
    gencfg = {"generated": 0, "elapsed": 0.0}
    with torch.no_grad():
        model._sdq_token_ids = prompt
        out = model(input_ids=torch.tensor([prompt], device=device), use_cache=True)
        past = out.past_key_values
        logits = out.logits[:, -1, :]
        bytes_before = source.io.bytes_read
        t0 = time.perf_counter()
        tokens = []
        for _ in range(args.tokens):
            nxt = int(torch.argmax(logits, dim=-1).item())
            tokens.append(nxt)
            model._sdq_token_ids = [nxt]
            out = model(input_ids=torch.tensor([[nxt]], device=device),
                        past_key_values=past, use_cache=True)
            past = out.past_key_values
            logits = out.logits[:, -1, :]
        gencfg["elapsed"] = time.perf_counter() - t0
        gencfg["generated"] = len(tokens)

    gen_bytes = source.io.bytes_read - bytes_before
    stats = source.stats()
    source.close()
    result = _base_result(args, cfg, n_slots, slot_bytes, stats, gen_bytes,
                          gencfg["generated"], gencfg["elapsed"], compute)
    result["tokens"] = tokens
    result["unverified"] = True
    _add_model_result(result, cfg, compute, len(tokens))
    if args.json:
        write_json(args.json, result)
        print("wrote %s" % args.json)
    else:
        print(json.dumps(result, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="sdq.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="generate tokens with the bounded-arena pager")
    run.add_argument("--backend", choices=["synthetic", "mock_hf", "hf"],
                     default="synthetic")
    run.add_argument("--config", default="configs/synthetic_tiny.json")
    run.add_argument("--store", default="build/synth_store")
    run.add_argument("--seed", type=int, default=1)
    run.add_argument("--arena-gib", type=float, default=0.05)
    run.add_argument("--arena-slots", type=int, default=0)
    run.add_argument("--oracle", action="store_true", help="hold every expert resident")
    run.add_argument("--tokens", type=int, default=16)
    run.add_argument("--prompt", default="1,2,3")
    run.add_argument("--verify-interval", type=float, default=0.0)
    run.add_argument("--kernel", choices=["auto", "c", "numpy", "pud-model", "stream", "pud"],
                     default="auto")
    run.add_argument("--device", default=None,
                     help="PUD device node for --kernel pud (default: /dev/uio0, /dev/pud0)")
    run.add_argument("--pud-model-noise", type=float, default=0.0,
                     help="PUD model readout noise (sigma relative to row/vector norm)")
    run.add_argument("--pud-model-adc-bits", type=int, default=32,
                     help="PUD model readout ADC bits; 32 disables quantization")
    run.add_argument("--prefetch", choices=["off", "on"], default="off")
    run.add_argument("--direct", action="store_true",
                     help="request uncached I/O (Linux O_DIRECT, macOS F_NOCACHE); "
                          "falls back to buffered with a recorded reason")
    run.add_argument("--model", default=None, help="HF checkpoint dir (--backend hf)")
    run.add_argument("--trust-remote-code", action="store_true")
    run.add_argument("--accept-unverified", action="store_true")
    run.add_argument("--dump-logits", default=None)
    run.add_argument("--json", default=None)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "run":
        return cmd_run(args)
    raise SystemExit("unknown command")


if __name__ == "__main__":
    raise SystemExit(main())
