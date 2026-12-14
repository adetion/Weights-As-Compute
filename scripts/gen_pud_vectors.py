#!/usr/bin/env python3
"""Generate docs/pud_vectors.json from the shared config, model, and rtl_ref.

The vectors are the oracle a real PUD device (FPGA or silicon) must match:
command packet bytes, expected cycle count, mac_en count, interface bytes, and
MAC count. They are pure arithmetic derived on the host; no simulation runs.

Run: .venv/bin/python scripts/gen_pud_vectors.py [--out docs/pud_vectors.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sdq.pud.fusion import expert_fused_traffic, layer_fused_traffic  # noqa: E402
from sdq.pud.hwconfig import cycle_timing, load_hw_config, pud_params  # noqa: E402
from sdq.pud.model import expert_cost, gemv_cost  # noqa: E402
from sdq.pud.protocol import (CMD_SIZE, Opcode, make_act_gemv,  # noqa: E402
                              make_fused_expert_gemv)
from sdq.pud.rtl_ref import request_cycles  # noqa: E402
from sdq.pud.shapes import ExpertTopology  # noqa: E402

CASES = [
    # name, layer, expert, tile, rows, cols, act_addr, out_addr
    ("tiny_64x256",        0, 0, 0,   64,  256, 0x80000000, 0x80010000),
    ("ref_4096x2048",      0, 0, 0, 4096, 2048, 0x80000000, 0x80010000),
    ("expert_w1_2048x4096", 0, 3, 0, 2048, 4096, 0x80000000, 0x80010000),
    ("expert_w3_2048x4096", 0, 3, 1, 2048, 4096, 0x80000000, 0x80010000),
    ("expert_w2_4096x2048", 0, 3, 2, 4096, 2048, 0x80000000, 0x80010000),
    ("small_256x512",      1, 7, 0,  256,  512, 0x80000000, 0x80010000),
]

# Fused-expert cases: one routed expert = w1/w3/w2 + SwiGLU + merge.
# name, hidden, inter, layers, topk, shared
FUSED_CASES = [
    ("tiny_expert",      64,   32,  2, 2, 1),
    ("v4flash_expert", 4096, 2048, 43, 6, 1),
]


def _handle(cfg, layer, expert, tile):
    wh = cfg["weight_handle"]
    tb = int(wh["tile_bits"])
    eb = int(wh["expert_bits"])
    return (int(layer) << (eb + tb)) | (int(expert) << tb) | int(tile)


def build_vectors() -> dict:
    cfg = load_hw_config()
    timing = cycle_timing(cfg)
    params = pud_params(cfg)
    vectors = []
    for name, layer, expert, tile, rows, cols, act, out in CASES:
        cyc = request_cycles(rows, cols, timing)
        cost = gemv_cost(params, rows, cols)
        cmd = make_act_gemv(rows, cols, _handle(cfg, layer, expert, tile),
                            act, out)
        assert cmd.opcode == Opcode.ACT_GEMV and len(cmd.encode()) == CMD_SIZE
        vectors.append({
            "name": name,
            "layer": layer,
            "expert": expert,
            "tile": tile,
            "command": cmd.to_dict(),
            "expected": {
                "groups": cyc["groups"],
                "mac_steps": cyc["mac_steps"],
                "per_group": cyc["per_group"],
                "cycles": cyc["cycles"],
                "mac_en_cycles": cyc["groups"] * cyc["mac_steps"],
                "interface_bytes": cost.interface_bytes,
                "macs": cost.macs,
                "energy_pj": cost.energy_pj,
            },
        })
    return {
        "schema": "pud_vectors/v1",
        "config_schema": cfg["schema"],
        "note": ("Host-side oracle. Match cycles/mac_en_cycles with the RTL "
                 "controller; match interface_bytes by counting bytes that "
                 "cross the host<->device boundary. No simulation is implied."),
        "cycle_timing": timing.to_dict(),
        "vectors": vectors,
        "fused_vectors": build_fused_vectors(),
    }


def build_fused_vectors() -> list:
    """Expected values for FUSED_EXPERT_GEMV (DESIGNED, no device yet).

    Command encoding: rows=hidden, cols=inter, user=routing-weight address.
    engine_cycles is the w1/w3/w2 chain on one engine, same timing as the
    baseline; interface bytes are the expert-fused dataflow (one activation
    in, one w2 result out). Layer bytes include the on-die weighted merge.
    """
    cfg = load_hw_config()
    timing = cycle_timing(cfg)
    params = pud_params(cfg)
    fused = []
    for name, hidden, inter, layers, topk, shared in FUSED_CASES:
        topo = ExpertTopology(hidden=hidden, inter=inter, layers=layers,
                              topk=topk, shared=shared)
        topo.validate()
        expert = expert_cost(params, hidden, inter)
        engine_cycles = sum(
            request_cycles(rows, cols, timing)["cycles"]
            for _, rows, cols in topo.gemvs)
        cmd = make_fused_expert_gemv(
            hidden, inter, _handle(cfg, 0, 0, 0),
            0x80000000, 0x80010000, 0x80020000)
        assert cmd.opcode == Opcode.FUSED_EXPERT_GEMV
        assert len(cmd.encode()) == CMD_SIZE
        per_expert = expert_fused_traffic(topo, params)
        per_layer = layer_fused_traffic(topo, params)
        fused.append({
            "name": name,
            "topology": {
                "hidden": hidden, "inter": inter, "layers": layers,
                "topk": topk, "shared": shared,
                "bytes_in": topo.bytes_in, "bytes_out": topo.bytes_out,
            },
            "command": cmd.to_dict(),
            "expected": {
                "engine_cycles": engine_cycles,
                "activation_bytes": hidden * topo.bytes_in,
                "result_bytes": hidden * topo.bytes_out,
                "interface_bytes_per_expert": per_expert["per_expert_bytes"],
                "interface_bytes_total": per_expert["total_bytes"],
                "macs_per_expert": expert["total"]["macs"],
                "layer_output_bytes": per_layer["per_layer_bytes"],
                "routing_weight_bytes_per_layer": topo.per_layer * 4,
                "chains": topo.total_chains,
            },
        })
    return fused


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs" / "pud_vectors.json"))
    args = ap.parse_args(argv)
    data = build_vectors()
    out = Path(args.out)
    out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print("wrote %s (%d vectors, %d fused)"
          % (out, len(data["vectors"]), len(data["fused_vectors"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
