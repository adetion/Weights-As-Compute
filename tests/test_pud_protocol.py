"""Unit tests for the PUD wire protocol (pure encode/decode, no hardware)."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from sdq.pud import protocol as pp

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "rtl" / "pud_pkg.sv"


def test_packet_sizes():
    assert pp.CMD_SIZE == 48
    assert pp.RESP_SIZE == 32
    assert len(pp.make_act_gemv(4, 8, 1, 2, 3).encode()) == 48


def test_command_roundtrip():
    cmd = pp.make_act_gemv(rows=2048, cols=4096, weight_handle=0x1122334455,
                           act_addr=0x8000_0000, out_addr=0x8001_0000, user=7)
    back = pp.PudCommand.decode(cmd.encode())
    assert back == cmd
    assert back.opcode == pp.Opcode.ACT_GEMV
    assert back.weight_handle == 0x1122334455
    assert back.rows == 2048 and back.cols == 4096


def test_fused_expert_command():
    cmd = pp.make_fused_expert_gemv(hidden=4096, inter=2048, weight_handle=7,
                                    act_addr=0x8000_0000,
                                    out_addr=0x8001_0000,
                                    routing_addr=0x8002_0000)
    assert cmd.opcode == pp.Opcode.FUSED_EXPERT_GEMV
    assert cmd.rows == 4096 and cmd.cols == 2048
    assert cmd.flags == (pp.Flags.ACCUMULATE | pp.Flags.ROUTING_WEIGHTS)
    assert cmd.user == 0x8002_0000
    assert pp.PudCommand.decode(cmd.encode()) == cmd
    assert len(cmd.encode()) == pp.CMD_SIZE


def test_command_dict_roundtrip():
    cmd = pp.PudCommand(pp.Opcode.UPLOAD, rows=16, cols=32,
                        weight_handle=9, act_addr=5, out_addr=6, user=1)
    assert pp.PudCommand.from_dict(cmd.to_dict()) == cmd


def test_command_bad_length():
    with pytest.raises(ValueError):
        pp.PudCommand.decode(b"\x00" * 47)


def test_response_roundtrip():
    resp = pp.PudResponse(status=pp.StatusBits.DONE, cycles=640,
                          interface_bytes=20480, macs=4096 * 2048, user=3)
    back = pp.PudResponse.decode(resp.encode())
    assert back == resp


def test_response_bad_length():
    with pytest.raises(ValueError):
        pp.PudResponse.decode(b"\x00" * 31)


_CSR_RE = re.compile(r"localparam\s+logic\s+\[15:0\]\s+(CSR_\w+)\s*=\s*16'h([0-9A-Fa-f]+)\s*;")


def test_csr_offsets_match_rtl_package():
    text = PKG.read_text(encoding="utf-8")
    rtl = {name: int(value, 16) for name, value in _CSR_RE.findall(text)}
    assert rtl, "no CSR localparams parsed from pud_pkg.sv"
    for name, offset in rtl.items():
        py_name = name[len("CSR_"):] if name.startswith("CSR_") else name
        assert hasattr(pp.Csr, py_name), "Csr missing %s" % py_name
        assert int(pp.Csr[py_name]) == offset, "%s rtl=%#x py=%#x" % (
            name, offset, int(pp.Csr[py_name]))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__]))
