"""Verify csrc/pud_abi.h against the Python protocol.

Checks the CSR offsets and opcodes the header declares match protocol.py, and
(if a C compiler exists) that the packed command/response structs are really
48/32 bytes. Pure host-side checks; no device involved.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from sdq.pud import protocol as pp

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "csrc" / "pud_abi.h"

_CSR_RE = re.compile(r"(PUD_CSR_\w+)\s*=\s*(0x[0-9A-Fa-f]+)")
_OP_RE = re.compile(r"(PUD_OP_\w+)\s*=\s*(0x[0-9A-Fa-f]+)")


def _header_text() -> str:
    return HEADER.read_text(encoding="utf-8")


def test_csr_offsets_match_header():
    found = {name: int(value, 16) for name, value in _CSR_RE.findall(_header_text())}
    assert found, "no PUD_CSR_* offsets parsed from pud_abi.h"
    for name, offset in found.items():
        py_name = name[len("PUD_CSR_"):]
        assert hasattr(pp.Csr, py_name), "Csr missing %s" % py_name
        assert int(pp.Csr[py_name]) == offset, "%s header=%#x python=%#x" % (
            name, offset, int(pp.Csr[py_name]))


def test_opcodes_match_header():
    found = {name: int(value, 16) for name, value in _OP_RE.findall(_header_text())}
    assert found, "no PUD_OP_* opcodes parsed from pud_abi.h"
    for name, code in found.items():
        py_name = name[len("PUD_OP_"):]
        assert hasattr(pp.Opcode, py_name), "Opcode missing %s" % py_name
        assert int(pp.Opcode[py_name]) == code


def test_struct_sizes_via_compiler():
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        pytest.skip("no C compiler available to check struct sizes")
    src = (
        '#include "pud_abi.h"\n'
        "#include <stdio.h>\n"
        "int main(void){printf(\"%zu %zu\\n\", sizeof(pud_cmd_t), "
        "sizeof(pud_resp_t));return 0;}\n"
    )
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        cpath = Path(d) / "abi_size.c"
        exe = Path(d) / "abi_size"
        cpath.write_text(src, encoding="utf-8")
        subprocess.run([cc, "-I", str(HEADER.parent), str(cpath), "-o", str(exe)],
                       check=True, capture_output=True)
        out = subprocess.check_output([str(exe)], text=True)
    sizes = [int(x) for x in out.split()]
    assert sizes == [pp.CMD_SIZE, pp.RESP_SIZE] == [48, 32]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__]))
