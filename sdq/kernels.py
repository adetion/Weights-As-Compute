"""ctypes bindings for the C hot-path kernels, with a numpy fallback.

The C library is optional: get_lib() returns None when it is not built, and
every high-level call falls back to the numpy reference unless `prefer_kernel`
is False. Build it with `bash scripts/build_kernels.sh` (or kernels.build()).
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from .store.dequant import dequant_mxfp4

ABI_VERSION = 1
GROUP_SIZE = 32

_PTR = ctypes.c_void_p
_INT = ctypes.c_int

_LIB = None
_TRIED = False


class KernelUnavailable(RuntimeError):
    pass


class KernelError(RuntimeError):
    pass


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def source_path() -> Path:
    return repo_root() / "csrc" / "sdq_kernels.c"


def default_lib_path() -> Path:
    if sys.platform == "darwin":
        name = "libsdq.dylib"
    elif os.name == "nt":
        name = "sdq_kernels.dll"
    else:
        name = "libsdq.so"
    return repo_root() / "csrc" / name


def build(out_path: Optional[str] = None, cc: Optional[str] = None) -> Path:
    """Compile csrc/sdq_kernels.c into the platform library."""
    out = Path(out_path) if out_path else default_lib_path()
    compiler = cc or os.environ.get("CC") or "cc"
    cmd = [compiler, "-O3"]
    if os.name != "nt":
        cmd.append("-fPIC")
    cmd.extend(["-shared", "-o", str(out), str(source_path()), "-lm"])
    subprocess.check_call(cmd)
    return out


def reset_cache() -> None:
    global _LIB, _TRIED
    _LIB = None
    _TRIED = False


def _declare(lib: ctypes.CDLL) -> None:
    lib.sdq_abi_version.restype = _INT
    lib.sdq_abi_version.argtypes = []
    lib.sdq_mxfp4_matvec.restype = _INT
    lib.sdq_mxfp4_matvec.argtypes = [_PTR, _PTR, _PTR, _PTR, _INT, _INT, _INT]
    lib.sdq_fp32_matvec.restype = _INT
    lib.sdq_fp32_matvec.argtypes = [_PTR, _PTR, _PTR, _INT, _INT]
    lib.sdq_mxfp4_swiglu.restype = _INT
    lib.sdq_mxfp4_swiglu.argtypes = [
        _PTR, _PTR, _PTR, _PTR, _PTR, _PTR, _PTR, _PTR, _INT, _INT,
    ]
    lib.sdq_fp32_swiglu.restype = _INT
    lib.sdq_fp32_swiglu.argtypes = [_PTR, _PTR, _PTR, _PTR, _PTR, _INT, _INT]


def get_lib() -> Optional[ctypes.CDLL]:
    global _LIB, _TRIED
    if _TRIED:
        return _LIB
    _TRIED = True
    path = default_lib_path()
    if not path.exists():
        return None
    try:
        lib = ctypes.CDLL(str(path))
        lib.sdq_abi_version.argtypes = []
        lib.sdq_abi_version.restype = _INT
        if lib.sdq_abi_version() != ABI_VERSION:
            return None
        _declare(lib)
    except (OSError, AttributeError):
        return None
    _LIB = lib
    return lib


def available() -> bool:
    return get_lib() is not None


def _require_lib() -> ctypes.CDLL:
    lib = get_lib()
    if lib is None:
        raise KernelUnavailable(
            "C kernel library not built; run `bash scripts/build_kernels.sh` "
            "or use the numpy compute strategy"
        )
    return lib


def _f32(arr) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.float32)


def _u8(arr) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.uint8)


def _check(rc: int, what: str) -> None:
    if rc != 0:
        raise KernelError("%s failed with code %d" % (what, rc))


def mxfp4_matvec(packed, scales, x, shape: Tuple[int, int]) -> np.ndarray:
    """C: out[r] = sum_c dequant(W[r, c]) * x[c] for shape (rows, cols)."""
    lib = _require_lib()
    rows, cols = int(shape[0]), int(shape[1])
    p = _u8(packed)
    s = _u8(scales)
    xv = _f32(x)
    out = np.empty(rows, dtype=np.float32)
    rc = lib.sdq_mxfp4_matvec(
        p.ctypes.data, s.ctypes.data, xv.ctypes.data, out.ctypes.data,
        rows, cols, GROUP_SIZE,
    )
    _check(rc, "sdq_mxfp4_matvec")
    return out


def fp32_matvec(w, x, shape: Tuple[int, int]) -> np.ndarray:
    lib = _require_lib()
    rows, cols = int(shape[0]), int(shape[1])
    wv = _f32(w)
    xv = _f32(x)
    out = np.empty(rows, dtype=np.float32)
    rc = lib.sdq_fp32_matvec(
        wv.ctypes.data, xv.ctypes.data, out.ctypes.data, rows, cols,
    )
    _check(rc, "sdq_fp32_matvec")
    return out


def _silu(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=np.float32), -60.0, 60.0)
    return x / (1.0 + np.exp(-x))


def mxfp4_swiglu_raw(w1, w3, w2, x, hidden: int, inter: int) -> np.ndarray:
    """Fused expert FFN via C. Each w is a (packed_uint8, scales_uint8) pair."""
    lib = _require_lib()
    w1p, w1s = _u8(w1[0]), _u8(w1[1])
    w3p, w3s = _u8(w3[0]), _u8(w3[1])
    w2p, w2s = _u8(w2[0]), _u8(w2[1])
    xv = _f32(x)
    out = np.empty(int(hidden), dtype=np.float32)
    rc = lib.sdq_mxfp4_swiglu(
        w1p.ctypes.data, w1s.ctypes.data, w3p.ctypes.data, w3s.ctypes.data,
        w2p.ctypes.data, w2s.ctypes.data, xv.ctypes.data, out.ctypes.data,
        int(hidden), int(inter),
    )
    _check(rc, "sdq_mxfp4_swiglu")
    return out


def fp32_swiglu_raw(w1, w3, w2, x, hidden: int, inter: int) -> np.ndarray:
    lib = _require_lib()
    a = _f32(w1)
    b = _f32(w3)
    c = _f32(w2)
    xv = _f32(x)
    out = np.empty(int(hidden), dtype=np.float32)
    rc = lib.sdq_fp32_swiglu(
        a.ctypes.data, b.ctypes.data, c.ctypes.data, xv.ctypes.data,
        out.ctypes.data, int(hidden), int(inter),
    )
    _check(rc, "sdq_fp32_swiglu")
    return out


def swiglu_mxfp4(w1, w3, w2, x, hidden: int, inter: int,
                 prefer_kernel: bool = True) -> np.ndarray:
    """High-level MXFP4 SwiGLU expert; C when built, numpy otherwise."""
    if prefer_kernel and available():
        return mxfp4_swiglu_raw(w1, w3, w2, x, hidden, inter)
    shapes = {"w1": (inter, hidden), "w3": (inter, hidden), "w2": (hidden, inter)}
    gate = dequant_mxfp4(w1[0], w1[1], shapes["w1"], GROUP_SIZE) @ _f32(x)
    up = dequant_mxfp4(w3[0], w3[1], shapes["w3"], GROUP_SIZE) @ _f32(x)
    act = _silu(gate) * up
    return (dequant_mxfp4(w2[0], w2[1], shapes["w2"], GROUP_SIZE) @ act).astype(np.float32)


def swiglu_fp32(w1, w3, w2, x, hidden: int, inter: int,
                prefer_kernel: bool = True) -> np.ndarray:
    if prefer_kernel and available():
        return fp32_swiglu_raw(w1, w3, w2, x, hidden, inter)
    xv = _f32(x)
    gate = _f32(w1) @ xv
    up = _f32(w3) @ xv
    act = _silu(gate) * up
    return (_f32(w2) @ act).astype(np.float32)
