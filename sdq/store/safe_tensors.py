"""Minimal safetensors reader/writer (no external dependency).

Format: 8-byte little-endian header length, UTF-8 JSON header mapping tensor
name -> {dtype, shape, data_offsets}, then the raw data buffer. We only need
the subset of dtypes DeepSeek checkpoints use, plus BF16 which numpy lacks.
"""
from __future__ import annotations

import json
import struct
from typing import Dict, Iterable, Optional

import numpy as np

_HEADER = struct.Struct("<Q")

DTYPE_TO_NP = {
    "F64": "<f8", "F32": "<f4", "F16": "<f2", "BF16": "<u2",
    "I64": "<i8", "I32": "<i4", "I16": "<i2", "I8": "i1",
    "U8": "u1", "BOOL": "?", "F8_E4M3": "u1", "F8_E5M2": "u1",
}


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(u16, dtype=np.uint16).astype(np.uint32)
    return (u << 16).view(np.float32)


def f32_to_bf16(f32: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(f32, dtype=np.float32).view(np.uint32)
    return (u >> 16).astype(np.uint16)


def _dtype_name(dtype) -> str:
    dtype = np.dtype(dtype)
    if dtype == np.float32:
        return "F32"
    if dtype == np.float16:
        return "F16"
    if dtype == np.float64:
        return "F64"
    if dtype == np.int64:
        return "I64"
    if dtype == np.int32:
        return "I32"
    if dtype == np.int16:
        return "I16"
    if dtype == np.int8:
        return "I8"
    if dtype == np.uint8:
        return "U8"
    if dtype == np.bool_:
        return "BOOL"
    raise ValueError("unsupported dtype for safetensors writer: %s" % dtype)


class SafeTensorsFile:
    """Read-only view of one shard. Tensors are copied out on access."""

    def __init__(self, path):
        self.path = str(path)
        with open(self.path, "rb") as fh:
            n = _HEADER.unpack(fh.read(8))[0]
            self.header = json.loads(fh.read(n).decode("utf-8"))
        self.data_start = 8 + n
        self.metadata = self.header.get("__metadata__", {})

    def names(self) -> Iterable[str]:
        return [k for k in self.header if k != "__metadata__"]

    def entry(self, name: str) -> dict:
        return self.header[name]

    def raw(self, name: str) -> bytes:
        ent = self.header[name]
        begin, end = ent["data_offsets"]
        with open(self.path, "rb") as fh:
            fh.seek(self.data_start + begin)
            data = fh.read(end - begin)
        if len(data) != end - begin:
            raise IOError("short read for %s in %s" % (name, self.path))
        return data

    def tensor(self, name: str) -> np.ndarray:
        ent = self.header[name]
        dtype = ent["dtype"]
        if dtype not in DTYPE_TO_NP:
            raise ValueError("unsupported safetensors dtype %r for %s" % (dtype, name))
        shape = ent["shape"]
        count = int(np.prod(shape)) if shape else 1
        arr = np.frombuffer(self.raw(name), dtype=DTYPE_TO_NP[dtype], count=count)
        return arr.reshape(shape)

    def as_float32(self, name: str) -> np.ndarray:
        """Materialize F32/F16/BF16 tensors as float32. FP8 is handled upstream."""
        ent = self.header[name]
        arr = self.tensor(name)
        if ent["dtype"] == "BF16":
            return bf16_to_f32(arr).reshape(ent["shape"])
        if ent["dtype"] in ("F16", "F32", "F64"):
            return np.ascontiguousarray(arr, dtype=np.float32).reshape(ent["shape"])
        raise ValueError("%s has non-float dtype %r" % (name, ent["dtype"]))

    def info(self) -> Dict[str, dict]:
        return {n: {"dtype": self.header[n]["dtype"], "shape": self.header[n]["shape"]}
                for n in self.names()}


def save_file(tensors: Dict[str, np.ndarray], path, metadata: Optional[dict] = None,
              dtype_overrides: Optional[Dict[str, str]] = None) -> str:
    overrides = dtype_overrides or {}
    header = {}
    chunks = []
    offset = 0
    for name in sorted(tensors):
        arr = np.ascontiguousarray(tensors[name])
        raw = arr.tobytes()
        dtype_name = overrides.get(name) or _dtype_name(arr.dtype)
        if dtype_name in DTYPE_TO_NP:
            expect = np.dtype(DTYPE_TO_NP[dtype_name]).itemsize
            if expect != arr.dtype.itemsize:
                raise ValueError("dtype override %s needs %d-byte elements, got %d"
                                 % (dtype_name, expect, arr.dtype.itemsize))
        header[name] = {
            "dtype": dtype_name,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    hjson = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    pad = (8 - (len(hjson) % 8)) % 8
    with open(path, "wb") as fh:
        fh.write(_HEADER.pack(len(hjson) + pad))
        fh.write(hjson)
        fh.write(b" " * pad)
        for chunk in chunks:
            fh.write(chunk)
    return str(path)
