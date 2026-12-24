"""Read one safetensors shard by ``pread`` without a bfloat16 dtype."""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path

import numpy as np

from qwen4_35b_a3b.portable.codec import bf16_bytes_to_fp32
from qwen4_35b_a3b.portable.layout import open_read, pread_into, read_at


class Shard:
    """Header plus a file descriptor. The caller closes it."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.fd = open_read(path)
        try:
            raw = read_at(self.fd, 8, 0)
            if len(raw) != 8:
                message = f"{path} is not a safetensors file"
                raise ValueError(message)
            (length,) = struct.unpack("<Q", raw)
            header = read_at(self.fd, length, 8)
            self.header = json.loads(header)
            self.data = 8 + length
        except Exception:
            os.close(self.fd)
            raise

    def close(self) -> None:
        os.close(self.fd)

    def tensors(self) -> list[str]:
        return [name for name in self.header if name != "__metadata__"]

    def meta(self, name: str) -> tuple[str, list[int], int, int]:
        item = self.header[name]
        start, end = item["data_offsets"]
        return str(item["dtype"]), [int(part) for part in item["shape"]], int(start), int(end)

    def read_bytes(self, name: str, byte_offset: int, nbytes: int) -> bytes:
        _dtype, _shape, start, end = self.meta(name)
        if byte_offset < 0 or byte_offset + nbytes > end - start:
            message = f"{name} slice is outside the tensor"
            raise ValueError(message)
        view = bytearray(nbytes)
        pread_into(self.fd, memoryview(view), self.data + start + byte_offset)
        return bytes(view)

    def read_fp32(self, name: str) -> np.ndarray:
        dtype, shape, start, end = self.meta(name)
        raw = self.read_bytes(name, 0, end - start)
        if dtype == "BF16":
            values = bf16_bytes_to_fp32(raw)
        elif dtype == "F16":
            values = np.frombuffer(raw, dtype="<f2").astype(np.float32)
        elif dtype == "F32":
            values = np.frombuffer(raw, dtype="<f4").copy()
        elif dtype == "I64":
            return np.frombuffer(raw, dtype="<i8").reshape(shape).copy()
        else:
            message = f"{name} has unsupported dtype {dtype}"
            raise ValueError(message)
        return values.reshape(shape)

    def read_i64(self, name: str) -> np.ndarray:
        values = self.read_fp32(name)
        if values.dtype != np.int64:
            message = f"{name} is not int64"
            raise ValueError(message)
        return values
