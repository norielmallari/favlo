"""Safetensors spans. Payloads stay in the file until a reader asks for bytes."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from inkling_2_mini.cuda.codec import bf16_to_f16


def _pread(fd: int, nbytes: int, offset: int) -> bytes:
    """Read ``nbytes`` at ``offset``. Windows has no ``os.pread`` and may return a short read."""
    read = getattr(os, "pread", None)
    if read is not None:
        return read(fd, nbytes, offset)
    chunks: list[bytes] = []
    got = 0
    while got < nbytes:
        os.lseek(fd, offset + got, os.SEEK_SET)
        piece = os.read(fd, nbytes - got)
        if not piece:
            break
        chunks.append(piece)
        got += len(piece)
    return b"".join(chunks)


class Tensors:
    """One safetensors file. The header is read. Payloads are pread on demand."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._file = self.path.open("rb")
        fd = self._file.fileno()
        header_bytes = int.from_bytes(_pread(fd, 8, 0), "little")
        raw = _pread(fd, header_bytes, 8)
        if len(raw) != header_bytes:
            message = f"{self.path.name} header is short"
            raise OSError(message)
        header = json.loads(raw)
        self.header: dict[str, Any] = header
        self.header.pop("__metadata__", None)
        self._data = 8 + header_bytes

    def close(self) -> None:
        self._file.close()

    def span(self, name: str) -> tuple[int, int, dict[str, Any]]:
        info = self.header.get(name)
        if not isinstance(info, dict):
            message = f"checkpoint is missing {name}"
            raise KeyError(message)
        start, end = info["data_offsets"]
        return self._data + int(start), int(end) - int(start), info

    def read_at(self, offset: int, nbytes: int) -> bytes:
        """Bytes at a file offset. The offset is absolute, including the header."""
        blob = _pread(self._file.fileno(), nbytes, offset)
        if len(blob) != nbytes:
            message = f"{self.path.name} read at {offset} is short"
            raise OSError(message)
        return blob

    def raw(self, name: str) -> tuple[bytes, dict[str, Any]]:
        offset, nbytes, info = self.span(name)
        blob = _pread(self._file.fileno(), nbytes, offset)
        if len(blob) != nbytes:
            message = f"{name} is short"
            raise OSError(message)
        return blob, info

    def f16(self, name: str, shape: tuple[int, ...]) -> np.ndarray:
        """A BF16 or FP16 tensor as FP16."""
        raw, info = self.raw(name)
        found = tuple(int(item) for item in info["shape"])
        if found != shape:
            message = f"{name} shape {found} is not {shape}"
            raise ValueError(message)
        dtype = str(info["dtype"])
        if dtype == "F16":
            return np.frombuffer(raw, dtype=np.float16).reshape(shape).copy()
        if dtype == "BF16":
            return bf16_to_f16(raw).reshape(shape)
        if dtype == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).astype(np.float16)
        message = f"{name} dtype {dtype} is not a float tensor"
        raise ValueError(message)

    def f32(self, name: str, shape: tuple[int, ...]) -> np.ndarray:
        raw, info = self.raw(name)
        found = tuple(int(item) for item in info["shape"])
        if found != shape:
            message = f"{name} shape {found} is not {shape}"
            raise ValueError(message)
        if info["dtype"] != "F32":
            message = f"{name} dtype {info['dtype']} is not F32"
            raise ValueError(message)
        return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()

    def u8(self, name: str) -> tuple[np.ndarray, tuple[int, ...]]:
        raw, info = self.raw(name)
        if info["dtype"] not in {"U8", "F8_E4M3", "F8_E8M0"}:
            message = f"{name} dtype {info['dtype']} is not a byte tensor"
            raise ValueError(message)
        shape = tuple(int(item) for item in info["shape"])
        return np.frombuffer(raw, dtype=np.uint8).reshape(shape).copy(), shape
