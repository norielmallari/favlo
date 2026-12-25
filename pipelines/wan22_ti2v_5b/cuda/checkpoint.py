"""Read DiT safetensors, a PyTorch zip, and the Wan umT5 encoder. No torch."""

from __future__ import annotations

import io
import json
import pickle
import sys
import types
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open

from favlo.quantize import bf16_to_f32

_DTYPE = {
    "FloatStorage": np.float32,
    "HalfStorage": np.float16,
    "BFloat16Storage": np.dtype("bfloat16") if hasattr(np, "bfloat16") else np.float32,
    "DoubleStorage": np.float64,
    "LongStorage": np.int64,
    "IntStorage": np.int32,
    "ShortStorage": np.int16,
    "ByteStorage": np.uint8,
    "BoolStorage": np.bool_,
}
_UMT5_PREFIX = "umt5-xxl-enc-bf16/data"
_UMT5_PICKLE = "umt5-xxl-enc-bf16/data.pkl"


def _module(name: str) -> types.ModuleType:
    found = sys.modules.get(name)
    if isinstance(found, types.ModuleType):
        return found
    module = types.ModuleType(name)
    sys.modules[name] = module
    if "." in name:
        parent, child = name.rsplit(".", 1)
        setattr(_module(parent), child, module)
    return module


class ZipArchive:
    """Lazy state dict from a PyTorch zip checkpoint."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._zip = zipfile.ZipFile(path)
        prefix = _prefix(self._zip)
        self._prefix = prefix
        order = self._zip.read(f"{prefix}/byteorder").decode().strip()
        self._little = order != "big"
        self._meta, self._ids = _unpickle(self._zip.read(f"{prefix}/data.pkl"))

    def close(self) -> None:
        self._zip.close()

    def keys(self) -> list[str]:
        if isinstance(self._meta, dict):
            return [str(key) for key in self._meta]
        message = "checkpoint is not a state dict"
        raise RuntimeError(message)

    def tensor(self, name: str) -> np.ndarray:
        item = self._meta[name]
        storage_index = item["storage"][1]
        pid = self._ids[storage_index]
        storage_type = pid[1]
        key = str(pid[2])
        numel = int(pid[4])
        type_name = getattr(storage_type, "__name__", "")
        dtype = _DTYPE.get(type_name)
        if dtype is None:
            message = f"unsupported storage {type_name} for {name}"
            raise RuntimeError(message)
        raw = self._zip.read(f"{self._prefix}/data/{key}")
        array = np.frombuffer(raw, dtype=dtype, count=numel)
        offset = int(item["offset"])
        shape = tuple(int(v) for v in item["size"])
        stride = tuple(int(v) for v in item["stride"])
        view = np.lib.stride_tricks.as_strided(
            array[offset:],
            shape=shape,
            strides=tuple(step * array.dtype.itemsize for step in stride),
        )
        return np.array(bf16_to_f32(np.ascontiguousarray(view)), dtype=np.float32, copy=True)


class SafetensorDir:
    """Sharded DiT checkpoint named by ``diffusion_pytorch_model.safetensors.index.json``."""

    def __init__(self, root: Path) -> None:
        index = root / "diffusion_pytorch_model.safetensors.index.json"
        if index.is_file():
            payload = json.loads(index.read_text(encoding="utf-8"))
            self._map = {str(key): root / str(value) for key, value in payload["weight_map"].items()}
        else:
            files = sorted(root.glob("*.safetensors"))
            if len(files) != 1:
                message = f"DiT checkpoint is missing under {root}"
                raise FileNotFoundError(message)
            with safe_open(str(files[0]), framework="np") as handle:
                self._map = {str(key): files[0] for key in handle.keys()}
        self._open: dict[Path, Any] = {}

    def close(self) -> None:
        self._open.clear()

    def keys(self) -> list[str]:
        return list(self._map)

    def tensor(self, name: str) -> np.ndarray:
        path = self._map[name]
        handle = self._open.get(path)
        if handle is None:
            handle = safe_open(str(path), framework="np")
            self._open[path] = handle
        return np.ascontiguousarray(bf16_to_f32(np.asarray(handle.get_tensor(name))), dtype=np.float32)


class Umt5Zip:
    """Wan ``models_t5_umt5-xxl-enc-bf16.pth`` zip."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._zip = zipfile.ZipFile(path)
        self._meta = _umt5_metadata(self._zip)

    def close(self) -> None:
        self._zip.close()

    def tensor(self, name: str) -> np.ndarray:
        key, offset, shape, stride = self._meta[name]
        raw = self._zip.read(f"{_UMT5_PREFIX}/{key}")
        storage = np.frombuffer(raw, dtype="<u2")
        return np.ascontiguousarray(_bf16_view(storage, offset, shape, stride), dtype=np.float32)

    def embed_rows(self, ids: np.ndarray) -> np.ndarray:
        key, offset, shape, stride = self._meta["token_embedding.weight"]
        if tuple(stride) != (shape[1], 1):
            message = "token embedding is not row major"
            raise RuntimeError(message)
        width = int(shape[1])
        rows = []
        member = self._zip.open(f"{_UMT5_PREFIX}/{key}")
        try:
            for token in ids.tolist():
                member.seek((int(offset) + int(token) * width) * 2)
                raw = np.frombuffer(member.read(width * 2), dtype="<u2").copy()
                bits = raw.astype(np.uint32) << np.uint32(16)
                rows.append(bits.view(np.float32))
        finally:
            member.close()
        if not rows:
            return np.zeros((0, width), dtype=np.float32)
        return np.stack(rows, axis=0)


def open_dit(path: Path) -> SafetensorDir:
    root = path if path.is_dir() else path.parent
    return SafetensorDir(root)


def open_zip(path: Path) -> ZipArchive:
    return ZipArchive(path)


def _prefix(archive: zipfile.ZipFile) -> str:
    for name in archive.namelist():
        if name.endswith("/data.pkl"):
            return name[: -len("/data.pkl")]
    message = "checkpoint has no data.pkl"
    raise RuntimeError(message)


def _unpickle(raw: bytes) -> tuple[Any, list[tuple]]:
    ids: list[tuple] = []

    class _Loader(pickle.Unpickler):
        def persistent_load(self, pid: tuple) -> tuple:
            ids.append(pid)
            return ("storage", len(ids) - 1)

        def find_class(self, module: str, name: str) -> Any:
            if module == "torch._utils" and name == "_rebuild_tensor_v2":
                return _rebuild
            if name.endswith("Storage"):
                kind = type(name, (), {})
                setattr(_module(module), name, kind)
                return kind
            return super().find_class(module, name)

    def _rebuild(
        storage: tuple,
        offset: int,
        size: tuple,
        stride: tuple,
        requires_grad: bool = False,
        backward_hooks: Any = None,
        metadata: Any = None,
    ) -> dict[str, Any]:
        del requires_grad, backward_hooks, metadata
        return {"storage": storage, "offset": offset, "size": size, "stride": stride}

    meta = _Loader(io.BytesIO(raw)).load()
    return meta, ids


def _umt5_metadata(archive: zipfile.ZipFile) -> dict[str, tuple]:
    raw = archive.read(_UMT5_PICKLE)
    found: dict[str, tuple] = {}

    class _Loader(pickle.Unpickler):
        def persistent_load(self, pid: tuple) -> tuple:
            return pid

        def find_class(self, module: str, name: str) -> Any:
            if module == "torch._utils" and name == "_rebuild_tensor_v2":
                return _rebuild
            if name.endswith("Storage"):
                kind = type(name, (), {})
                setattr(_module(module), name, kind)
                return kind
            return super().find_class(module, name)

    def _rebuild(
        storage: tuple,
        offset: int,
        size: tuple,
        stride: tuple,
        requires_grad: bool = False,
        backward_hooks: Any = None,
        metadata: Any = None,
    ) -> dict[str, Any]:
        del requires_grad, backward_hooks, metadata
        return {"storage": storage, "offset": offset, "size": size, "stride": stride}

    meta = _Loader(io.BytesIO(raw)).load()
    if not isinstance(meta, dict):
        message = "umT5 checkpoint is not a dict"
        raise RuntimeError(message)
    for name, item in meta.items():
        storage = item["storage"]
        found[str(name)] = (str(storage[2]), int(item["offset"]), tuple(item["size"]), tuple(item["stride"]))
    return found


def _bf16_view(storage: np.ndarray, offset: int, shape: tuple, stride: tuple) -> np.ndarray:
    view = np.lib.stride_tricks.as_strided(
        storage[offset:],
        shape=tuple(int(v) for v in shape),
        strides=tuple(int(step) * 2 for step in stride),
    )
    bits = np.ascontiguousarray(view).astype(np.uint32) << np.uint32(16)
    return bits.view(np.float32)
