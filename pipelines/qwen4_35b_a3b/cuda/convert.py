"""Q4_K experts and Q8_0 language linears for the CUDA pack.

NumPy stays on this command. Serving does not import this module.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from favlo.quantize import half_bytes, parallel_map, quantize_int8
from qwen4_35b_a3b.cuda.qplane import pack_q4k, pack_q8_0, q8_0_bytes
from favlo.registry import models_dir, register_quantized
from qwen4_35b_a3b.cuda.disk import free_bytes
from qwen4_35b_a3b.cuda.layout import (
    ALIGN,
    EXPERTS,
    INT4_IMAGE,
    LANGUAGE_EXPERTS,
    LAYERS,
    NGRAM_HALF_STRIDE,
    NGRAM_STRIDE,
    PIPELINE,
    RECORD,
    align_up,
    atlas_bytes,
)
from qwen4_35b_a3b.portable.source import Shard

_TOKENIZER = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
)


def default_output() -> Path:
    return models_dir() / RECORD


def download(repo: str, dest: Path) -> Path:
    """Fetch the official checkpoint files into ``dest``."""
    import httpx

    dest.mkdir(parents=True, exist_ok=True)
    headers = {"Accept": "application/json"}
    listing = httpx.get(
        f"https://huggingface.co/api/models/{repo}/tree/main",
        params={"recursive": "true"},
        headers=headers,
        timeout=60.0,
        follow_redirects=True,
    )
    listing.raise_for_status()
    names = [
        str(item["path"])
        for item in listing.json()
        if item.get("type") == "file" and _wanted(str(item["path"]))
    ]
    if not names:
        message = f"{repo} listed no checkpoint files"
        raise RuntimeError(message)
    missing = 0
    for name in names:
        path = dest / name
        if path.is_file() and path.stat().st_size > 0:
            continue
        missing += 1
    if missing:
        free = free_bytes(dest)
        if free < 80 * 1024**3:
            message = f"need about 80 GiB free for the BF16 checkout, {free / 1024**3:.1f} GiB free"
            raise OSError(message)
    with httpx.Client(timeout=None, follow_redirects=True) as client:
        for name in names:
            path = dest / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.is_file() and path.stat().st_size > 0:
                continue
            url = f"https://huggingface.co/{repo}/resolve/main/{name}"
            temporary = path.with_suffix(path.suffix + ".partial")
            with client.stream("GET", url) as response:
                response.raise_for_status()
                with temporary.open("wb") as handle:
                    for chunk in response.iter_bytes(8 * 1024 * 1024):
                        handle.write(chunk)
            temporary.replace(path)
            print(name, flush=True)
    return dest


def quantize(src: Path, output: Path | None = None, *, alias: str | None = PIPELINE) -> Path:
    """Write the Q4_K record and register it."""
    source = src.expanduser().resolve()
    dest = (output or default_output()).expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)
    catalog = _catalog(source)
    needed = _estimate(catalog)
    free = free_bytes(dest)
    if free < needed:
        message = f"need {needed / 1024**3:.1f} GiB free, {free / 1024**3:.1f} GiB free"
        raise OSError(message)
    resident, vision, experts, ngram, hashes = _pack_scan(source, dest)
    manifest = {
        "complete": True,
        "layout": 1,
        "runtime": "cuda",
        "quant": "q4_k",
        "kv_cache": "int8",
        "source": source.name,
        "resident": resident,
        "vision": vision,
        "experts": experts,
        "ngram": ngram,
        "hash": hashes,
        "pread_chunk": 8 * 1024 * 1024,
        "mtp": False,
    }
    _publish(dest / "manifest.json", manifest)
    _copy_sidecar(source, dest)
    register_quantized(
        dest.name,
        source=source,
        alias=alias,
        directory=dest,
        pipeline=PIPELINE,
        runtime="portable",
        kv_cache="int8",
    )
    _preserve(dest.name)
    return dest


def _wanted(name: str) -> bool:
    lower = name.lower()
    if lower.endswith((".safetensors", ".json", ".jinja", ".txt", ".model")):
        return True
    return Path(name).name in _TOKENIZER


def _role(name: str) -> str:
    if "ngram_embedding.shard_" in name:
        return "ngram"
    if name.endswith("layer_multipliers") or "ngram_heads_offsets" in name:
        return "hash"
    if "ngram_heads_vocab_sizes" in name:
        return "hash"
    if name.startswith("mtp.") or ".mtp." in name:
        return "mtp"
    if ".mlp.experts." in name:
        return "expert"
    if ".visual." in name or name.startswith("visual."):
        return "vision"
    return "resident"


def _int8_linear(name: str, shape: list[int]) -> bool:
    if len(shape) != 2:
        return False
    skip = (
        "embed_tokens.weight",
        "pos_embed.weight",
        "conv1d.weight",
    )
    return not any(part in name for part in skip)


def _shard_paths(src: Path) -> list[Path]:
    index = src / "model.safetensors.index.json"
    if index.is_file():
        payload = json.loads(index.read_text())
        return sorted({src / name for name in payload["weight_map"].values()})
    return sorted(src.glob("*.safetensors"))


def _catalog(src: Path) -> dict[str, tuple[Path, str, list[int]]]:
    found: dict[str, tuple[Path, str, list[int]]] = {}
    for path in _shard_paths(src):
        shard = Shard(path)
        try:
            for name in shard.tensors():
                dtype, shape, _start, _end = shard.meta(name)
                found[name] = (path, dtype, shape)
        finally:
            shard.close()
    return found


def _scan(src: Path):
    """Yield tensors in shard file order. Each shard is opened once."""
    for path in _shard_paths(src):
        shard = Shard(path)
        try:
            names = sorted(shard.tensors(), key=lambda name: shard.meta(name)[2])
            for name in names:
                dtype, shape, _start, _end = shard.meta(name)
                if dtype == "I64":
                    yield name, dtype, shape, shard.read_i64(name)
                else:
                    yield name, dtype, shape, shard.read_fp32(name)
        finally:
            shard.close()


def _estimate(catalog: dict[str, tuple[Path, str, list[int]]]) -> int:
    dense = 0
    ngram_rows = 0
    for name, (_path, dtype, shape) in catalog.items():
        role = _role(name)
        if role in {"mtp", "hash"}:
            continue
        count = 1
        for part in shape:
            count *= int(part)
        if role == "ngram":
            ngram_rows += int(shape[0])
        elif role in {"resident", "vision"} and dtype != "I64":
            dense += _payload_bytes(name, shape, count)
    return atlas_bytes() + ngram_rows * NGRAM_HALF_STRIDE + dense + ALIGN * len(catalog)


def _payload_bytes(name: str, shape: list[int], count: int) -> int:
    if _q8_linear(name, shape):
        return q8_0_bytes(int(shape[0]), int(shape[1]))
    if _int8_linear(name, shape):
        return int(shape[0]) * int(shape[1]) + int(shape[0]) * 4
    return count * 2


def _flatten(values: np.ndarray) -> np.ndarray:
    if values.ndim <= 2:
        return values
    return values.reshape(int(values.shape[0]), -1)


def _pack_pair(gate: np.ndarray, down: np.ndarray, layer: int) -> bytes:
    if gate.shape[0] != EXPERTS or down.shape[0] != EXPERTS:
        message = f"layer {layer} expert stack is not {EXPERTS}"
        raise ValueError(message)
    jobs = [(gate[index], down[index]) for index in range(EXPERTS)]
    packed = parallel_map(_pack_expert, jobs)
    blob = b"".join(packed)
    if len(blob) != EXPERTS * INT4_IMAGE:
        message = f"layer {layer} expert atlas is {len(blob)} bytes"
        raise RuntimeError(message)
    print(f"packed experts layer {layer}", flush=True)
    return blob


def _pack_expert(job: tuple[np.ndarray, np.ndarray]) -> bytes:
    gate, down = job
    return pack_q4k(gate) + pack_q4k(down)


def _int8_blob(weight: np.ndarray) -> bytes:
    codes, scale = quantize_int8(np.ascontiguousarray(weight, dtype=np.float32))
    return codes.tobytes() + np.ascontiguousarray(scale, dtype=np.float32).tobytes()


def _q8_linear(name: str, shape: list[int]) -> bool:
    if not _int8_linear(name, shape):
        return False
    if ".visual." in name or name.startswith("visual."):
        return False
    return int(shape[1]) % 32 == 0


def _write_tensor(handle, cursor: int, name: str, values: np.ndarray) -> tuple[int, dict[str, object]]:
    flat = _flatten(values)
    shape = [int(part) for part in flat.shape]
    if _q8_linear(name, shape):
        payload = pack_q8_0(flat)
        kind = "q8_0"
    elif _int8_linear(name, shape):
        payload = _int8_blob(flat)
        kind = "int8"
    else:
        payload = half_bytes(flat)
        kind = "f16"
    handle.write(payload)
    padded = align_up(len(payload)) - len(payload)
    if padded:
        handle.write(b"\x00" * padded)
    item = {
        "name": name,
        "dtype": kind,
        "shape": [int(part) for part in flat.shape],
        "offset": cursor,
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    print(name, flush=True)
    return cursor + align_up(len(payload)), item


def _pack_scan(src: Path, output: Path) -> tuple[dict, dict, dict, dict, dict]:
    hashes: dict[str, list[int]] = {}
    experts_dir = output / "experts"
    experts_dir.mkdir(exist_ok=True)
    offsets = np.zeros(LANGUAGE_EXPERTS, np.uint64)
    pending: dict[int, dict[str, np.ndarray]] = {}
    packed_layers: dict[int, Path] = {}
    ngram_parts: dict[int, Path] = {}
    spill = output / "spill"
    spill.mkdir(exist_ok=True)
    resident_written: list[dict[str, object]] = []
    vision_written: list[dict[str, object]] = []
    resident_cursor = 0
    vision_cursor = 0
    with (output / "resident.bin").open("wb") as resident, (output / "vision.bin").open("wb") as vision:
        for name, dtype, _shape, values in _scan(src):
            role = _role(name)
            if role == "mtp":
                continue
            if role == "hash":
                hashes[name.rsplit(".", 1)[-1]] = [int(item) for item in np.asarray(values).reshape(-1)]
                continue
            if role == "expert":
                layer = int(name.split(".layers.", 1)[1].split(".", 1)[0])
                slot = pending.setdefault(layer, {})
                slot["gate" if name.endswith("gate_up_proj") else "down"] = values
                if "gate" in slot and "down" in slot:
                    path = spill / f"expert-{layer:02d}.bin"
                    path.write_bytes(_pack_pair(slot["gate"], slot["down"], layer))
                    packed_layers[layer] = path
                    pending.pop(layer)
                continue
            if role == "ngram":
                shard = int(name.rsplit("shard_", 1)[1].split(".", 1)[0])
                if values.ndim != 2 or int(values.shape[1]) != 128:
                    message = f"{name} is not [rows, 128]"
                    raise ValueError(message)
                path = spill / f"ngram-{shard:03d}.bin"
                path.write_bytes(half_bytes(values))
                ngram_parts[shard] = path
                print(f"ngram {name}", flush=True)
                continue
            if role == "vision":
                vision_cursor, item = _write_tensor(vision, vision_cursor, name, values)
                vision_written.append(item)
                continue
            if dtype == "I64":
                continue
            resident_cursor, item = _write_tensor(resident, resident_cursor, name, values)
            resident_written.append(item)
    if pending:
        message = "expert gate and down tensors did not pair"
        raise RuntimeError(message)
    expert_cursor = 0
    with (experts_dir / "images.bin").open("wb") as handle:
        for layer in range(LAYERS):
            path = packed_layers.get(layer)
            if path is None:
                message = f"layer {layer} experts are missing"
                raise RuntimeError(message)
            blob = path.read_bytes()
            for index in range(EXPERTS):
                offsets[layer * EXPERTS + index] = expert_cursor + index * INT4_IMAGE
            handle.write(blob)
            expert_cursor += len(blob)
    offsets.tofile(experts_dir / "offsets.bin")
    rows = 0
    with (output / "ngram.bin").open("wb") as handle:
        for shard in sorted(ngram_parts):
            blob = ngram_parts[shard].read_bytes()
            handle.write(blob)
            rows += len(blob) // NGRAM_HALF_STRIDE
    shutil.rmtree(spill, ignore_errors=True)
    experts = {"bytes": expert_cursor, "count": LANGUAGE_EXPERTS, "image": INT4_IMAGE}
    resident_meta = {"bytes": resident_cursor, "tensors": resident_written}
    vision_meta = {"bytes": vision_cursor, "tensors": vision_written}
    ngram = {"bytes": rows * NGRAM_HALF_STRIDE, "rows": rows, "stride": NGRAM_HALF_STRIDE}
    return resident_meta, vision_meta, experts, ngram, hashes


def pack_ngram_i8(blob: bytes) -> bytes:
    """Pack fp16 n-gram rows as int8 codes and one fp32 scale per 128 values."""
    if len(blob) % NGRAM_HALF_STRIDE:
        message = "fp16 n-gram bytes are not a whole number of rows"
        raise ValueError(message)
    values = np.frombuffer(blob, dtype=np.float16).astype(np.float32).reshape(-1, 128)
    peak = np.max(np.abs(values), axis=1)
    scale = np.where(peak > 0.0, peak / 127.0, 0.0).astype(np.float32)
    inv = np.zeros_like(scale)
    np.divide(1.0, scale, out=inv, where=scale > 0.0)
    codes = np.clip(np.rint(values * inv[:, None]), -127, 127).astype(np.int8)
    packed = np.empty((values.shape[0], NGRAM_STRIDE), dtype=np.uint8)
    packed[:, :4] = scale.view(np.uint8).reshape(-1, 4)
    packed[:, 4:] = codes.view(np.uint8)
    return packed.tobytes()


def rewrite_resident_q8(folder: Path) -> Path:
    """Rewrite leftover fp16 language linears in an existing pack to Q8_0."""
    folder = Path(folder)
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    source = folder / "resident.bin"
    dest = folder / "resident-q8.bin"
    written: list[dict[str, object]] = []
    cursor = 0
    with source.open("rb") as reader, dest.open("wb") as writer:
        for item in manifest["resident"]["tensors"]:
            name = str(item["name"])
            shape = [int(part) for part in item["shape"]]
            offset = int(item["offset"])
            nbytes = int(item["bytes"])
            reader.seek(offset)
            blob = reader.read(nbytes)
            if len(blob) != nbytes:
                message = f"{name} is truncated"
                raise RuntimeError(message)
            kind = str(item["dtype"])
            if kind == "f16" and _q8_linear(name, shape):
                weight = np.frombuffer(blob, dtype=np.float16).astype(np.float32).reshape(shape)
                blob = pack_q8_0(weight)
                kind = "q8_0"
            writer.write(blob)
            padded = align_up(len(blob)) - len(blob)
            if padded:
                writer.write(b"\x00" * padded)
            written.append(
                {
                    "name": name,
                    "dtype": kind,
                    "shape": shape,
                    "offset": cursor,
                    "bytes": len(blob),
                    "sha256": hashlib.sha256(blob).hexdigest(),
                }
            )
            cursor += align_up(len(blob))
    backup = folder / "resident-f16.bin"
    if backup.exists():
        backup.unlink()
    source.replace(backup)
    dest.replace(source)
    manifest["resident"] = {"bytes": cursor, "tensors": written}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return folder


def rewrite_ngram_i8(folder: Path) -> Path:
    """Rewrite an existing fp16 n-gram table to int8 rows."""
    folder = Path(folder)
    source = folder / "ngram.bin"
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    stride = int(manifest["ngram"]["stride"])
    if stride == NGRAM_STRIDE:
        return folder
    if stride != NGRAM_HALF_STRIDE:
        message = "n-gram table is neither fp16 nor int8"
        raise ValueError(message)
    dest = folder / "ngram-i8.bin"
    rows = 0
    with source.open("rb") as reader, dest.open("wb") as writer:
        while True:
            blob = reader.read(NGRAM_HALF_STRIDE * 65536)
            if not blob:
                break
            writer.write(pack_ngram_i8(blob))
            rows += len(blob) // NGRAM_HALF_STRIDE
    backup = folder / "ngram-f16.bin"
    if backup.exists():
        backup.unlink()
    source.replace(backup)
    dest.replace(source)
    manifest["ngram"] = {"bytes": rows * NGRAM_STRIDE, "rows": rows, "stride": NGRAM_STRIDE}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return folder


def _copy_sidecar(src: Path, dest: Path) -> None:
    for name in _TOKENIZER:
        path = src / name
        if path.is_file():
            shutil.copy2(path, dest / name)
            continue
        compat = src / "tokenizer-compat" / name
        if compat.is_file():
            shutil.copy2(compat, dest / name)


def _publish(path: Path, body: dict) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(body))
    temporary.replace(path)


def _preserve(name: str) -> None:
    from favlo.registry import load_registry, save_registry
    from qwen4_35b_a3b.portable.sampling import PRESERVE_THINKING

    data = load_registry()
    row = data["models"][name]
    row["preserve_thinking"] = PRESERVE_THINKING
    save_registry(data)
