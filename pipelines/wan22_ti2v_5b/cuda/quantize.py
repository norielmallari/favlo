"""Pack the DiT as int8 and the umT5 encoder as int8 for the CUDA opening."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from favlo.registry import load_registry, models_dir, register_quantized, save_registry
from wan22_ti2v_5b.cuda.checkpoint import Umt5Zip, open_dit
from wan22_ti2v_5b.cuda.formats import pack_int8
from wan22_ti2v_5b.cuda.layout import LAYERS

_FOLDER = "Wan2.2-TI2V-5B-int8"
_INT4 = "Wan2.2-TI2V-5B-int4"
_UMT5 = ("google", "umt5-xxl-int8")
_STEMS = (
    ("patch", "patch_embedding"),
    ("text0", "text_embedding.0"),
    ("text2", "text_embedding.2"),
    ("time0", "time_embedding.0"),
    ("time2", "time_embedding.2"),
    ("time_proj", "time_projection.1"),
    ("head", "head.head"),
)
_PAIRS = (
    ("self_q", "self_attn.q"),
    ("self_k", "self_attn.k"),
    ("self_v", "self_attn.v"),
    ("self_o", "self_attn.o"),
    ("cross_q", "cross_attn.q"),
    ("cross_k", "cross_attn.k"),
    ("cross_v", "cross_attn.v"),
    ("cross_o", "cross_attn.o"),
    ("ffn0", "ffn.0"),
    ("ffn2", "ffn.2"),
)
_UMT5_MATRICES = (
    "attn.q.weight",
    "attn.k.weight",
    "attn.v.weight",
    "attn.o.weight",
    "ffn.gate.0.weight",
    "ffn.fc1.weight",
    "ffn.fc2.weight",
)


def _release_int4_alias(root: Path | None) -> None:
    data = load_registry(root)
    entry = data["models"].get(_INT4)
    if isinstance(entry, dict) and entry.get("alias") == "wan22_ti2v_5b":
        entry["alias"] = None
    media = data.get("media")
    if isinstance(media, dict):
        for key in ("t2v", "i2v"):
            if media.get(key) == _INT4:
                media[key] = _FOLDER
    save_registry(data, root)


def pack_dir(root: Path | None = None) -> Path:
    return models_dir(root) / _FOLDER


def umt5_dir(root: Path | None = None) -> Path:
    return models_dir(root).joinpath(*_UMT5)


def quantize_dit(weights: Path, vae: Path, root: Path | None = None) -> Path:
    archive = open_dit(weights)
    try:
        directory = pack_dir(root)
        directory.mkdir(parents=True, exist_ok=True)
        for name, stem in _STEMS:
            weight = archive.tensor(f"{stem}.weight")
            if name == "patch":
                weight = weight.reshape(weight.shape[0], -1)
            _save_linear(directory, name, weight, archive.tensor(f"{stem}.bias"))
        np.save(directory / "head_mod.npy", archive.tensor("head.modulation").reshape(2, -1).astype(np.float16))
        for index in range(LAYERS):
            _save_block(archive, directory / "blocks" / f"{index:02d}", index)
            print(f"block {index} int8", flush=True)
        manifest = {
            "layers": LAYERS,
            "gelu": "tanh",
            "quant": "int8",
            "vae": str(vae.resolve()),
            "fps": 24,
        }
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        _release_int4_alias(root)
        register_quantized(
            _FOLDER,
            source=weights.resolve() if weights.is_file() else weights.resolve(),
            alias="wan22_ti2v_5b",
            directory=directory,
            root=root,
            pipeline="wan22_ti2v_5b",
            runtime="portable",
            parts={"umt5": umt5_dir(root)},
        )
        print(_FOLDER, flush=True)
        return directory
    finally:
        archive.close()


def quantize_umt5(encoder: Path, tokenizer: Path, root: Path | None = None) -> Path:
    reader = Umt5Zip(encoder)
    try:
        directory = umt5_dir(root)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "embed.npy", reader.tensor("token_embedding.weight").astype(np.float16))
        np.save(directory / "norm.npy", reader.tensor("norm.weight").astype(np.float16))
        for layer in range(24):
            prefix = f"blocks.{layer}"
            np.save(directory / f"{prefix}.norm1.npy", reader.tensor(f"{prefix}.norm1.weight").astype(np.float16))
            np.save(directory / f"{prefix}.norm2.npy", reader.tensor(f"{prefix}.norm2.weight").astype(np.float16))
            np.save(
                directory / f"{prefix}.pos.npy",
                reader.tensor(f"{prefix}.pos_embedding.embedding.weight").astype(np.float16),
            )
            for suffix in _UMT5_MATRICES:
                codes, scales = pack_int8(reader.tensor(f"{prefix}.{suffix}"))
                np.savez(directory / f"{prefix}.{suffix}.npz", packed=codes, scales=scales)
                print(f"int8 {prefix}.{suffix}", flush=True)
        for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "spiece.model"):
            source = tokenizer / name
            if source.is_file():
                shutil.copy2(source, directory / name)
        (directory / "manifest.json").write_text(
            json.dumps({"weight": "int8"}) + "\n",
            encoding="utf-8",
        )
        data = load_registry(root)
        entry = data["models"].get(_FOLDER)
        if isinstance(entry, dict):
            parts = entry.get("parts")
            if not isinstance(parts, dict):
                parts = {}
                entry["parts"] = parts
            parts["umt5"] = str(directory)
            save_registry(data, root)
        print(directory, flush=True)
        return directory
    finally:
        reader.close()


def _save_block(archive, directory: Path, index: int) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "modulation.npy", archive.tensor(f"blocks.{index}.modulation").reshape(6, -1).astype(np.float16))
    np.save(directory / "norm3.npy", archive.tensor(f"blocks.{index}.norm3.weight").astype(np.float16))
    np.save(directory / "norm3.bias.npy", archive.tensor(f"blocks.{index}.norm3.bias").astype(np.float16))
    for stem in ("self_attn", "cross_attn"):
        for side in ("q", "k"):
            name = "self" if stem == "self_attn" else "cross"
            np.save(
                directory / f"{name}_norm_{side}.npy",
                archive.tensor(f"blocks.{index}.{stem}.norm_{side}.weight").astype(np.float16),
            )
    for filename, stem in _PAIRS:
        weight = archive.tensor(f"blocks.{index}.{stem}.weight")
        bias_name = f"blocks.{index}.{stem}.bias"
        bias = archive.tensor(bias_name) if bias_name in set(archive.keys()) else np.zeros(weight.shape[0], np.float32)
        codes, scales = pack_int8(weight)
        np.savez(
            directory / f"{filename}.npz",
            packed=codes,
            scales=scales,
            bias=np.ascontiguousarray(bias, dtype=np.float16),
            logical_k=np.int32(weight.shape[1]),
        )


def _save_linear(directory: Path, name: str, weight: np.ndarray, bias: np.ndarray) -> None:
    np.save(directory / f"{name}.npy", np.ascontiguousarray(weight, dtype=np.float16))
    np.save(directory / f"{name}.bias.npy", np.ascontiguousarray(bias, dtype=np.float16))
