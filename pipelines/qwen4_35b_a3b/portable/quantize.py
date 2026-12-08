"""Pack a Qwen4 BF16 checkout into sequential SSD files.

Routed experts are fp4, except the ``--expert-fp8`` share stored as fp8.
The default share is the worst fp4 restoration. ``--promote firing`` ranks
the same count by hits in a firing log. The n-gram table is fp8 with the
scale bytes beside each row. Language projections are fp8, one E8M0 scale
per 32 values along K. The embedding, the shared-expert gate, the indexer,
and the remaining vectors stay fp16. ``pread`` opens ``resident.bin`` and
``experts.bin`` as one forward scan.
"""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import numpy as np

from favlo.registry import models_dir, register_quantized
from qwen4_35b_a3b.portable.codec import (
    ALIGN,
    align_up,
    fp32_to_fp16_bytes,
    quantize_rows,
    relative_rms,
    restore_rows,
)
from qwen4_35b_a3b.portable.layout import NGRAM_STRIDE
from qwen4_35b_a3b.portable.source import Shard

PIPELINE = "qwen4_35b_a3b"
EXPERT_COUNT = 256
LANGUAGE_LAYERS = 40


def _role(name: str) -> str:
    if "ngram_embedding.shard_" in name:
        return "ngram"
    if name.endswith("layer_multipliers") or "ngram_heads_offsets" in name:
        return "hash"
    if "ngram_heads_vocab_sizes" in name:
        return "hash"
    if ".mlp.experts." in name:
        return "expert"
    if ".visual." in name or name.startswith("visual."):
        return "vision"
    if name.startswith("mtp.") or ".mtp." in name:
        return "mtp"
    return "resident"


def _shard_index(name: str) -> int:
    return int(name.rsplit("shard_", 1)[1].split(".", 1)[0])


def _expert_key(name: str) -> str:
    return name.split(".mlp.experts.", 1)[0]


def _expert_order(key: str) -> tuple[int, int]:
    layer = int(key.rsplit(".", 1)[-1])
    return (1 if key.startswith("mtp.") else 0, layer)


def discover(src: Path) -> list[Path]:
    index = src / "model.safetensors.index.json"
    if index.is_file():
        payload = json.loads(index.read_text())
        names = sorted(set(payload["weight_map"].values()))
        return [src / name for name in names]
    return sorted(path for path in src.glob("*.safetensors") if path.name != "edit.safetensors")


def _catalog(src: Path) -> dict[str, tuple[Path, str, list[int]]]:
    found: dict[str, tuple[Path, str, list[int]]] = {}
    for path in discover(src):
        shard = Shard(path)
        try:
            for name in shard.tensors():
                dtype, shape, _start, _end = shard.meta(name)
                found[name] = (path, dtype, shape)
        finally:
            shard.close()
    return found


def _paths(catalog: dict[str, tuple[Path, str, list[int]]]) -> dict[str, Path]:
    return {name: item[0] for name, item in catalog.items()}


def fp8_expert_count(total: int, percent: int) -> int:
    return (total * int(percent)) // 100


def _expert_planes(
    catalog: dict[str, tuple[Path, str, list[int]]],
) -> list[tuple[int, str, str, str]]:
    layers: dict[str, dict[str, str]] = {}
    for name in catalog:
        if _role(name) != "expert":
            continue
        kind = "gate_up" if name.endswith("gate_up_proj") else "down"
        layers.setdefault(_expert_key(name), {})[kind] = name
    ordered = sorted(layers, key=_expert_order)
    rows = []
    for slot, key in enumerate(ordered):
        rows.append((slot, key, layers[key]["gate_up"], layers[key]["down"]))
    return rows


def _plane_scores(stack: np.ndarray) -> np.ndarray:
    experts, rows, width = stack.shape
    flat = stack.reshape(experts * rows, width)
    codes, scales = quantize_rows(flat, 4)
    restored = restore_rows(codes, scales, flat.shape[0], width, 4).reshape(experts, rows, width)
    scores = np.empty(experts, np.float64)
    for index in range(experts):
        scores[index] = relative_rms(stack[index], restored[index])
    return scores


def _write_aligned(handle, payload: bytes) -> int:
    handle.write(payload)
    padded = align_up(len(payload)) - len(payload)
    if padded:
        handle.write(b"\x00" * padded)
    return len(payload)


def _pack_matrix(values: np.ndarray, bits: int) -> bytes:
    codes, scales = quantize_rows(values, bits)
    return codes.tobytes() + scales.tobytes()


def hit_matrix(path: Path) -> np.ndarray:
    """Sum prefill and decode hits. Shape is ``(40, 256)``."""
    totals = np.zeros((LANGUAGE_LAYERS, EXPERT_COUNT), np.uint64)
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        rows = db.execute(
            "SELECT layer, prefill, decode FROM layer_hits "
            "JOIN request ON request.id = layer_hits.request_id "
            "WHERE request.complete = 1"
        )
        for layer, prefill, decode in rows:
            if layer < 0 or layer >= LANGUAGE_LAYERS:
                continue
            both = np.frombuffer(prefill, dtype=np.uint32).astype(np.uint64)
            both += np.frombuffer(decode, dtype=np.uint32).astype(np.uint64)
            if both.size != EXPERT_COUNT:
                message = f"layer {layer} hit vector length {both.size} is not {EXPERT_COUNT}"
                raise ValueError(message)
            totals[int(layer)] += both
    finally:
        db.close()
    return totals


def promote_hits(
    planes: list[tuple[int, str, str, str]],
    count: int,
    hits: np.ndarray,
) -> set[tuple[int, int]]:
    """Highest hits. An equal count keeps the lower layer, then the lower index.

    The MTP block is not in the log, so those experts score zero.
    """
    ranked: list[tuple[int, int, int]] = []
    for slot, key, _gate, _down in planes:
        language = not key.startswith("mtp.")
        layer = int(key.rsplit(".", 1)[-1])
        for index in range(EXPERT_COUNT):
            total = 0
            if language and 0 <= layer < hits.shape[0]:
                total = int(hits[layer, index])
            ranked.append((total, slot, index))
    ranked.sort(key=lambda item: (-item[0], item[1], item[2]))
    return {(slot, index) for _hits, slot, index in ranked[:count]}


def quantize(
    src: Path,
    output: Path,
    *,
    expert_fp8: int = 20,
    promote: str = "error",
    firing: Path | None = None,
    alias: str | None = PIPELINE,
) -> Path:
    """Write the pack and register it. ``src`` is the BF16 snapshot."""
    if not 0 <= expert_fp8 <= 100:
        message = "expert fp8 percent must be from 0 through 100"
        raise ValueError(message)
    if promote not in {"error", "firing"}:
        message = "promote must be error or firing"
        raise ValueError(message)
    catalog = _catalog(src)
    located = _paths(catalog)
    planes = _expert_planes(catalog)
    total = len(planes) * EXPERT_COUNT
    promote_count = fp8_expert_count(total, expert_fp8)
    needed = _estimate_bytes(catalog, promote_count, total)
    output.parent.mkdir(parents=True, exist_ok=True)
    free = free_bytes(output)
    if free < needed:
        message = f"need {needed / 1024**3:.1f} GiB free, {free / 1024**3:.1f} GiB free"
        raise OSError(message)
    output.mkdir(parents=True, exist_ok=True)
    if promote == "firing":
        if firing is None:
            message = "firing promote needs a firing log"
            raise ValueError(message)
        chosen = promote_hits(planes, promote_count, hit_matrix(firing))
    else:
        scores = _score_pass(located, planes)
        chosen = _promote(scores, promote_count)
    manifest = _write_pass(located, planes, chosen, output, expert_fp8)
    manifest["promote"] = promote
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    _copy_tokenizer(src, output)
    register_quantized(
        output.name,
        source=src,
        alias=alias,
        directory=output,
        pipeline=PIPELINE,
        runtime="portable",
        kv_cache="half",
    )
    record_preserve_thinking(output.name)
    return output


def record_preserve_thinking(name: str, *, root: Path | None = None) -> None:
    """Write the template default. An omitted flag keeps earlier traces."""
    from favlo.registry import load_registry, save_registry
    from qwen4_35b_a3b.portable.sampling import PRESERVE_THINKING

    data = load_registry(root)
    row = data["models"][name]
    row["preserve_thinking"] = PRESERVE_THINKING
    save_registry(data, root)


def default_output(src: Path, expert_fp8: int) -> Path:
    stem = src.name
    if stem.startswith("models--"):
        stem = stem.split("--")[-1]
    label = "fp4" if expert_fp8 == 0 else ("fp8" if expert_fp8 == 100 else f"fp8-e{expert_fp8}")
    return models_dir() / f"{stem}-{label}"


def _score_pass(
    catalog: dict[str, Path], planes: list[tuple[int, str, str, str]]
) -> list[tuple[float, int, int]]:
    scored: list[tuple[float, int, int]] = []
    open_shards: dict[Path, Shard] = {}
    try:
        for slot, key, gate_name, down_name in planes:
            gate = _shard(open_shards, catalog[gate_name]).read_fp32(gate_name)
            down = _shard(open_shards, catalog[down_name]).read_fp32(down_name)
            combined = np.maximum(_plane_scores(gate), _plane_scores(down))
            for index, score in enumerate(combined):
                scored.append((float(score), slot, index))
            print(f"scored {key}", flush=True)
    finally:
        for shard in open_shards.values():
            shard.close()
    return scored


def _shard(cache: dict[Path, Shard], path: Path) -> Shard:
    shard = cache.get(path)
    if shard is None:
        shard = Shard(path)
        cache[path] = shard
    return shard


def _promote(scores: list[tuple[float, int, int]], count: int) -> set[tuple[int, int]]:
    ordered = sorted(scores, key=lambda item: item[0], reverse=True)
    return {(layer, index) for _score, layer, index in ordered[:count]}


def _estimate_bytes(
    catalog: dict[str, tuple[Path, str, list[int]]], promote: int, experts: int
) -> int:
    dense = 0
    ngram_rows = 0
    for name, (_path, dtype, shape) in catalog.items():
        role = _role(name)
        count = 1
        for part in shape:
            count *= int(part)
        if role == "ngram":
            ngram_rows += int(shape[0])
        elif role in {"resident", "vision", "mtp"} and dtype != "I64":
            dense += count + count // 32 if _fp8_projection(name, shape) else count * 2
    fp4 = experts - promote
    expert_bytes = promote * 3_244_032 + fp4 * 1_671_168
    table_bytes = ngram_rows * NGRAM_STRIDE
    return expert_bytes + table_bytes + dense + ALIGN * len(catalog)


def _write_pass(
    catalog: dict[str, Path],
    planes: list[tuple[int, str, str, str]],
    promoted: set[tuple[int, int]],
    output: Path,
    expert_fp8: int,
) -> dict[str, object]:
    resident, vision, mtp, hashes = _write_dense(catalog, output)
    experts = _write_experts(catalog, planes, promoted, output)
    ngram = _write_ngram(catalog, output)
    return {
        "complete": True,
        "layout": 1,
        "expert_fp8_percent": expert_fp8,
        "promoted_experts": len(promoted),
        "resident": resident,
        "vision": vision,
        "mtp": mtp,
        "experts": experts,
        "ngram": ngram,
        "hash": hashes,
        "pread_chunk": 8 * 1024 * 1024,
    }


def _write_dense(catalog: dict[str, Path], output: Path) -> tuple[dict, dict, dict, dict]:
    groups = {"resident": [], "vision": [], "mtp": []}
    hashes: dict[str, list[int]] = {}
    open_shards: dict[Path, Shard] = {}
    try:
        for name, path in sorted(catalog.items()):
            role = _role(name)
            if role in {"expert", "ngram"}:
                continue
            shard = _shard(open_shards, path)
            if role == "hash":
                values = [int(item) for item in shard.read_i64(name).reshape(-1)]
                hashes[name.rsplit(".", 1)[-1]] = values
                continue
            values = shard.read_fp32(name)
            shape = [int(part) for part in values.shape]
            if _fp8_projection(name, shape):
                codes, scales = quantize_rows(values, 8)
                payload = codes.tobytes() + scales.tobytes()
                stored = "fp8"
            else:
                payload = fp32_to_fp16_bytes(values)
                stored = "f16"
            groups[role].append((name, shape, payload, stored))
            print(f"dense {name}", flush=True)
    finally:
        for shard in open_shards.values():
            shard.close()
    written = {}
    for role, tensors in groups.items():
        written[role] = _write_tensor_file(output / f"{role}.bin", tensors)
    return written["resident"], written["vision"], written["mtp"], hashes


def _fp8_projection(name: str, shape: list[int]) -> bool:
    """Language matrices other than the embedding, the gate, and the indexer."""
    if name.startswith(("model.visual.", "visual.", "mtp.")):
        return False
    if len(shape) != 2 or shape[0] % 4 or shape[1] % 128:
        return False
    skip = ("embed_tokens.weight", "shared_expert_gate.weight", "index_qk_proj.weight")
    return not any(part in name for part in skip)


def _write_tensor_file(
    path: Path, tensors: list[tuple[str, list[int], bytes, str]]
) -> dict[str, object]:
    records = []
    with path.open("wb") as handle:
        for name, shape, payload, dtype in tensors:
            offset = handle.tell()
            nbytes = _write_aligned(handle, payload)
            records.append(
                {
                    "name": name,
                    "shape": shape,
                    "dtype": dtype,
                    "offset": offset,
                    "bytes": nbytes,
                }
            )
        size = handle.tell()
    return {"bytes": size, "tensors": records}


def _write_experts(
    catalog: dict[str, Path],
    planes: list[tuple[int, str, str, str]],
    promoted: set[tuple[int, int]],
    output: Path,
) -> dict[str, object]:
    directory = output / "experts"
    directory.mkdir(exist_ok=True)
    widths = np.zeros(len(planes) * EXPERT_COUNT, np.uint8)
    offsets = np.zeros(len(planes) * EXPERT_COUNT, np.uint64)
    cursor = 0
    open_shards: dict[Path, Shard] = {}
    try:
        with (directory / "images.bin").open("wb") as handle:
            for slot, key, gate_name, down_name in planes:
                gate_stack = _shard(open_shards, catalog[gate_name]).read_fp32(gate_name)
                down_stack = _shard(open_shards, catalog[down_name]).read_fp32(down_name)
                for index in range(EXPERT_COUNT):
                    flat = slot * EXPERT_COUNT + index
                    bits = 8 if (slot, index) in promoted else 4
                    gate_image = _pack_matrix(gate_stack[index], bits)
                    down_image = _pack_matrix(down_stack[index], bits)
                    payload = gate_image + down_image
                    offsets[flat] = cursor
                    widths[flat] = bits
                    handle.write(payload)
                    cursor += len(payload)
                print(f"packed experts {key}", flush=True)
    finally:
        for shard in open_shards.values():
            shard.close()
    widths.tofile(directory / "widths.bin")
    offsets.tofile(directory / "offsets.bin")
    return {"bytes": cursor, "count": int(widths.size), "fp8": int(np.sum(widths == 8))}


def _write_ngram(catalog: dict[str, Path], output: Path) -> dict[str, object]:
    names = sorted((name for name in catalog if _role(name) == "ngram"), key=_shard_index)
    rows = 0
    open_shards: dict[Path, Shard] = {}
    try:
        with (output / "ngram.bin").open("wb") as handle:
            for name in names:
                shard = _shard(open_shards, catalog[name])
                values = shard.read_fp32(name)
                codes, scales = quantize_rows(values, 8)
                coded = codes.reshape(values.shape[0], values.shape[1])
                scaled = scales.reshape(values.shape[0], -1)
                for row_codes, row_scales in zip(coded, scaled, strict=True):
                    handle.write(row_codes.tobytes())
                    handle.write(row_scales.tobytes())
                rows += int(values.shape[0])
                print(f"ngram {name}", flush=True)
    finally:
        for shard in open_shards.values():
            shard.close()
    return {"bytes": rows * NGRAM_STRIDE, "rows": rows, "stride": NGRAM_STRIDE}


def _copy_tokenizer(src: Path, output: Path) -> None:
    import shutil

    for name in ("tokenizer.json", "tiktoken.model", "tokenizer_config.json"):
        path = src / name
        if path.is_file():
            shutil.copy2(path, output / name)
    compat = src / "tokenizer-compat" / "tokenizer.json"
    if compat.is_file() and not (output / "tokenizer.json").is_file():
        shutil.copy2(compat, output / "tokenizer.json")


def free_bytes(path: Path) -> int:
    target = path if path.exists() else path.parent
    return int(os.statvfs(target).f_bavail * os.statvfs(target).f_frsize)
