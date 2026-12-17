"""Rewrite fp4 routed experts with GPTQ and FOEM.

The sequences are the shared corpus. Each language layer prefills those
sequences on the packed record, accumulates the gate input Gram and one down
Gram per expert, then replaces that layer's fp4 images. fp8 experts stay
round-to-nearest. The next layer sees the replaced codes. The MTP block stays
on the round-to-nearest fp4 pack.
"""

from __future__ import annotations

import gc
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from qwen4_35b_a3b.portable.codec import bf16_bytes_to_fp32, quantize_rows
from qwen4_35b_a3b.portable.gptq import (
    BETA,
    calibration_sequences,
    foem_fp4,
    image_bytes,
    load_progress,
    relative_error,
    store_progress,
)
from qwen4_35b_a3b.portable.quantize import (
    EXPERT_COUNT,
    LANGUAGE_LAYERS,
    _expert_planes,
    _image_span,
    _worker_count,
)
from qwen4_35b_a3b.portable.source import Shard

_HIDDEN = 2048
_MID = 512


class LayerGrams:
    """One gate Gram and one down Gram for each expert in a layer."""

    def __init__(self, layer: int) -> None:
        self.layer = layer
        self.gate = np.zeros((EXPERT_COUNT, _HIDDEN, _HIDDEN), np.float32)
        self.down = np.zeros((EXPERT_COUNT, _MID, _MID), np.float32)
        self.tokens = np.zeros(EXPERT_COUNT, np.int64)

    def capture(self, work, layer: int, count: int) -> None:
        del count
        if layer != self.layer:
            return
        counts = np.frombuffer(work.route_counts.contents().as_buffer(EXPERT_COUNT * 4), dtype=np.uint32).copy()
        bins = np.frombuffer(work.bins.contents().as_buffer(512 * 4), dtype=np.uint32).copy()
        gather = _matrix(work.gather, _HIDDEN)
        mid = _matrix(work.mid, _MID)
        for expert in range(EXPERT_COUNT):
            rows = int(counts[expert])
            if rows < 1:
                continue
            src = int(bins[256 + expert])
            base = int(bins[expert])
            hidden = gather[src : src + rows]
            activated = mid[base : base + rows]
            self.gate[expert] += hidden.T @ hidden
            self.down[expert] += activated.T @ activated
            self.tokens[expert] += rows


def _half(handle, count: int) -> np.ndarray:
    view = handle.contents().as_buffer(count * 2)
    return np.frombuffer(view, dtype=np.float16, count=count).astype(np.float32)


def _matrix(handle, width: int) -> np.ndarray:
    count = handle.length() // 2
    count -= count % width
    return _half(handle, count).reshape(-1, width)


def rewrite_fp4(record: Path, src: Path) -> None:
    """Replace fp4 expert images in a finished pack. fp8 images stay."""
    record = record.expanduser().resolve()
    src = src.expanduser().resolve()
    manifest_path = record / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("fp4") == "gptq-foem":
        print("gptq-foem", flush=True)
        return
    if not manifest.get("complete"):
        message = "gptq-foem rewrites a finished pack"
        raise RuntimeError(message)
    sequences = calibration_sequences(record if (record / "tokenizer.json").is_file() else src)
    progress = record / "foem_progress.json"
    done = load_progress(progress)
    catalog = _catalog(src)
    paths = {name: item[0] for name, item in catalog.items()}
    planes = _expert_planes(catalog)
    runtime = _open_runtime(record)
    try:
        engine = _engine(runtime)
        for slot, key, gate_name, down_name in planes:
            if slot >= LANGUAGE_LAYERS or slot in done or key.startswith("mtp."):
                continue
            print(f"calibrate layer {slot}", flush=True)
            grams = _capture(engine, sequences, slot)
            rows = _rewrite_layer(
                engine,
                record,
                slot,
                paths[gate_name],
                gate_name,
                paths[down_name],
                down_name,
                grams,
            )
            _store_errors(record / "foem_error.json", slot, rows)
            done.add(slot)
            store_progress(progress, done)
            del grams
            gc.collect()
            print(f"foem layer {slot}", flush=True)
    finally:
        _close_runtime(runtime)
    manifest = json.loads(manifest_path.read_text())
    manifest["fp4"] = "gptq-foem"
    manifest["quantization_beta"] = BETA
    temporary = manifest_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temporary, manifest_path)
    print("gptq-foem", flush=True)


def _catalog(src: Path):
    from qwen4_35b_a3b.portable.quantize import _catalog as catalog

    return catalog(src)


def _open_runtime(record: Path):
    from qwen4_35b_a3b.portable import Qwen4Pipeline

    return Qwen4Pipeline().open_runtime(record, owner="qwen4_35b_a3b:calibrate", kv_cache="half")


def _engine(runtime):
    from qwen4_35b_a3b.portable.turn import _engine as open_engine

    return open_engine(runtime)


def _close_runtime(runtime) -> None:
    engine = getattr(runtime, "engine", None)
    if engine is not None:
        engine.expert_grams = None
    runtime.close()


def _capture(engine, sequences: list[list[int]], layer: int) -> LayerGrams:
    grams = LayerGrams(layer)
    engine.expert_grams = grams
    try:
        for index, ids in enumerate(sequences):
            engine.prefill(ids)
            print(f"prefill {index + 1}/{len(sequences)} layer {layer}", flush=True)
    finally:
        engine.expert_grams = None
    return grams


def _rewrite_layer(
    engine,
    record: Path,
    slot: int,
    gate_path: Path,
    gate_name: str,
    down_path: Path,
    down_name: str,
    grams: LayerGrams,
) -> list[dict]:
    gate_shard = Shard(gate_path)
    down_shard = Shard(down_path) if down_path != gate_path else gate_shard
    images = record / "experts" / "images.bin"
    pending: list[tuple[int, int, np.ndarray, np.ndarray, bool]] = []
    rows: list[dict] = []
    try:
        with images.open("r+b") as handle:
            for index in range(EXPERT_COUNT):
                flat = slot * EXPERT_COUNT + index
                if int(engine.widths[flat]) != 4:
                    continue
                pending.append(
                    (
                        index,
                        flat,
                        _expert(gate_shard, gate_name, index),
                        _expert(down_shard, down_name, index),
                        int(grams.tokens[index]) > 0,
                    )
                )
                if len(pending) >= _worker_count():
                    rows.extend(_write_experts(engine, grams, handle, slot, pending))
                    pending = []
            if pending:
                rows.extend(_write_experts(engine, grams, handle, slot, pending))
            handle.flush()
            os.fsync(handle.fileno())
    finally:
        gate_shard.close()
        if down_shard is not gate_shard:
            down_shard.close()
    return rows


def _write_experts(engine, grams: LayerGrams, handle, slot: int, pending: list) -> list[dict]:
    from favlo.memory import memory as weights

    def pack(job: tuple[int, int, np.ndarray, np.ndarray, bool]) -> tuple[int, int, bytes, dict, dict]:
        index, flat, gate, down, live = job
        gate_blob, gate_error = _choose(gate, grams.gate[index], live=live)
        down_blob, down_error = _choose(down, grams.down[index], live=live)
        return index, flat, gate_blob + down_blob, gate_error, down_error

    gate_shape = pending[0][2].shape
    down_shape = pending[0][3].shape
    expected = _image_span(gate_shape[0], gate_shape[1], 4) + _image_span(down_shape[0], down_shape[1], 4)
    with ThreadPoolExecutor(max_workers=len(pending)) as pool:
        packed = list(pool.map(pack, pending))
    rows: list[dict] = []
    for index, flat, blob, gate_error, down_error in packed:
        if len(blob) != expected:
            message = f"layer {slot} expert {index} image is {len(blob)} bytes, span is {expected}"
            raise RuntimeError(message)
        offset = int(engine.offsets[flat])
        nxt = int(engine.offsets[flat + 1]) if flat + 1 < len(engine.offsets) else offset + len(blob)
        if nxt < offset + len(blob):
            message = f"layer {slot} expert {index} overruns the next image"
            raise RuntimeError(message)
        weights.store(engine.record.experts, offset, blob)
        handle.seek(offset)
        handle.write(blob)
        rows.append({"expert": index, "gate": gate_error, "down": down_error})
        if index % 32 == 0:
            print(f"foem layer {slot} expert {index}", flush=True)
    return rows


def _expert(shard: Shard, name: str, index: int) -> np.ndarray:
    dtype, shape, _start, _end = shard.meta(name)
    if len(shape) != 3:
        message = f"{name} is not an expert stack"
        raise ValueError(message)
    rows, width = int(shape[1]), int(shape[2])
    stride = rows * width * 2
    raw = shard.read_bytes(name, index * stride, stride)
    if dtype == "BF16":
        values = bf16_bytes_to_fp32(raw)
    elif dtype == "F16":
        values = np.frombuffer(raw, dtype="<f2").astype(np.float32)
    else:
        message = f"{name} has unsupported dtype {dtype}"
        raise ValueError(message)
    return values.reshape(rows, width)


def _choose(weight: np.ndarray, gram: np.ndarray, *, live: bool) -> tuple[bytes, dict]:
    """Return the image bytes and the output-error record for this plane."""
    nearest_codes, nearest_scales = quantize_rows(weight, 4)
    nearest = _split(nearest_codes, nearest_scales, weight.shape)
    nearest_blob = image_bytes(*nearest)
    if not live or float(np.trace(gram)) <= 0.0:
        return nearest_blob, {"nearest": None, "foem": None, "kept": "nearest"}
    sym = np.asarray(gram, dtype=np.float64)
    sym = (sym + sym.T) * 0.5
    try:
        packed, scales = foem_fp4(weight, sym, beta=BETA)
    except (RuntimeError, np.linalg.LinAlgError):
        base = relative_error(weight, *nearest, sym)
        return nearest_blob, {"nearest": _number(base), "foem": None, "kept": "nearest"}
    base = relative_error(weight, *nearest, sym)
    error = relative_error(weight, packed, scales, sym)
    record = {"nearest": _number(base), "foem": _number(error), "kept": "nearest"}
    if record["foem"] is None or record["nearest"] is None or error > base:
        return nearest_blob, record
    record["kept"] = "foem"
    return image_bytes(packed, scales), record


def _number(value: float) -> float | None:
    number = float(value)
    if not np.isfinite(number):
        return None
    return number


def _store_errors(path: Path, slot: int, rows: list[dict]) -> None:
    """Append one layer's plane errors. ``nearest`` and ``foem`` are output error."""
    body: dict = {"beta": BETA, "metric": "tr(E H E^T)/tr(W H W^T)", "layers": {}}
    if path.is_file():
        loaded = json.loads(path.read_text())
        if isinstance(loaded, dict):
            body = loaded
    layers = body.setdefault("layers", {})
    layers[str(slot)] = sorted(rows, key=lambda row: int(row["expert"]))
    body["beta"] = BETA
    body["metric"] = "tr(E H E^T)/tr(W H W^T)"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(body))
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    best = 0.0
    where = ""
    for row in rows:
        for plane in ("gate", "down"):
            item = row[plane]
            nearest = item.get("nearest")
            foem = item.get("foem")
            if item.get("kept") != "foem" or nearest is None or foem is None:
                continue
            drop = float(nearest) - float(foem)
            if drop > best:
                best = drop
                where = f"expert {row['expert']} {plane}"
    print(f"foem layer {slot} max reduction {best:.6f} {where}".rstrip(), flush=True)


def _split(codes: np.ndarray, scales: np.ndarray, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    rows, width = shape
    return codes.reshape(rows, width // 2), scales.reshape(rows, width // 32)

