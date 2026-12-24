"""Rewrite fp4 routed experts with GPTQ and FOEM.

``foem`` replays stored turns and folds each layer's Grams in memory. An
expert with a zero token count stays round-to-nearest. fp8 experts stay
round-to-nearest. The MTP block stays on the nearest pack.
"""

from __future__ import annotations

import json
import os
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from qwen4_35b_a3b.portable.codec import bf16_bytes_to_fp32, quantize_rows
from qwen4_35b_a3b.portable.gptq import (
    BETA,
    foem_fp4,
    image_bytes,
    relative_error,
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
    """One gate Gram and one down Gram for each expert in a layer.

    The worker is the only writer of those arrays until ``finish``. Blocks
    stay in arrival order so the float32 sum matches a serial add.
    """

    def __init__(self, layer: int) -> None:
        self.layer = layer
        self.gate = np.zeros((EXPERT_COUNT, _HIDDEN, _HIDDEN), np.float32)
        self.down = np.zeros((EXPERT_COUNT, _MID, _MID), np.float32)
        self.tokens = np.zeros(EXPERT_COUNT, np.int64)
        self._jobs: queue.SimpleQueue = queue.SimpleQueue()
        self._error: list[BaseException] = []
        self._thread = threading.Thread(
            target=fold_grams,
            args=(self.gate, self.down, self.tokens, self._jobs, self._error),
        )
        self._thread.start()

    def capture(self, work, layer: int, count: int) -> None:
        del count
        if layer != self.layer:
            return
        counts = np.frombuffer(work.route_counts.contents().as_buffer(EXPERT_COUNT * 4), dtype=np.uint32).copy()
        bins = np.frombuffer(work.bins.contents().as_buffer(512 * 4), dtype=np.uint32).copy()
        self._jobs.put(("prefill", counts, bins, _matrix(work.gather, _HIDDEN), _matrix(work.mid, _MID)))

    def decode(self, engine) -> None:
        hidden = _half(engine.keyr, _HIDDEN)
        pad = _half(engine.pad, 8 * 32 * _MID)
        ids = np.frombuffer(engine.pack.contents().as_buffer(32), dtype=np.uint32).copy()
        start = self.layer * EXPERT_COUNT
        widths = np.array(engine.widths[start : start + EXPERT_COUNT], copy=True)
        self._jobs.put(("decode", hidden, pad, ids, widths))

    def finish(self) -> None:
        if self._thread is None:
            return
        self._jobs.put(None)
        self._thread.join()
        self._thread = None
        if self._error:
            raise self._error[0]


def accumulate_grams(gate, down, tokens, counts, bins, gather, mid) -> None:
    """Add one sequence's routed rows. ``bins`` holds down bases, then gate rows."""
    experts = int(counts.shape[0])
    for expert in range(experts):
        rows = int(counts[expert])
        if rows < 1:
            continue
        src = int(bins[experts + expert])
        base = int(bins[expert])
        hidden = gather[src : src + rows]
        activated = mid[base : base + rows]
        gate[expert] += hidden.T @ hidden
        down[expert] += activated.T @ activated
        tokens[expert] += rows


def accumulate_decode(gate, down, tokens, hidden, pad, ids, widths) -> None:
    """Add one decode token's routed experts. Each slot is a 32-row pad group."""
    for slot, raw in enumerate(ids):
        expert = int(raw)
        if expert >= EXPERT_COUNT or int(widths[expert]) != 4:
            continue
        mid = pad[slot * 32 * _MID : slot * 32 * _MID + _MID]
        gate[expert] += np.outer(hidden, hidden)
        down[expert] += np.outer(mid, mid)
        tokens[expert] += 1


def fold_grams(gate, down, tokens, jobs: queue.SimpleQueue, error: list[BaseException]) -> None:
    """Apply queued blocks until the sentinel. Later blocks stay queued on failure."""
    while True:
        item = jobs.get()
        if item is None:
            return
        try:
            kind = item[0]
            if kind == "decode":
                accumulate_decode(gate, down, tokens, *item[1:])
            else:
                accumulate_grams(gate, down, tokens, *item[1:])
        except Exception as exc:
            error.append(exc)
            while True:
                rest = jobs.get()
                if rest is None:
                    return


def _half(handle, count: int) -> np.ndarray:
    view = handle.contents().as_buffer(count * 2)
    return np.frombuffer(view, dtype=np.float16, count=count).astype(np.float32)


def _matrix(handle, width: int) -> np.ndarray:
    count = handle.length() // 2
    count -= count % width
    return _half(handle, count).reshape(-1, width)


def rewrite_fp4(
    record: Path,
    src: Path,
    folder: str,
    root: Path | None = None,
    replay: int | None = None,
) -> None:
    """Replace fp4 expert images in a finished pack. fp8 images stay."""
    from qwen4_35b_a3b.portable.turns import foem_replay, load_turn, replay_turns

    record = record.expanduser().resolve()
    src = src.expanduser().resolve()
    manifest_path = record / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if not manifest.get("complete"):
        message = "foem rewrites a finished pack"
        raise RuntimeError(message)
    catalog = _catalog(src)
    paths = {name: item[0] for name, item in catalog.items()}
    planes = _expert_planes(catalog)
    widths = np.fromfile(record / "experts" / "widths.bin", dtype=np.uint8)
    offsets = np.fromfile(record / "experts" / "offsets.bin", dtype=np.uint64)
    limit = foem_replay(root) if replay is None else int(replay)
    stored = [load_turn(path) for path in replay_turns(folder, limit, root)]
    engine = None
    chat = None
    packed = None
    try:
        if stored:
            packed, engine, chat = _open_replay(record, manifest)
        for slot, key, gate_name, down_name in planes:
            if slot >= LANGUAGE_LAYERS or key.startswith("mtp."):
                continue
            if engine is None:
                grams = SimpleNamespace(gate=None, down=None, tokens=np.zeros(EXPERT_COUNT, np.int64))
            else:
                grams = LayerGrams(slot)
                _replay_layer(engine, chat, stored, grams)
                grams.finish()
            print(f"foem layer {slot}", flush=True)
            rows = _rewrite_layer(
                record,
                widths,
                offsets,
                slot,
                paths[gate_name],
                gate_name,
                paths[down_name],
                down_name,
                grams,
            )
            _store_errors(record / "foem_error.json", slot, rows)
            del grams
            if packed is not None:
                packed.reload_experts()
    finally:
        if packed is not None:
            packed.close()
    manifest = json.loads(manifest_path.read_text())
    manifest["fp4"] = "gptq-foem"
    manifest["quantization_beta"] = BETA
    temporary = manifest_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    from qwen4_35b_a3b.portable.layout import fsync_file

    fsync_file(temporary)
    os.replace(temporary, manifest_path)
    print("gptq-foem", flush=True)


def _open_replay(record: Path, manifest: dict):
    from qwen4_35b_a3b.metal41.engine import Engine
    from qwen4_35b_a3b.portable.chat import Chat
    from qwen4_35b_a3b.portable.quantize import kv_for_pack
    from qwen4_35b_a3b.portable.record import Record

    packed = Record(record, f"foem:{record.name}")
    engine = Engine(packed, kv_cache=kv_for_pack(int(manifest.get("expert_fp8_percent", 20))))
    return packed, engine, Chat(record)


def _replay_layer(engine, chat, turns: list[dict], grams: LayerGrams) -> None:
    from qwen4_35b_a3b.portable.vision import install

    engine.replay_grams = grams
    try:
        for turn in turns:
            prompt = list(turn["prompt"])
            vision: dict[int, bytes] = {}
            images = turn["images"]
            videos = turn["videos"]
            if images or videos:
                prompt, vision = install(
                    engine,
                    prompt,
                    images,
                    int(chat.ids["<|image_pad|>"]),
                    None,
                    videos=videos,
                    video_id=int(chat.ids["<|video_pad|>"]),
                    vision_start=int(chat.ids["<|vision_start|>"]),
                    vision_end=int(chat.ids["<|vision_end|>"]),
                    encode_text=lambda text: chat.piece(text, False),
                )
            engine.prefill(prompt, vision, start=0)
            for token in turn["decode"][:-1]:
                engine.apply(int(token))
            engine.finish_turn()
    finally:
        engine.replay_grams = None


def _catalog(src: Path):
    from qwen4_35b_a3b.portable.quantize import _catalog as catalog

    return catalog(src)


def _rewrite_layer(
    record: Path,
    widths: np.ndarray,
    offsets: np.ndarray,
    slot: int,
    gate_path: Path,
    gate_name: str,
    down_path: Path,
    down_name: str,
    grams,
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
                if int(widths[flat]) != 4:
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
                    rows.extend(_write_experts(offsets, grams, handle, slot, pending))
                    pending = []
            if pending:
                rows.extend(_write_experts(offsets, grams, handle, slot, pending))
            handle.flush()
            os.fsync(handle.fileno())
    finally:
        gate_shard.close()
        if down_shard is not gate_shard:
            down_shard.close()
    return rows


def _write_experts(offsets: np.ndarray, grams, handle, slot: int, pending: list) -> list[dict]:
    def pack(job: tuple[int, int, np.ndarray, np.ndarray, bool]) -> tuple[int, int, bytes, dict, dict]:
        index, flat, gate, down, live = job
        gate_gram = grams.gate[index] if live and grams.gate is not None else np.zeros((1, 1), np.float32)
        down_gram = grams.down[index] if live and grams.down is not None else np.zeros((1, 1), np.float32)
        gate_blob, gate_error = _choose(gate, gate_gram, live=live)
        down_blob, down_error = _choose(down, down_gram, live=live)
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
        offset = int(offsets[flat])
        nxt = int(offsets[flat + 1]) if flat + 1 < len(offsets) else offset + len(blob)
        if nxt < offset + len(blob):
            message = f"layer {slot} expert {index} overruns the next image"
            raise RuntimeError(message)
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
    from qwen4_35b_a3b.portable.layout import fsync_file

    fsync_file(temporary)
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

