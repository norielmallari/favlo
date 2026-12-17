"""Rewrite two Gated DeltaNet projections as fp4 with GPTQ and FOEM.

``linear_attn.in_proj_z`` and ``linear_attn.out_proj`` move to the fp4 grid.
``linear_attn.in_proj_qkv`` stays fp8. A pack whose manifest still marks
those two fp8 and fp16 keeps that plane. The sequences are the shared
corpus. Each language layer is measured from the activation state saved
after the previous layer. The Gram is the projection input: the hidden
state for ``in_proj_z``, and the gated output for ``out_proj``.
"""

from __future__ import annotations

import gc
import json
import os
import shutil
from pathlib import Path

import numpy as np

from qwen4_35b_a3b.portable.calibrate import _choose, _close_runtime, _engine, _open_runtime, _replay
from qwen4_35b_a3b.portable.codec import align_up, quantize_rows
from qwen4_35b_a3b.portable.gptq import BETA, calibration_sequences, load_progress, store_progress
from qwen4_35b_a3b.portable.quantize import LANGUAGE_LAYERS, gdn_fp4_name, gdn_layer
from qwen4_35b_a3b.portable.source import Shard

_HIDDEN = 2048
_GATED = 4096
_COPY = 8 * 1024 * 1024


def accumulate_gdn(
    hidden_gram: np.ndarray,
    y_gram: np.ndarray,
    hidden: np.ndarray,
    gated: np.ndarray,
) -> None:
    """Add one sequence. ``hidden`` is the ``in_proj_z`` input and ``gated`` is the ``out_proj`` input."""
    hidden_gram += hidden.T @ hidden
    y_gram += gated.T @ gated


class GdnGrams:
    """One hidden Gram and one gated-output Gram for a Gated DeltaNet layer."""

    def __init__(self, layer: int) -> None:
        self.layer = layer
        self.hidden = np.zeros((_HIDDEN, _HIDDEN), np.float32)
        self.y = np.zeros((_GATED, _GATED), np.float32)
        self.tokens = 0

    def capture(self, work, layer: int, count: int) -> None:
        if layer != self.layer:
            return
        hidden = _activation(work.hidden, _HIDDEN, count)
        gated = _activation(work.y, _GATED, count)
        accumulate_gdn(self.hidden, self.y, hidden, gated)
        self.tokens += int(count)


def rewrite_gdn_fp4(record: Path, src: Path) -> None:
    """Repack the two projections as fp4, then replace each with GPTQ and FOEM."""
    record = record.expanduser().resolve()
    src = src.expanduser().resolve()
    manifest_path = record / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("gdn_fp4") == "gptq-foem":
        print("gdn-fp4", flush=True)
        return
    if not manifest.get("complete"):
        message = "gdn fp4 rewrites a finished pack"
        raise RuntimeError(message)
    if manifest.get("gdn_fp4") != "nearest":
        _repack_nearest(record, src, manifest)
        manifest = json.loads(manifest_path.read_text())
    sequences = calibration_sequences(record if (record / "tokenizer.json").is_file() else src)
    progress = record / "gdn_progress.json"
    done = load_progress(progress)
    state_dir = record / "gdn_state"
    state_dir.mkdir(parents=True, exist_ok=True)
    catalog = _catalog(src)
    runtime = _open_runtime(record)
    try:
        engine = _engine(runtime)
        for slot in range(LANGUAGE_LAYERS):
            phase = _read_phase(record)
            if int(phase.get("layer", -1)) == slot and phase.get("phase") == "rewritten":
                print(f"replay layer {slot}", flush=True)
                engine.gdn_grams = None
                _replay(engine, sequences, slot, state_dir, rewritten=True)
                done.add(slot)
                store_progress(progress, done)
                _write_phase(record, slot, "done")
                print(f"gdn layer {slot}", flush=True)
                continue
            if slot in done:
                continue
            if gdn_layer(slot):
                print(f"calibrate layer {slot}", flush=True)
                grams = _capture(engine, sequences, slot, state_dir)
                rows = _rewrite_layer(engine, record, catalog, slot, grams)
                _store_errors(record / "gdn_error.json", slot, rows)
                _write_phase(record, slot, "rewritten")
                del grams
                gc.collect()
            else:
                print(f"replay layer {slot}", flush=True)
            engine.gdn_grams = None
            _replay(engine, sequences, slot, state_dir, rewritten=False)
            done.add(slot)
            store_progress(progress, done)
            _write_phase(record, slot, "done")
            print(f"gdn layer {slot}", flush=True)
    finally:
        _close_runtime(runtime)
    shutil.rmtree(state_dir, ignore_errors=True)
    manifest = json.loads(manifest_path.read_text())
    manifest["gdn_fp4"] = "gptq-foem"
    manifest["quantization_beta"] = BETA
    _write_json(manifest_path, manifest)
    print("gdn-fp4", flush=True)


def _catalog(src: Path):
    from qwen4_35b_a3b.portable.quantize import _catalog as catalog

    return catalog(src)


def _repack_nearest(record: Path, src: Path, manifest: dict) -> None:
    """Copy ``resident.bin``, storing the two projections as nearest fp4."""
    sidecar = record / "gdn_layout.json"
    resident = record / "resident.bin"
    if sidecar.is_file():
        layout = json.loads(sidecar.read_text())
        if resident.is_file() and resident.stat().st_size == int(layout["bytes"]):
            _adopt(record, manifest, layout)
            return
    print("repack resident", flush=True)
    catalog = _catalog(src)
    nxt = record / "resident.bin.next"
    written: list[dict] = []
    fd = os.open(resident, os.O_RDONLY)
    try:
        with nxt.open("wb") as handle:
            for item in manifest["resident"]["tensors"]:
                name = str(item["name"])
                if gdn_fp4_name(name):
                    payload = _fp4_payload(_matrix(catalog, name))
                    dtype = "fp4"
                else:
                    payload = _read_span(fd, int(item["offset"]), int(item["bytes"]))
                    dtype = item["dtype"]
                offset = handle.tell()
                handle.write(payload)
                pad = align_up(len(payload)) - len(payload)
                if pad:
                    handle.write(b"\x00" * pad)
                written.append(
                    {
                        "name": name,
                        "shape": item["shape"],
                        "dtype": dtype,
                        "offset": offset,
                        "bytes": len(payload),
                    }
                )
            handle.flush()
            os.fsync(handle.fileno())
    finally:
        os.close(fd)
    layout = {"bytes": nxt.stat().st_size, "tensors": written}
    _write_json(sidecar, layout)
    os.replace(nxt, resident)
    _adopt(record, manifest, layout)


def _adopt(record: Path, manifest: dict, layout: dict) -> None:
    manifest["resident"] = {"bytes": int(layout["bytes"]), "tensors": layout["tensors"]}
    manifest["gdn_fp4"] = "nearest"
    _write_json(record / "manifest.json", manifest)
    sidecar = record / "gdn_layout.json"
    if sidecar.is_file():
        sidecar.unlink()
    print("resident fp4", flush=True)


def _fp4_payload(matrix: np.ndarray) -> bytes:
    rows, width = (int(matrix.shape[0]), int(matrix.shape[1]))
    if width % 256:
        message = f"fp4 width {width} is not a multiple of 256"
        raise ValueError(message)
    codes, scales = quantize_rows(matrix, 4)
    payload = codes.tobytes() + scales.tobytes()
    expect = rows * (width // 2) + rows * (width // 32)
    if len(payload) != expect:
        message = f"fp4 payload is {len(payload)} bytes, span is {expect}"
        raise RuntimeError(message)
    return payload


def _matrix(catalog, name: str) -> np.ndarray:
    path = catalog[name][0]
    shard = Shard(path)
    try:
        return shard.read_fp32(name)
    finally:
        shard.close()


def _read_span(fd: int, offset: int, nbytes: int) -> bytes:
    parts = []
    remain = int(nbytes)
    pos = int(offset)
    while remain:
        chunk = min(remain, _COPY)
        data = os.pread(fd, chunk, pos)
        if len(data) != chunk:
            message = f"resident read at {pos} returned {len(data)} of {chunk}"
            raise RuntimeError(message)
        parts.append(data)
        pos += chunk
        remain -= chunk
    return b"".join(parts)


def _capture(engine, sequences: list[list[int]], layer: int, state_dir: Path) -> GdnGrams:
    from qwen4_35b_a3b.metal41.chunk import load_state, run_span, save_state

    grams = GdnGrams(layer)
    try:
        for index, ids in enumerate(sequences):
            before = state_dir / f"{index}.before"
            engine.gdn_grams = None
            if not before.is_file():
                run_span(engine, ids, 0, layer, embed=True)
                save_state(engine, before, len(ids))
            else:
                load_state(engine, before)
            engine.gdn_grams = grams
            run_span(engine, ids, layer, layer + 1, embed=False)
            print(f"prefill {index + 1}/{len(sequences)} layer {layer}", flush=True)
    finally:
        engine.gdn_grams = None
    return grams


def _rewrite_layer(engine, record: Path, catalog, slot: int, grams: GdnGrams) -> dict:
    from favlo.memory import memory as weights

    prefix = f"model.language_model.layers.{slot}."
    rows = {}
    resident = record / "resident.bin"
    with resident.open("r+b") as handle:
        for stem, gram, key in (
            ("linear_attn.in_proj_z.weight", grams.hidden, "z"),
            ("linear_attn.out_proj.weight", grams.y, "out"),
        ):
            name = prefix + stem
            weight = _matrix(catalog, name)
            blob, error = _choose(weight, gram, live=grams.tokens > 0)
            item = engine.tensors[name]
            if len(blob) != int(item["bytes"]) or item.get("dtype") != "fp4":
                message = f"{name} image is {len(blob)} bytes, span is {item.get('bytes')}"
                raise RuntimeError(message)
            offset = int(item["offset"])
            weights.store(engine.record.resident, offset, blob)
            handle.seek(offset)
            handle.write(blob)
            rows[key] = error
        handle.flush()
        os.fsync(handle.fileno())
    return rows


def _activation(handle, width: int, count: int) -> np.ndarray:
    view = handle.contents().as_buffer(count * width * 2)
    values = np.frombuffer(view, dtype=np.float16, count=count * width)
    return values.astype(np.float32).reshape(count, width)


def _phase_path(record: Path) -> Path:
    return record / "gdn_phase.json"


def _read_phase(record: Path) -> dict:
    path = _phase_path(record)
    if not path.is_file():
        return {}
    body = json.loads(path.read_text())
    if not isinstance(body, dict):
        return {}
    return body


def _write_phase(record: Path, layer: int, phase: str) -> None:
    _write_json(_phase_path(record), {"layer": layer, "phase": phase})


def _store_errors(path: Path, slot: int, rows: dict) -> None:
    body: dict = {"beta": BETA, "metric": "tr(E H E^T)/tr(W H W^T)", "layers": {}}
    if path.is_file():
        loaded = json.loads(path.read_text())
        if isinstance(loaded, dict):
            body = loaded
    layers = body.setdefault("layers", {})
    layers[str(slot)] = rows
    body["beta"] = BETA
    body["metric"] = "tr(E H E^T)/tr(W H W^T)"
    _write_json(path, body)
    best = 0.0
    where = ""
    for plane, item in rows.items():
        nearest = item.get("nearest")
        foem = item.get("foem")
        if item.get("kept") != "foem" or nearest is None or foem is None:
            continue
        drop = float(nearest) - float(foem)
        if drop > best:
            best = drop
            where = plane
    print(f"gdn layer {slot} max reduction {best:.6f} {where}".rstrip(), flush=True)


def _write_json(path: Path, body: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(body, indent=2) + "\n")
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temporary, path)
