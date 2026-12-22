"""Pack a Qwen4 BF16 checkout into sequential SSD files.

Routed experts are fp4, except the ``--expert-fp8`` share stored as fp8.
The default share is the worst fp4 restoration. ``--promote firing`` ranks
the same count by hits in a firing log. The n-gram table is fp16. Language
projections are fp8, one E8M0 scale per 32 values along K. MTP projections
use that same rule. The embedding,
the shared-expert gate, the indexer, and the remaining
vectors stay fp16. A mixed pack keeps ``self_attn.o_proj`` in fp16. A pack
whose expert fp8 share is 0 stores that matrix as fp8. ``linear_attn.in_proj_z``
and ``linear_attn.out_proj`` are fp8. ``pread`` opens ``resident.bin`` and
``experts.bin`` as one forward scan. Scoring and packing use up to eight
workers. A restarted quantize resumes from ``quantize_progress.json`` and
rewrites a span whose digest does not match. A stored promote list keeps
that expert order when the firing log later changes size or mtime.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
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
from qwen4_35b_a3b.portable.codec import NGRAM_HALF_STRIDE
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


def _worker_count() -> int:
    """One worker per core, capped so expert images do not each allocate a full plane."""
    count = os.cpu_count() or 1
    return max(1, min(8, count))


def _score_matrix(matrix: np.ndarray) -> float:
    rows, width = matrix.shape
    codes, scales = quantize_rows(matrix, 4)
    padded = align_up(width, 256)
    restored = restore_rows(codes, scales, rows, padded, 4)[:, :width]
    return relative_rms(matrix, restored)


def _score_stack(stack: np.ndarray, pool: ThreadPoolExecutor) -> np.ndarray:
    planes = [stack[index] for index in range(int(stack.shape[0]))]
    return np.asarray(list(pool.map(_score_matrix, planes)), np.float64)


def _pack_expert(job: tuple[np.ndarray, np.ndarray, int]) -> bytes:
    gate, down, bits = job
    return _pack_matrix(gate, bits) + _pack_matrix(down, bits)


def _dense_job(item: tuple) -> tuple[str, list[int], bytes, str]:
    name, values = item[0], item[1]
    fp8_o_proj = bool(item[2]) if len(item) > 2 else False
    shape = [int(part) for part in values.shape]
    if _fp8_projection(name, shape, fp8_o_proj=fp8_o_proj):
        codes, scales = quantize_rows(values, 8)
        return name, shape, codes.tobytes() + scales.tobytes(), "fp8"
    return name, shape, fp32_to_fp16_bytes(values), "f16"


def _image_span(rows: int, width: int, bits: int) -> int:
    multiple = 256 if bits == 4 else 128
    padded = align_up(width, multiple)
    codes = rows * (padded // 2) if bits == 4 else rows * padded
    return codes + rows * (padded // 32)


def _sha256(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def _save_progress(path: Path, body: dict) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(body))
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _read_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        body = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(body, dict):
        return None
    return body


def _sizes_match(output: Path, body: dict) -> bool:
    try:
        expected = {
            "resident.bin": int(body["resident"]["bytes"]),
            "vision.bin": int(body["vision"]["bytes"]),
            "mtp.bin": int(body["mtp"]["bytes"]),
            "ngram.bin": int(body["ngram"]["bytes"]),
            "experts/images.bin": int(body["experts"]["bytes"]),
        }
    except (KeyError, TypeError, ValueError):
        return False
    for name, nbytes in expected.items():
        path = output / name
        if not path.is_file() or path.stat().st_size != nbytes:
            return False
    return True


def _accept_finished(body: dict | None, *, percent: int, promote: str, source: str) -> bool:
    if not isinstance(body, dict) or not body.get("complete"):
        return False
    if body.get("promote") != promote or int(body.get("expert_fp8_percent", -1)) != int(percent):
        return False
    stored = body.get("source")
    return stored in (None, source)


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
    root: Path | None = None,
    fp4: str = "nearest",
) -> Path:
    """Write the pack and register it. ``src`` is the BF16 snapshot.

    A finished pack with this percentage and promote mode is left in place.
    An unfinished pack resumes, and a span whose digest does not match is rewritten.
    """
    if not 0 <= expert_fp8 <= 100:
        message = "expert fp8 percent must be from 0 through 100"
        raise ValueError(message)
    if promote not in {"error", "firing"}:
        message = "promote must be error or firing"
        raise ValueError(message)
    if fp4 not in {"nearest", "gptq-foem"}:
        message = "fp4 must be nearest or gptq-foem"
        raise ValueError(message)
    if promote == "firing" and firing is None:
        message = "firing promote needs a firing log"
        raise ValueError(message)
    catalog = _catalog(src)
    located = _paths(catalog)
    planes = _expert_planes(catalog)
    total = len(planes) * EXPERT_COUNT
    promote_count = fp8_expert_count(total, expert_fp8)
    needed = _estimate_bytes(catalog, promote_count, total, expert_fp8 == 0)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    finished = _read_json(manifest_path)
    if finished is not None and finished.get("complete"):
        matches = _accept_finished(
            finished, percent=expert_fp8, promote=promote, source=src.name
        )
        if matches and _sizes_match(output, finished):
            _register(output, src, alias, root)
            _maybe_foem(output, src, fp4)
            return output
        message = "record does not match this quantize"
        raise RuntimeError(message)
    identity = _identity(src, planes, expert_fp8, promote, firing)
    progress, progress_path = _open_progress(output, identity)
    if not progress["scores"] and not progress["experts"] and not any(progress["dense"].values()):
        free = free_bytes(output)
        if free < needed:
            message = f"need {needed / 1024**3:.1f} GiB free, {free / 1024**3:.1f} GiB free"
            raise OSError(message)

    def save() -> None:
        _save_progress(progress_path, progress)

    with ThreadPoolExecutor(max_workers=_worker_count()) as pool:
        print(f"quantize workers {_worker_count()}", flush=True)
        if promote_count == 0:
            chosen = set()
        elif promote == "firing":
            stored = _parse_promoted(progress.get("promoted"), promote_count)
            chosen = (
                stored
                if stored is not None
                else promote_hits(planes, promote_count, hit_matrix(firing))
            )
        else:
            scored = _score_pass(located, planes, pool, progress, save)
            chosen = _promote(
                [(score, slot, index) for slot, row in enumerate(scored) for index, score in enumerate(row)],
                promote_count,
            )
        _sync_promoted(progress, chosen, output, save)
        manifest = _write_pass(located, planes, chosen, output, expert_fp8, pool, progress, save)
    manifest["promote"] = promote
    manifest["source"] = src.name
    _publish_manifest(manifest_path, manifest)
    _copy_tokenizer(src, output)
    _register(output, src, alias, root)
    _maybe_foem(output, src, fp4)
    return output


def _maybe_foem(output: Path, src: Path, fp4: str) -> None:
    if fp4 != "gptq-foem":
        return
    from qwen4_35b_a3b.portable.calibrate import rewrite_fp4

    rewrite_fp4(output, src)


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
    catalog: dict[str, Path],
    planes: list[tuple[int, str, str, str]],
    pool: ThreadPoolExecutor,
    progress: dict,
    save,
) -> list[list[float]]:
    scores = _decode_scores(progress.get("scores"))
    raw = progress.get("scores")
    if not isinstance(raw, list) or len(raw) != len(scores):
        progress["scores"] = [[float.hex(value) for value in row] for row in scores]
        progress.pop("promoted", None)
        save()
    open_shards: dict[Path, Shard] = {}
    try:
        for slot, key, gate_name, down_name in planes:
            if slot < len(scores):
                continue
            gate = _shard(open_shards, catalog[gate_name]).read_fp32(gate_name)
            down = _shard(open_shards, catalog[down_name]).read_fp32(down_name)
            _require_stack(gate, gate_name)
            _require_stack(down, down_name)
            combined = np.maximum(_score_stack(gate, pool), _score_stack(down, pool))
            scores.append([float(value) for value in combined])
            progress["scores"] = [[float.hex(value) for value in row] for row in scores]
            progress.pop("promoted", None)
            save()
            print(f"scored {key}", flush=True)
    finally:
        for shard in open_shards.values():
            shard.close()
    return scores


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
    catalog: dict[str, tuple[Path, str, list[int]]],
    promote: int,
    experts: int,
    fp8_o_proj: bool = False,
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
            dense += (
                count + count // 32
                if _fp8_projection(name, shape, fp8_o_proj=fp8_o_proj)
                else count * 2
            )
    fp4 = experts - promote
    expert_bytes = promote * 3_244_032 + fp4 * 1_671_168
    table_bytes = ngram_rows * NGRAM_HALF_STRIDE
    return expert_bytes + table_bytes + dense + ALIGN * len(catalog)


def _decode_scores(raw: object) -> list[list[float]]:
    scores: list[list[float]] = []
    if not isinstance(raw, list):
        return scores
    for row in raw:
        if not isinstance(row, list) or len(row) != EXPERT_COUNT:
            break
        try:
            scores.append([float.fromhex(str(item)) for item in row])
        except (TypeError, ValueError):
            break
    return scores


def _require_stack(stack: np.ndarray, name: str) -> None:
    if stack.ndim != 3 or int(stack.shape[0]) != EXPERT_COUNT:
        message = f"{name} is not {EXPERT_COUNT} expert matrices"
        raise ValueError(message)


def _identity(
    src: Path,
    planes: list[tuple[int, str, str, str]],
    expert_fp8: int,
    promote: str,
    firing: Path | None,
) -> dict[str, object]:
    body: dict[str, object] = {
        "expert_fp8_percent": int(expert_fp8),
        "promote": promote,
        "source": src.name,
        "planes": len(planes),
    }
    if firing is not None:
        stat = firing.stat()
        body["firing_bytes"] = int(stat.st_size)
        body["firing_mtime_ns"] = int(stat.st_mtime_ns)
    return body


def _empty_progress(identity: dict[str, object]) -> dict:
    body = dict(identity)
    body["scores"] = []
    body["experts"] = []
    body["dense"] = {"resident": [], "vision": [], "mtp": []}
    body["hash"] = {}
    body["ngram"] = []
    return body


def _reset_partial(output: Path) -> None:
    for name in ("manifest.json", "resident.bin", "vision.bin", "mtp.bin", "ngram.bin", "quantize_progress.json"):
        path = output / name
        if path.is_file():
            path.unlink()
    temporary = output / "quantize_progress.json.tmp"
    if temporary.is_file():
        temporary.unlink()
    experts = output / "experts"
    if experts.is_dir():
        for name in ("images.bin", "widths.bin", "offsets.bin"):
            path = experts / name
            if path.is_file():
                path.unlink()


def _job_matches(body: dict, identity: dict[str, object]) -> bool:
    keys = ("expert_fp8_percent", "promote", "source", "planes")
    return all(body.get(key) == identity[key] for key in keys)


def _firing_stamp_matches(body: dict, identity: dict[str, object]) -> bool:
    keys = ("firing_bytes", "firing_mtime_ns")
    return all(body.get(key) == identity.get(key) for key in keys)


def _open_progress(output: Path, identity: dict[str, object]) -> tuple[dict, Path]:
    path = output / "quantize_progress.json"
    body = _read_json(path)
    count = fp8_expert_count(
        int(identity["planes"]) * EXPERT_COUNT,
        int(identity["expert_fp8_percent"]),
    )
    locked = isinstance(body, dict) and _parse_promoted(body.get("promoted"), count) is not None
    same_job = isinstance(body, dict) and _job_matches(body, identity)
    same_log = isinstance(body, dict) and _firing_stamp_matches(body, identity)
    if same_job and (same_log or locked):
        body.setdefault("scores", [])
        body.setdefault("experts", [])
        dense = body.setdefault("dense", {})
        for role in ("resident", "vision", "mtp"):
            dense.setdefault(role, [])
        body.setdefault("hash", {})
        body.setdefault("ngram", [])
        return body, path
    if path.is_file() or body is not None:
        print("quantize progress reset", flush=True)
    _reset_partial(output)
    fresh = _empty_progress(identity)
    _save_progress(path, fresh)
    return fresh, path


def _parse_promoted(raw: object, count: int) -> set[tuple[int, int]] | None:
    if not isinstance(raw, list) or len(raw) != count:
        return None
    found: set[tuple[int, int]] = set()
    for item in raw:
        if not isinstance(item, list) or len(item) != 2:
            return None
        try:
            found.add((int(item[0]), int(item[1])))
        except (TypeError, ValueError):
            return None
    if len(found) != count:
        return None
    return found


def _sync_promoted(progress: dict, chosen: set[tuple[int, int]], output: Path, save) -> None:
    stored = _parse_promoted(progress.get("promoted"), len(chosen))
    if stored == chosen:
        return
    progress["promoted"] = [[slot, index] for slot, index in sorted(chosen)]
    progress["experts"] = []
    images = output / "experts" / "images.bin"
    if images.is_file():
        os.truncate(images, 0)
    save()


def _publish_manifest(path: Path, body: dict) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(body, indent=2) + "\n")
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def kv_for_pack(expert_fp8: int) -> str:
    """A pure-fp4 pack stores keys and values as fp8_e4m3. Any fp8 expert keeps half."""
    return "fp8_e4m3" if int(expert_fp8) == 0 else "half"


def _register(output: Path, src: Path, alias: str | None, root: Path | None) -> None:
    manifest = _read_json(output / "manifest.json") or {}
    register_quantized(
        output.name,
        source=src,
        alias=alias,
        directory=output,
        root=root,
        pipeline=PIPELINE,
        runtime="portable",
        kv_cache=kv_for_pack(int(manifest.get("expert_fp8_percent", 20))),
    )
    record_preserve_thinking(output.name, root=root)


def _heal_spans(path: Path, spans: list[dict]) -> list[dict]:
    """Keep the prefix whose digests match and truncate the rest."""
    if not path.is_file():
        return []
    kept: list[dict] = []
    cursor = 0
    with path.open("rb") as handle:
        for span in spans:
            nbytes = int(span["bytes"])
            blob = handle.read(nbytes)
            if len(blob) != nbytes or _sha256(blob) != span.get("sha256"):
                break
            kept.append(span)
            cursor += nbytes
    if path.stat().st_size != cursor:
        os.truncate(path, cursor)
    return kept


def _heal_records(path: Path, records: list[dict]) -> list[dict]:
    """Keep the aligned prefix whose digests match and truncate the rest."""
    if not path.is_file():
        return []
    kept: list[dict] = []
    end = 0
    with path.open("rb") as handle:
        for record in records:
            try:
                offset = int(record["offset"])
                nbytes = int(record["bytes"])
            except (KeyError, TypeError, ValueError):
                break
            if offset != end:
                break
            handle.seek(offset)
            blob = handle.read(nbytes)
            if len(blob) != nbytes or _sha256(blob) != record.get("sha256"):
                break
            kept.append(record)
            end = align_up(offset + nbytes)
    if path.stat().st_size != end:
        os.truncate(path, end)
    return kept


def _layer_bytes(layer: dict, promoted: set[tuple[int, int]]) -> int | None:
    try:
        slot = int(layer["slot"])
        gate = layer["gate"]
        down = layer["down"]
        gate_rows, gate_width = int(gate[0]), int(gate[1])
        down_rows, down_width = int(down[0]), int(down[1])
        stored = int(layer["bytes"])
    except (KeyError, TypeError, ValueError, IndexError):
        return None
    total = 0
    for index in range(EXPERT_COUNT):
        bits = 8 if (slot, index) in promoted else 4
        total += _image_span(gate_rows, gate_width, bits)
        total += _image_span(down_rows, down_width, bits)
    if total != stored:
        return None
    return total


def _public_tensor(record: dict) -> dict[str, object]:
    return {key: record[key] for key in ("name", "shape", "dtype", "offset", "bytes")}


def _write_pass(
    catalog: dict[str, Path],
    planes: list[tuple[int, str, str, str]],
    promoted: set[tuple[int, int]],
    output: Path,
    expert_fp8: int,
    pool: ThreadPoolExecutor,
    progress: dict,
    save,
) -> dict[str, object]:
    experts = _write_experts(catalog, planes, promoted, output, pool, progress, save)
    resident, vision, mtp, hashes = _write_dense(
        catalog, output, pool, progress, save, expert_fp8 == 0
    )
    ngram = _write_ngram(catalog, output, progress, save)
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


def _write_dense(
    catalog: dict[str, Path],
    output: Path,
    pool: ThreadPoolExecutor,
    progress: dict,
    save,
    fp8_o_proj: bool = False,
) -> tuple[dict, dict, dict, dict]:
    names_by_role: dict[str, list[tuple[str, Path]]] = {"resident": [], "vision": [], "mtp": []}
    pending_hash: list[tuple[str, Path]] = []
    hashes: dict[str, list[int]] = dict(progress.get("hash") or {})
    for name, path in sorted(catalog.items()):
        role = _role(name)
        if role in {"expert", "ngram"}:
            continue
        if role == "hash":
            key = name.rsplit(".", 1)[-1]
            if key not in hashes:
                pending_hash.append((name, path))
            continue
        names_by_role[role].append((name, path))
    open_shards: dict[Path, Shard] = {}
    try:
        for name, path in pending_hash:
            values = [int(item) for item in _shard(open_shards, path).read_i64(name).reshape(-1)]
            hashes[name.rsplit(".", 1)[-1]] = values
        if pending_hash:
            progress["hash"] = hashes
            save()
        written = {}
        for role, pairs in names_by_role.items():
            written[role] = _write_role(
                output / f"{role}.bin",
                role,
                pairs,
                open_shards,
                pool,
                progress,
                save,
                fp8_o_proj,
            )
    finally:
        for shard in open_shards.values():
            shard.close()
    return written["resident"], written["vision"], written["mtp"], hashes


def rewrite_lm_head(src: Path, pack: Path) -> Path:
    """Replace ``lm_head.weight`` with an fp8 pack of that snapshot tensor."""
    catalog = _paths(_catalog(src))
    name = "lm_head.weight"
    path = catalog.get(name)
    if path is None:
        message = "snapshot has no lm_head.weight"
        raise RuntimeError(message)
    manifest_path = pack / "manifest.json"
    body = json.loads(manifest_path.read_text())
    record = next(item for item in body["resident"]["tensors"] if item["name"] == name)
    shard = Shard(path)
    try:
        values = shard.read_fp32(name)
    finally:
        shard.close()
    packed_fp8_o_proj = int(body.get("expert_fp8_percent", 20)) == 0
    _name, shape, payload, dtype = _dense_job((name, values, packed_fp8_o_proj))
    if dtype != "fp8" or shape != [int(part) for part in record["shape"]] or len(payload) != int(record["bytes"]):
        message = "lm_head fp8 span does not match the resident record"
        raise RuntimeError(message)
    resident = pack / "resident.bin"
    with resident.open("r+b") as handle:
        handle.seek(int(record["offset"]))
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    return resident


def rewrite_mtp(src: Path, pack: Path) -> Path:
    """Repack ``mtp.bin`` from a BF16 snapshot. Eligible projections are fp8."""
    catalog = _paths(_catalog(src))
    pairs = [(name, path) for name, path in sorted(catalog.items()) if _role(name) == "mtp"]
    if not pairs:
        message = "snapshot has no mtp tensors"
        raise RuntimeError(message)
    temporary = pack / "mtp.bin.partial"
    if temporary.exists():
        temporary.unlink()
    progress: dict = {"dense": {"resident": [], "vision": [], "mtp": []}, "hash": {}}
    manifest_path = pack / "manifest.json"
    body = json.loads(manifest_path.read_text())
    fp8_o_proj = int(body.get("expert_fp8_percent", 20)) == 0
    open_shards: dict[Path, Shard] = {}
    try:
        with ThreadPoolExecutor(max_workers=_worker_count()) as pool:
            written = _write_role(
                temporary, "mtp", pairs, open_shards, pool, progress, lambda: None, fp8_o_proj
            )
    finally:
        for shard in open_shards.values():
            shard.close()
    temporary.replace(pack / "mtp.bin")
    body["mtp"] = written
    manifest_path.write_text(json.dumps(body, indent=2) + "\n")
    return pack / "mtp.bin"


def rewrite_language(src: Path, pack: Path) -> Path:
    """Repack ``resident.bin`` and ``mtp.bin``. A mixed pack keeps ``self_attn.o_proj`` in fp16."""
    catalog = _paths(_catalog(src))
    manifest_path = pack / "manifest.json"
    body = json.loads(manifest_path.read_text())
    fp8_o_proj = int(body.get("expert_fp8_percent", 20)) == 0
    progress: dict = {"dense": {"resident": [], "vision": [], "mtp": []}, "hash": {}}
    open_shards: dict[Path, Shard] = {}
    written: dict[str, dict] = {}
    try:
        with ThreadPoolExecutor(max_workers=_worker_count()) as pool:
            for role in ("resident", "mtp"):
                pairs = [(name, path) for name, path in sorted(catalog.items()) if _role(name) == role]
                if not pairs:
                    continue
                temporary = pack / f"{role}.bin.partial"
                if temporary.exists():
                    temporary.unlink()
                written[role] = _write_role(
                    temporary, role, pairs, open_shards, pool, progress, lambda: None, fp8_o_proj
                )
                temporary.replace(pack / f"{role}.bin")
    finally:
        for shard in open_shards.values():
            shard.close()
    for role, record in written.items():
        body[role] = record
    body.pop("gdn_fp4", None)
    manifest_path.write_text(json.dumps(body, indent=2) + "\n")
    return pack / "resident.bin"


def rewrite_o_proj(pack: Path) -> Path:
    """Store ``self_attn.o_proj`` as fp8 on a pure-fp4 pack.

    The source is the fp16 matrix already in the pack. Later tensors move up
    because the fp8 span is shorter.
    """
    manifest_path = pack / "manifest.json"
    body = json.loads(manifest_path.read_text())
    if int(body.get("expert_fp8_percent", -1)) != 0:
        message = "fp8 o_proj is the pure-fp4 pack"
        raise RuntimeError(message)
    for role in ("resident", "mtp"):
        body[role] = _rewrite_role_o_proj(pack / f"{role}.bin", body[role])
    temporary = manifest_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(body, indent=2) + "\n")
    temporary.replace(manifest_path)
    return pack / "resident.bin"


def _rewrite_role_o_proj(path: Path, record: dict) -> dict[str, object]:
    tensors = list(record["tensors"])
    temporary = path.with_name(path.name + ".partial")
    if temporary.exists():
        temporary.unlink()
    written: list[dict[str, object]] = []
    with path.open("rb") as src, temporary.open("wb") as dst:
        for item in tensors:
            src.seek(int(item["offset"]))
            payload = src.read(int(item["bytes"]))
            if len(payload) != int(item["bytes"]):
                message = f"{item['name']} span is short"
                raise RuntimeError(message)
            name = str(item["name"])
            shape = [int(part) for part in item["shape"]]
            dtype = str(item["dtype"])
            if name.endswith("self_attn.o_proj.weight") and dtype == "f16":
                values = np.frombuffer(payload, dtype=np.float16).astype(np.float32).reshape(shape)
                _name, shape, payload, dtype = _dense_job((name, values, True))
            end = 0 if not written else align_up(int(written[-1]["offset"]) + int(written[-1]["bytes"]))
            dst.seek(end)
            offset = dst.tell()
            nbytes = _write_aligned(dst, payload)
            written.append(
                {
                    "name": name,
                    "shape": shape,
                    "dtype": dtype,
                    "offset": offset,
                    "bytes": nbytes,
                }
            )
        dst.flush()
        os.fsync(dst.fileno())
    temporary.replace(path)
    return {"bytes": path.stat().st_size, "tensors": written}


def _fp8_projection(name: str, shape: list[int], *, fp8_o_proj: bool = False) -> bool:
    """Language and MTP matrices other than the embedding, the gate, and the indexer.

    A mixed pack also keeps ``self_attn.o_proj`` in fp16.
    """
    if name.startswith(("model.visual.", "visual.")):
        return False
    if len(shape) != 2 or shape[0] % 4 or shape[1] % 128:
        return False
    skip = [
        "embed_tokens.weight",
        "shared_expert_gate.weight",
        "index_qk_proj.weight",
    ]
    if not fp8_o_proj:
        skip.append("self_attn.o_proj.weight")
    return not any(part in name for part in skip)


def _write_role(
    path: Path,
    role: str,
    pairs: list[tuple[str, Path]],
    open_shards: dict[Path, Shard],
    pool: ThreadPoolExecutor,
    progress: dict,
    save,
    fp8_o_proj: bool = False,
) -> dict[str, object]:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        path.touch()
    done = list(progress["dense"][role])
    expected = [name for name, _path in pairs]
    if [item.get("name") for item in done] != expected[: len(done)]:
        done = []
        os.truncate(path, 0)
    else:
        done = _heal_records(path, done)
    progress["dense"][role] = done
    save()
    batch: list[tuple[str, np.ndarray]] = []

    def flush() -> None:
        if not batch:
            return
        packed = list(pool.map(_dense_job, batch))
        batch.clear()
        _append_dense(path, packed, done, role, progress, save)

    for name, src in pairs[len(done) :]:
        values = _shard(open_shards, src).read_fp32(name)
        if batch and int(values.nbytes) > 256 * 1024 * 1024:
            flush()
        batch.append((name, values, fp8_o_proj))
        if len(batch) >= _worker_count() or int(values.nbytes) > 256 * 1024 * 1024:
            flush()
    flush()
    return {"bytes": path.stat().st_size, "tensors": [_public_tensor(record) for record in done]}


def _append_dense(
    path: Path,
    packed: list[tuple[str, list[int], bytes, str]],
    done: list[dict],
    role: str,
    progress: dict,
    save,
) -> None:
    with path.open("r+b") as handle:
        for name, shape, payload, dtype in packed:
            end = 0 if not done else align_up(int(done[-1]["offset"]) + int(done[-1]["bytes"]))
            handle.seek(end)
            offset = handle.tell()
            nbytes = _write_aligned(handle, payload)
            handle.flush()
            os.fsync(handle.fileno())
            done.append(
                {
                    "name": name,
                    "shape": shape,
                    "dtype": dtype,
                    "offset": offset,
                    "bytes": nbytes,
                    "sha256": _sha256(payload),
                }
            )
            progress["dense"][role] = done
            save()
            print(f"dense {name}", flush=True)


def _write_experts(
    catalog: dict[str, Path],
    planes: list[tuple[int, str, str, str]],
    promoted: set[tuple[int, int]],
    output: Path,
    pool: ThreadPoolExecutor,
    progress: dict,
    save,
) -> dict[str, object]:
    directory = output / "experts"
    directory.mkdir(exist_ok=True)
    images = directory / "images.bin"
    if not images.is_file():
        images.touch()
    raw_layers = progress.get("experts")
    layers = raw_layers if isinstance(raw_layers, list) else []
    spans: list[dict] = []
    for index, layer in enumerate(layers):
        if not isinstance(layer, dict) or int(layer.get("slot", -1)) != index:
            break
        if _layer_bytes(layer, promoted) is None:
            break
        spans.append(layer)
    kept = _heal_spans(images, spans)
    progress["experts"] = kept
    save()
    widths = np.zeros(len(planes) * EXPERT_COUNT, np.uint8)
    offsets = np.zeros(len(planes) * EXPERT_COUNT, np.uint64)
    cursor = _fill_expert_index(kept, promoted, widths, offsets)
    open_shards: dict[Path, Shard] = {}
    try:
        with images.open("r+b") as handle:
            for slot, key, gate_name, down_name in planes:
                if slot < len(kept):
                    continue
                gate = _shard(open_shards, catalog[gate_name]).read_fp32(gate_name)
                down = _shard(open_shards, catalog[down_name]).read_fp32(down_name)
                _require_stack(gate, gate_name)
                _require_stack(down, down_name)
                jobs = []
                for index in range(EXPERT_COUNT):
                    bits = 8 if (slot, index) in promoted else 4
                    jobs.append((gate[index], down[index], bits))
                blob = b"".join(pool.map(_pack_expert, jobs))
                handle.seek(cursor)
                handle.write(blob)
                handle.flush()
                os.fsync(handle.fileno())
                layer = {
                    "slot": slot,
                    "bytes": len(blob),
                    "sha256": _sha256(blob),
                    "gate": [int(gate.shape[1]), int(gate.shape[2])],
                    "down": [int(down.shape[1]), int(down.shape[2])],
                }
                if _layer_bytes(layer, promoted) is None:
                    message = f"{key} packed size does not match the image span"
                    raise RuntimeError(message)
                for index in range(EXPERT_COUNT):
                    bits = 8 if (slot, index) in promoted else 4
                    flat = slot * EXPERT_COUNT + index
                    offsets[flat] = cursor
                    widths[flat] = bits
                    cursor += _image_span(int(gate.shape[1]), int(gate.shape[2]), bits)
                    cursor += _image_span(int(down.shape[1]), int(down.shape[2]), bits)
                kept.append(layer)
                progress["experts"] = kept
                save()
                print(f"packed experts {key}", flush=True)
    finally:
        for shard in open_shards.values():
            shard.close()
    widths.tofile(directory / "widths.bin")
    offsets.tofile(directory / "offsets.bin")
    return {"bytes": cursor, "count": int(widths.size), "fp8": int(np.sum(widths == 8))}


def _fill_expert_index(
    layers: list[dict],
    promoted: set[tuple[int, int]],
    widths: np.ndarray,
    offsets: np.ndarray,
) -> int:
    cursor = 0
    for layer in layers:
        slot = int(layer["slot"])
        gate_rows, gate_width = (int(value) for value in layer["gate"])
        down_rows, down_width = (int(value) for value in layer["down"])
        for index in range(EXPERT_COUNT):
            bits = 8 if (slot, index) in promoted else 4
            flat = slot * EXPERT_COUNT + index
            offsets[flat] = cursor
            widths[flat] = bits
            cursor += _image_span(gate_rows, gate_width, bits)
            cursor += _image_span(down_rows, down_width, bits)
    return cursor


def _ngram_blob(values: np.ndarray) -> bytes:
    if values.ndim != 2 or int(values.shape[1]) != 128:
        message = "ngram shard is not [rows, 128]"
        raise ValueError(message)
    return fp32_to_fp16_bytes(values)


def _write_ngram(catalog: dict[str, Path], output: Path, progress: dict, save) -> dict[str, object]:
    names = sorted((name for name in catalog if _role(name) == "ngram"), key=_shard_index)
    path = output / "ngram.bin"
    if not path.is_file():
        path.touch()
    done = list(progress.get("ngram") or [])
    stride_ok = all(int(item.get("bytes", 0)) == int(item.get("rows", 0)) * NGRAM_HALF_STRIDE for item in done)
    if [item.get("name") for item in done] != names[: len(done)] or not stride_ok:
        done = []
        os.truncate(path, 0)
    else:
        done = _heal_spans(path, done)
    progress["ngram"] = done
    save()
    rows = sum(int(item["rows"]) for item in done)
    open_shards: dict[Path, Shard] = {}
    try:
        with path.open("r+b") as handle:
            handle.seek(sum(int(item["bytes"]) for item in done))
            for name in names[len(done) :]:
                values = _shard(open_shards, catalog[name]).read_fp32(name)
                blob = _ngram_blob(values)
                if len(blob) != int(values.shape[0]) * NGRAM_HALF_STRIDE:
                    message = f"{name} ngram row is not stride {NGRAM_HALF_STRIDE}"
                    raise RuntimeError(message)
                handle.write(blob)
                handle.flush()
                os.fsync(handle.fileno())
                rows += int(values.shape[0])
                done.append({"name": name, "rows": int(values.shape[0]), "bytes": len(blob), "sha256": _sha256(blob)})
                progress["ngram"] = done
                save()
                print(f"ngram {name}", flush=True)
    finally:
        for shard in open_shards.values():
            shard.close()
    return {"bytes": rows * NGRAM_HALF_STRIDE, "rows": rows, "stride": NGRAM_HALF_STRIDE, "dtype": "f16"}


def rewrite_ngram(src: Path, output: Path) -> dict[str, object]:
    """Rewrite ``ngram.bin`` as fp16 and update the pack manifest."""
    manifest_path = output / "manifest.json"
    manifest = _read_json(manifest_path)
    if manifest is None or not manifest.get("complete"):
        message = "rewrite-ngram needs a finished pack"
        raise RuntimeError(message)
    catalog = _paths(_catalog(src))
    progress: dict[str, object] = {"ngram": []}

    def save() -> None:
        return None

    ngram = _write_ngram(catalog, output, progress, save)
    manifest["ngram"] = ngram
    temporary = manifest_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(manifest_path)
    return ngram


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
