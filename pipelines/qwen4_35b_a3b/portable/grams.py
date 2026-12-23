"""Per-folder expert Grams. Serve folds one sampled language layer.

The root registry key ``gram_dir`` names the store. An absent or missing
directory turns capture off. ``gram_tmp_dir`` names the SSD staging folder.
The lull writes that folder atomically, then a copy thread moves the files
to ``gram_dir/<folder>/``.
"""

from __future__ import annotations

import os
import queue
import shutil
import threading
from pathlib import Path
from typing import Any

import numpy as np

from favlo.registry import load_registry, save_registry
from qwen4_35b_a3b.portable.calibrate import accumulate_grams
from qwen4_35b_a3b.portable.quantize import EXPERT_COUNT, LANGUAGE_LAYERS

_HIDDEN = 2048
_MID = 512
_GATE_BYTES = EXPERT_COUNT * _HIDDEN * _HIDDEN * 4
_DOWN_BYTES = EXPERT_COUNT * _MID * _MID * 4
_TOKEN_BYTES = EXPERT_COUNT * 8
_COPY_CHUNK = 8 * 1024 * 1024
LAYER_BYTES = _GATE_BYTES + _DOWN_BYTES + _TOKEN_BYTES

_lock = threading.Lock()
_pending: dict[str, Any] | None = None
_copy_queue: queue.SimpleQueue = queue.SimpleQueue()
_queued: set[tuple[str, int, str]] = set()
_busy: set[tuple[str, int]] = set()
_copy_ready = threading.Condition(_lock)
_copy_thread: threading.Thread | None = None


def _configured_dir(key: str, root: Path | None = None) -> Path | None:
    raw = load_registry(root).get(key)
    if not isinstance(raw, str) or not raw:
        return None
    path = Path(raw).expanduser()
    if not path.is_dir():
        return None
    return path


def gram_dir(root: Path | None = None) -> Path | None:
    """The configured store, or None when capture is off."""
    return _configured_dir("gram_dir", root)


def gram_tmp_dir(root: Path | None = None) -> Path | None:
    """The SSD staging folder, or None when staging is off."""
    return _configured_dir("gram_tmp_dir", root)


def set_gram_dir(path: Path, root: Path | None = None) -> Path:
    """Write the root ``gram_dir`` key. The directory is created when missing."""
    return _set_dir("gram_dir", path, root)


def set_gram_tmp_dir(path: Path, root: Path | None = None) -> Path:
    """Write the root ``gram_tmp_dir`` key. The directory is created when missing."""
    return _set_dir("gram_tmp_dir", path, root)


def _set_dir(key: str, path: Path, root: Path | None) -> Path:
    target = path.expanduser()
    target.mkdir(parents=True, exist_ok=True)
    data = load_registry(root)
    data[key] = str(target)
    save_registry(data, root)
    return target


def pack_dir(folder: str, root: Path | None = None) -> Path | None:
    """``gram_dir/<folder>/``, or None when capture is off."""
    base = gram_dir(root)
    if base is None or not folder:
        return None
    return base / folder


def stage_dir(folder: str, root: Path | None = None) -> Path | None:
    """``gram_tmp_dir/<folder>/``, or None when staging is off."""
    base = gram_tmp_dir(root)
    if base is None or not folder:
        return None
    return base / folder


def read_cursor(folder: str, root: Path | None = None) -> int:
    for directory in (stage_dir(folder, root), pack_dir(folder, root)):
        if directory is None:
            continue
        path = directory / "cursor"
        if not path.is_file():
            continue
        try:
            return int(path.read_text().strip() or "0")
        except ValueError:
            return 0
    return 0


def sampled_layer(folder: str, root: Path | None = None) -> int:
    return read_cursor(folder, root) % LANGUAGE_LAYERS


def load_layer(
    folder: str, layer: int, root: Path | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Stored Grams for one layer, or None when that layer has no readable files."""
    for directory in (stage_dir(folder, root), pack_dir(folder, root)):
        loaded = _read_layer(directory, layer)
        if loaded is not None:
            return loaded
    return None


def _read_layer(
    directory: Path | None, layer: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if directory is None:
        return None
    gate_path = directory / f"layer-{layer:02d}.gate"
    down_path = directory / f"layer-{layer:02d}.down"
    token_path = directory / f"layer-{layer:02d}.tokens"
    if not (gate_path.is_file() and down_path.is_file() and token_path.is_file()):
        return None
    try:
        gate = np.fromfile(gate_path, dtype=np.float32)
        down = np.fromfile(down_path, dtype=np.float32)
        tokens = np.fromfile(token_path, dtype=np.int64)
    except OSError:
        return None
    if gate.size != EXPERT_COUNT * _HIDDEN * _HIDDEN:
        return None
    if down.size != EXPERT_COUNT * _MID * _MID:
        return None
    if tokens.size != EXPERT_COUNT:
        return None
    return (
        gate.reshape(EXPERT_COUNT, _HIDDEN, _HIDDEN),
        down.reshape(EXPERT_COUNT, _MID, _MID),
        tokens,
    )


def clear_pack(folder: str, root: Path | None = None) -> None:
    """Remove one packed folder's Grams, staging files, and cursor."""
    for directory in (stage_dir(folder, root), pack_dir(folder, root)):
        if directory is None or not directory.is_dir():
            continue
        shutil.rmtree(directory)


class LiveGrams:
    """One sampled layer. The fold thread is the only writer until ``finish``."""

    def __init__(self, layer: int, widths: np.ndarray) -> None:
        self.layer = int(layer)
        self.widths = np.asarray(widths, dtype=np.uint8)
        self.gate = np.zeros((EXPERT_COUNT, _HIDDEN, _HIDDEN), np.float32)
        self.down = np.zeros((EXPERT_COUNT, _MID, _MID), np.float32)
        self.tokens = np.zeros(EXPERT_COUNT, np.int64)
        self._jobs: queue.SimpleQueue = queue.SimpleQueue()
        self._error: list[BaseException] = []
        self._thread = threading.Thread(
            target=_fold_live,
            args=(self.gate, self.down, self.tokens, self.widths, self.layer, self._jobs, self._error),
        )
        self._thread.start()

    def capture(self, work, layer: int, count: int) -> None:
        del count
        if layer != self.layer:
            return
        from qwen4_35b_a3b.portable.calibrate import _matrix

        counts = np.frombuffer(work.route_counts.contents().as_buffer(EXPERT_COUNT * 4), dtype=np.uint32).copy()
        bins = np.frombuffer(work.bins.contents().as_buffer(512 * 4), dtype=np.uint32).copy()
        self._jobs.put(("prefill", counts, bins, _matrix(work.gather, _HIDDEN), _matrix(work.mid, _MID)))

    def decode(self, ids: np.ndarray, hidden: np.ndarray, mid: np.ndarray) -> None:
        if self.layer < 0:
            return
        self._jobs.put(("decode", np.asarray(ids, dtype=np.uint32).copy(), hidden.copy(), mid.copy()))

    def finish(self) -> None:
        if self._thread is None:
            return
        self._jobs.put(None)
        self._thread.join()
        self._thread = None
        if self._error:
            raise self._error[0]

    def snapshot(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.gate.copy(), self.down.copy(), self.tokens.copy()


def _fold_live(gate, down, tokens, widths, layer, jobs: queue.SimpleQueue, error: list[BaseException]) -> None:
    while True:
        item = jobs.get()
        if item is None:
            return
        try:
            kind = item[0]
            if kind == "prefill":
                _accumulate_fp4(gate, down, tokens, widths, layer, *item[1:])
            else:
                _accumulate_decode(gate, down, tokens, widths, layer, *item[1:])
        except Exception as exc:
            error.append(exc)
            while True:
                rest = jobs.get()
                if rest is None:
                    return


def _accumulate_fp4(gate, down, tokens, widths, layer, counts, bins, gather, mid) -> None:
    masked = np.array(counts, dtype=np.uint32, copy=True)
    base = int(layer) * EXPERT_COUNT
    for expert in range(EXPERT_COUNT):
        if int(widths[base + expert]) != 4:
            masked[expert] = 0
    accumulate_grams(gate, down, tokens, masked, bins, gather, mid)


def _accumulate_decode(gate, down, tokens, widths, layer, ids, hidden, mid) -> None:
    row = np.asarray(hidden, dtype=np.float32).reshape(1, _HIDDEN)
    activated = np.asarray(mid, dtype=np.float32).reshape(-1, _MID)
    base = int(layer) * EXPERT_COUNT
    for slot, expert in enumerate(ids.tolist()):
        index = int(expert)
        if index < 0 or index >= EXPERT_COUNT:
            continue
        if int(widths[base + index]) != 4:
            continue
        gate[index] += row.T @ row
        down[index] += activated[slot : slot + 1].T @ activated[slot : slot + 1]
        tokens[index] += 1


def open_capture(runtime: Any, selection: Any, root: Path | None = None) -> None:
    """Flush a previous SSD write, then start this request's sampled layer."""
    flush_pending(root)
    engine = getattr(runtime, "engine", None)
    if engine is None:
        return
    engine.serve_grams = None
    folder = _folder(runtime, selection)
    if pack_dir(folder, root) is None:
        return
    try:
        from favlo.memory import memory as weights

        room = weights.budget()
    except (OSError, RuntimeError, ValueError):
        room = LAYER_BYTES
    if isinstance(room, int) and room < LAYER_BYTES:
        return
    try:
        engine.serve_grams = LiveGrams(sampled_layer(folder, root), engine.widths)
    except MemoryError:
        engine.serve_grams = None
    runtime._gram_folder = folder


def finish_capture(runtime: Any, selection: Any, *, complete: bool, root: Path | None = None) -> None:
    """Keep a finished fold. A cancelled request drops it and leaves the cursor."""
    engine = getattr(runtime, "engine", None)
    grams = getattr(engine, "serve_grams", None) if engine is not None else None
    if engine is not None:
        engine.serve_grams = None
    if grams is None:
        return
    grams.finish()
    if not complete or not getattr(runtime, "_turn_done", False):
        return
    folder = str(getattr(runtime, "_gram_folder", "") or _folder(runtime, selection))
    if pack_dir(folder, root) is None:
        return
    gate, down, tokens = grams.snapshot()
    cursor = read_cursor(folder, root) + 1
    global _pending
    with _lock:
        _pending = {
            "folder": folder,
            "layer": int(grams.layer),
            "gate": gate,
            "down": down,
            "tokens": tokens,
            "cursor": cursor,
            "root": root,
        }


def flush_pending(root: Path | None = None) -> None:
    """Write the queued Grams. The next request waits on the SSD write."""
    global _pending
    with _lock:
        job = _pending
    if job is None:
        _requeue_staging(root)
        return
    folder = str(job["folder"])
    store_root = job.get("root") if root is None else root
    destination = pack_dir(folder, store_root)
    if destination is None:
        with _lock:
            if _pending is job:
                _pending = None
        return
    staging = stage_dir(folder, store_root)
    write_dir = staging if staging is not None else destination
    write_dir.mkdir(parents=True, exist_ok=True)
    layer = int(job["layer"])
    if staging is not None:
        _wait_layer_idle(folder, layer)
    stored = load_layer(folder, layer, store_root)
    gate = job["gate"]
    down = job["down"]
    tokens = job["tokens"]
    if stored is not None:
        gate = stored[0] + gate
        down = stored[1] + down
        tokens = stored[2] + tokens
    _write_array(write_dir / f"layer-{layer:02d}.gate", gate)
    _write_array(write_dir / f"layer-{layer:02d}.down", down)
    _write_array(write_dir / f"layer-{layer:02d}.tokens", tokens)
    _write_text(write_dir / "cursor", str(int(job["cursor"])))
    with _lock:
        if _pending is job:
            _pending = None
    if staging is not None:
        _enqueue_copy(folder, layer, store_root)
    _requeue_staging(store_root)


def drop_prefixes(record: Path) -> None:
    """Remove this pack's prefix files for the digest now on disk."""
    from favlo.prefix import checkpoint_digest, default_prefix_dir

    digest = checkpoint_digest(record).hex()
    forest = default_prefix_dir() / "qwen4_35b_a3b" / digest
    if forest.is_dir():
        shutil.rmtree(forest)


def _folder(runtime: Any, selection: Any) -> str:
    folder = str(getattr(selection, "folder", "") or "")
    if folder:
        return folder
    record = str(getattr(getattr(runtime, "record", None), "root", "") or "")
    return Path(record).name if record else ""


def _write_array(path: Path, values: np.ndarray) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    np.ascontiguousarray(values).tofile(temporary)
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _write_text(path: Path, text: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text + "\n")
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _wait_layer_idle(folder: str, layer: int) -> None:
    with _copy_ready:
        while (folder, layer) in _busy:
            _copy_ready.wait()


def _enqueue_copy(folder: str, layer: int, root: Path | None) -> None:
    key = (folder, layer, "" if root is None else str(root))
    with _lock:
        if key in _queued or (folder, layer) in _busy:
            return
        _queued.add(key)
        _copy_queue.put((folder, layer, root))
        _ensure_copy_thread()


def _ensure_copy_thread() -> None:
    global _copy_thread
    if _copy_thread is not None and _copy_thread.is_alive():
        return
    _copy_thread = threading.Thread(target=_copy_loop, name="gram-copy", daemon=True)
    _copy_thread.start()


def _copy_loop() -> None:
    while True:
        folder, layer, root = _copy_queue.get()
        key = (folder, layer, "" if root is None else str(root))
        with _copy_ready:
            _queued.discard(key)
            _busy.add((folder, layer))
        try:
            _copy_layer(folder, layer, root)
        except OSError:
            pass
        finally:
            with _copy_ready:
                _busy.discard((folder, layer))
                _copy_ready.notify_all()


def _copy_layer(folder: str, layer: int, root: Path | None) -> None:
    staging = stage_dir(folder, root)
    destination = pack_dir(folder, root)
    if staging is None or destination is None or not staging.is_dir():
        return
    destination.mkdir(parents=True, exist_ok=True)
    names = (
        f"layer-{layer:02d}.gate",
        f"layer-{layer:02d}.down",
        f"layer-{layer:02d}.tokens",
        "cursor",
    )
    for name in names:
        source = staging / name
        if not source.is_file():
            return
        _copy_file(source, destination / name)
    for name in names[:3]:
        (staging / name).unlink(missing_ok=True)


def _copy_file(source: Path, destination: Path) -> None:
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with source.open("rb") as incoming, temporary.open("wb") as outgoing:
        while True:
            chunk = incoming.read(_COPY_CHUNK)
            if not chunk:
                break
            outgoing.write(chunk)
        outgoing.flush()
        os.fsync(outgoing.fileno())
    os.replace(temporary, destination)


def _requeue_staging(root: Path | None) -> None:
    staging_root = gram_tmp_dir(root)
    if staging_root is None or gram_dir(root) is None:
        return
    try:
        folders = list(staging_root.iterdir())
    except OSError:
        return
    for folder_dir in folders:
        if not folder_dir.is_dir():
            continue
        for gate in folder_dir.glob("layer-*.gate"):
            stem = gate.stem
            try:
                layer = int(stem.split("-", 1)[1])
            except (IndexError, ValueError):
                continue
            down = folder_dir / f"layer-{layer:02d}.down"
            tokens = folder_dir / f"layer-{layer:02d}.tokens"
            if down.is_file() and tokens.is_file():
                _enqueue_copy(folder_dir.name, layer, root)
