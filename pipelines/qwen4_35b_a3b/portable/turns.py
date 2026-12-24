"""Finished-turn store for replay FOEM.

A finished request writes prompt ids, kept decode ids, and the still and
video bytes under ``~/.favlo/telemetry/<folder>/turns/``. The cap is the
root registry key ``foem_turns``. The default is 256. ``foem`` replays the
newest turns. The count is the root registry key ``foem_replay``. The
default is 64.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

from favlo.logs import favlo_home
from favlo.registry import load_registry, save_registry

DEFAULT_TURNS = 256
DEFAULT_REPLAY = 64


def foem_turns(root: Path | None = None) -> int:
    raw = load_registry(root).get("foem_turns")
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        return DEFAULT_TURNS
    return raw


def set_foem_turns(count: int, root: Path | None = None) -> int:
    value = int(count)
    if value < 1:
        message = "foem_turns must be at least 1"
        raise ValueError(message)
    data = load_registry(root)
    data["foem_turns"] = value
    save_registry(data, root)
    return value


def foem_replay(root: Path | None = None) -> int:
    raw = load_registry(root).get("foem_replay")
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        return DEFAULT_REPLAY
    return raw


def set_foem_replay(count: int, root: Path | None = None) -> int:
    value = int(count)
    if value < 1:
        message = "foem_replay must be at least 1"
        raise ValueError(message)
    data = load_registry(root)
    data["foem_replay"] = value
    save_registry(data, root)
    return value


def turns_dir(folder: str, home: Path | None = None) -> Path:
    name = Path(folder).name
    if name in ("", ".", ".."):
        message = "turn folder is empty"
        raise ValueError(message)
    base = favlo_home() if home is None else Path(home)
    return base / "telemetry" / name / "turns"


def list_turns(folder: str, home: Path | None = None) -> list[Path]:
    root = turns_dir(folder, home)
    if not root.is_dir():
        return []
    return sorted(path for path in root.iterdir() if path.is_dir() and not path.name.startswith("."))


def replay_turns(
    folder: str,
    count: int,
    home: Path | None = None,
) -> list[Path]:
    """The newest ``count`` stored turns, oldest of that slice first."""
    limit = int(count)
    if limit < 1:
        message = "foem replay count must be at least 1"
        raise ValueError(message)
    turns = list_turns(folder, home)
    return turns[-limit:]


def load_turn(path: Path) -> dict[str, Any]:
    meta = json.loads((path / "meta.json").read_text())
    images = [item.read_bytes() for item in sorted(path.glob("image-*.bin"))]
    videos: list[tuple[bytes, float]] = []
    fps = meta.get("video_fps") or []
    for index, item in enumerate(sorted(path.glob("video-*.bin"))):
        rate = float(fps[index]) if index < len(fps) else 0.0
        videos.append((item.read_bytes(), rate))
    return {
        "prompt": [int(token) for token in meta["prompt"]],
        "decode": [int(token) for token in meta["decode"]],
        "images": images,
        "videos": videos,
    }


def write_turn(
    folder: str,
    prompt: list[int],
    decode: list[int],
    images: list[bytes],
    videos: list[tuple[bytes, float]],
    *,
    home: Path | None = None,
    root: Path | None = None,
) -> Path:
    store = turns_dir(folder, home)
    store.mkdir(parents=True, exist_ok=True)
    name = f"{time.time_ns():020d}"
    temporary = store / f".{name}.tmp"
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir()
    meta = {
        "prompt": [int(token) for token in prompt],
        "decode": [int(token) for token in decode],
        "video_fps": [float(rate) for _blob, rate in videos],
    }
    _write_bytes(temporary / "meta.json", (json.dumps(meta) + "\n").encode())
    for index, blob in enumerate(images):
        _write_bytes(temporary / f"image-{index:02d}.bin", blob)
    for index, (blob, _rate) in enumerate(videos):
        _write_bytes(temporary / f"video-{index:02d}.bin", blob)
    final = store / name
    os.replace(temporary, final)
    _trim(store, foem_turns(root))
    return final


def finish_store(runtime: Any, selection: Any, *, complete: bool, home: Path | None = None, root: Path | None = None) -> None:
    if not complete or not getattr(runtime, "_turn_done", False):
        return
    prompt = getattr(runtime, "_foem_prompt", None)
    if not isinstance(prompt, list):
        return
    folder = _folder(runtime, selection)
    if not folder:
        return
    write_turn(
        folder,
        prompt,
        list(getattr(runtime, "_foem_decode", []) or []),
        list(getattr(runtime, "_foem_images", []) or []),
        list(getattr(runtime, "_foem_videos", []) or []),
        home=home,
        root=root,
    )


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


def _trim(store: Path, cap: int) -> None:
    turns = sorted(path for path in store.iterdir() if path.is_dir() and not path.name.startswith("."))
    extra = len(turns) - int(cap)
    for path in turns[: max(extra, 0)]:
        shutil.rmtree(path)


def _write_bytes(path: Path, blob: bytes) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(blob)
    from qwen4_35b_a3b.portable.layout import fsync_file

    fsync_file(temporary)
    os.replace(temporary, path)
