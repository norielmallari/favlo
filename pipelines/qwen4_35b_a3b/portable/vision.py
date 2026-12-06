"""Vision tower for one still. The language prefill overwrites image-pad rows.

The patch embed is the flattened Conv3d. Position rows are a bilinear sample of
the 48 by 48 table, then reordered into 2 by 2 merge blocks. Each block is
LayerNorm, full attention, and a tanh GELU MLP. The merger LayerNorms each
patch, concatenates the block, and applies erf GELU. A repeat of those bytes
is read from ``~/.favlo/vision-cache/qwen4_35b_a3b/``.
"""

from __future__ import annotations

import base64
import hashlib
import math
from typing import Any

import numpy as np

from favlo.memory import memory as weights

PATCH = 16
TEMPORAL = 2
MERGE = 2
FACTOR = PATCH * MERGE
HIDDEN = 1152
HEADS = 16
HEAD = 72
INTER = 4304
OUT = 2048
DEPTH = 27
GRID = 48
CHANNELS = 3
PATCH_DIM = CHANNELS * TEMPORAL * PATCH * PATCH
MERGE_DIM = HIDDEN * MERGE * MERGE
MIN_PIXELS = 65536
MAX_PIXELS = 16777216
EPS = np.float32(1e-6)
THETA = 10000.0
_SCALE = np.float32(1.0 / np.sqrt(HEAD))


def install(
    engine: Any,
    ids: list[int],
    images: list[bytes],
    image_id: int,
    console: Any,
) -> tuple[list[int], dict[int, bytes]]:
    """Expand each image pad and return fp16 rows keyed by prompt index."""
    if not images:
        return ids, {}
    rows = [_embed(engine, blob, console) for blob in images]
    expanded, spans = _expand(ids, [int(row.shape[0]) for row in rows], image_id)
    placed: dict[int, bytes] = {}
    for start, row in zip(spans, rows, strict=True):
        packed = np.ascontiguousarray(row, dtype=np.float16)
        for offset in range(int(packed.shape[0])):
            placed[start + offset] = packed[offset].tobytes()
    return expanded, placed


def _embed(engine: Any, blob: bytes, console: Any) -> np.ndarray:
    key = (str(engine.record.root), hashlib.sha256(blob).digest(), MIN_PIXELS, MAX_PIXELS)
    cached = _load(key)
    if cached is not None:
        _note(console, "cache", int(cached.shape[0]))
        return cached
    rgb = _decode(blob)
    pixels, grid_h, grid_w = _pack(rgb)
    _note(console, "patches", int(pixels.shape[0]))
    hidden = _project(engine, pixels, "model.visual.patch_embed.proj")
    table = _weight(engine, "model.visual.pos_embed.weight")
    hidden = hidden + _positions(table, grid_h, grid_w)
    cos, sin = _rotary(grid_h, grid_w)
    for layer in range(DEPTH):
        hidden = _block(engine, hidden, layer, cos, sin)
    normed = _layernorm(hidden, *_norm(engine, "model.visual.merger.norm"))
    merged = normed.reshape(-1, MERGE_DIM)
    packed = _linear(engine, merged, "model.visual.merger.linear_fc1")
    packed = _gelu(packed, erf=True)
    embedded = _linear(engine, packed, "model.visual.merger.linear_fc2")
    if not np.isfinite(embedded).all():
        message = "vision embedding is not finite"
        raise RuntimeError(message)
    _note(console, "merged", int(embedded.shape[0]))
    _store(key, embedded)
    return embedded


def _block(
    engine: Any,
    hidden: np.ndarray,
    layer: int,
    cos: np.ndarray,
    sin: np.ndarray,
) -> np.ndarray:
    base = f"model.visual.blocks.{layer}."
    normed = _layernorm(hidden, *_norm(engine, base + "norm1"))
    qkv = _linear(engine, normed, base + "attn.qkv")
    query, key, value = np.split(qkv, 3, axis=1)
    query = _rope(query.reshape(-1, HEADS, HEAD), cos, sin)
    key = _rope(key.reshape(-1, HEADS, HEAD), cos, sin)
    mixed = _attend(query, key, value.reshape(-1, HEADS, HEAD))
    hidden = hidden + _linear(engine, mixed, base + "attn.proj")
    normed = _layernorm(hidden, *_norm(engine, base + "norm2"))
    mixed = _gelu(_linear(engine, normed, base + "mlp.linear_fc1"), erf=False)
    return hidden + _linear(engine, mixed, base + "mlp.linear_fc2")


def _attend(query: np.ndarray, key: np.ndarray, value: np.ndarray) -> np.ndarray:
    qh = np.swapaxes(query, 0, 1)
    kh = np.swapaxes(key, 0, 1)
    vh = np.swapaxes(value, 0, 1)
    scores = np.matmul(qh, np.swapaxes(kh, 1, 2)) * _SCALE
    scores -= np.max(scores, axis=-1, keepdims=True)
    weights = np.exp(scores)
    weights /= np.sum(weights, axis=-1, keepdims=True)
    out = np.matmul(weights, vh)
    return np.ascontiguousarray(np.swapaxes(out, 0, 1).reshape(query.shape[0], HIDDEN))


def _rope(values: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    left = values[:, :, : HEAD // 2]
    right = values[:, :, HEAD // 2 :]
    table_c = cos[:, None, : HEAD // 2]
    table_s = sin[:, None, : HEAD // 2]
    spun = np.concatenate(
        (left * table_c - right * table_s, right * table_c + left * table_s),
        axis=2,
    )
    return spun


def _rotary(grid_h: int, grid_w: int) -> tuple[np.ndarray, np.ndarray]:
    height, width = _merge_ids(grid_h, grid_w)
    inv = 1.0 / (THETA ** (np.arange(0, HEAD // 2, 2, dtype=np.float64) / (HEAD // 2)))
    freq = np.concatenate((height[:, None] * inv, width[:, None] * inv), axis=1)
    emb = np.concatenate((freq, freq), axis=1)
    return np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)


def _layernorm(rows: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    mean = rows.mean(axis=1, keepdims=True)
    var = np.mean((rows - mean) ** 2, axis=1, keepdims=True)
    normed = (rows - mean) * np.reciprocal(np.sqrt(var + EPS))
    return normed * weight + bias


def _gelu(values: np.ndarray, *, erf: bool) -> np.ndarray:
    if erf:
        scaled = values * np.float32(0.7071067811865476)
        inner = np.vectorize(math.erf, otypes=[np.float64])(scaled)
    else:
        cube = values + np.float32(0.044715) * values**3
        inner = np.tanh(np.float32(0.7978845608028654) * cube)
    return (0.5 * values * (1.0 + inner)).astype(np.float32)


def _linear(engine: Any, rows: np.ndarray, name: str) -> np.ndarray:
    weight = _weight(engine, name + ".weight")
    bias = _weight(engine, name + ".bias")
    flat = weight.reshape(weight.shape[0], -1)
    return rows @ flat.T + bias


def _project(engine: Any, pixels: np.ndarray, name: str) -> np.ndarray:
    return _linear(engine, pixels, name)


def _norm(engine: Any, name: str) -> tuple[np.ndarray, np.ndarray]:
    return _weight(engine, name + ".weight"), _weight(engine, name + ".bias")


def _weight(engine: Any, name: str) -> np.ndarray:
    handle, offset, shape = engine.weight(name)
    raw = weights.load(handle, offset, int(np.prod(shape)) * 2)
    return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)


def _expand(ids: list[int], lengths: list[int], image_id: int) -> tuple[list[int], list[int]]:
    out: list[int] = []
    spans: list[int] = []
    index = 0
    for token in ids:
        if token != image_id:
            out.append(int(token))
            continue
        if index >= len(lengths):
            message = "the prompt has more image pads than images"
            raise RuntimeError(message)
        spans.append(len(out))
        out.extend([image_id] * lengths[index])
        index += 1
    if index != len(lengths):
        message = "the prompt has fewer image pads than images"
        raise RuntimeError(message)
    return out, spans


def _pack(rgb: np.ndarray) -> tuple[np.ndarray, int, int]:
    height, width = _smart_size(int(rgb.shape[0]), int(rgb.shape[1]))
    if rgb.shape[0] != height or rgb.shape[1] != width:
        rgb = _resize(rgb, height, width)
    values = (rgb.astype(np.float32) / np.float32(255.0) - np.float32(0.5)) / np.float32(0.5)
    grid_h = height // PATCH
    grid_w = width // PATCH
    frames = np.stack([values] * TEMPORAL, axis=0)
    frames = frames.reshape(
        1, TEMPORAL, grid_h // MERGE, MERGE, PATCH, grid_w // MERGE, MERGE, PATCH, CHANNELS
    )
    frames = frames.transpose(0, 2, 5, 3, 6, 8, 1, 4, 7)
    return np.ascontiguousarray(frames.reshape(-1, PATCH_DIM), dtype=np.float32), grid_h, grid_w


def _positions(table: np.ndarray, grid_h: int, grid_w: int) -> np.ndarray:
    side = GRID
    h_idx = np.linspace(0, side - 1, grid_h, dtype=np.float64)
    w_idx = np.linspace(0, side - 1, grid_w, dtype=np.float64)
    h_floor = np.floor(h_idx).astype(np.int64)
    w_floor = np.floor(w_idx).astype(np.int64)
    h_ceil = np.minimum(h_floor + 1, side - 1)
    w_ceil = np.minimum(w_floor + 1, side - 1)
    dh = (h_idx - h_floor)[:, None]
    dw = (w_idx - w_floor)[None, :]
    w11 = dh * dw
    w10 = dh - w11
    w01 = dw - w11
    w00 = 1.0 - dh - w01
    hf = h_floor[:, None]
    wf = w_floor[None, :]
    acc = (
        table[hf * side + wf] * w00[..., None]
        + table[hf * side + w_ceil[None, :]] * w01[..., None]
        + table[h_ceil[:, None] * side + wf] * w10[..., None]
        + table[h_ceil[:, None] * side + w_ceil[None, :]] * w11[..., None]
    )
    acc = acc.reshape(grid_h // MERGE, MERGE, grid_w // MERGE, MERGE, HIDDEN)
    return np.ascontiguousarray(acc.transpose(0, 2, 1, 3, 4).reshape(-1, HIDDEN), dtype=np.float32)


def _merge_ids(grid_h: int, grid_w: int) -> tuple[np.ndarray, np.ndarray]:
    height = np.arange(grid_h, dtype=np.int64)[:, None].repeat(grid_w, axis=1)
    width = np.arange(grid_w, dtype=np.int64)[None, :].repeat(grid_h, axis=0)
    height = height.reshape(grid_h // MERGE, MERGE, grid_w // MERGE, MERGE)
    width = width.reshape(grid_h // MERGE, MERGE, grid_w // MERGE, MERGE)
    return height.transpose(0, 2, 1, 3).reshape(-1), width.transpose(0, 2, 1, 3).reshape(-1)


def _smart_size(height: int, width: int) -> tuple[int, int]:
    h_bar = max(FACTOR, round(height / FACTOR) * FACTOR)
    w_bar = max(FACTOR, round(width / FACTOR) * FACTOR)
    if h_bar * w_bar > MAX_PIXELS:
        beta = ((height * width) / MAX_PIXELS) ** 0.5
        h_bar = max(FACTOR, int(height / beta / FACTOR) * FACTOR)
        w_bar = max(FACTOR, int(width / beta / FACTOR) * FACTOR)
    elif h_bar * w_bar < MIN_PIXELS:
        beta = (MIN_PIXELS / (height * width)) ** 0.5
        h_bar = int(np.ceil(height * beta / FACTOR) * FACTOR)
        w_bar = int(np.ceil(width * beta / FACTOR) * FACTOR)
    return int(h_bar), int(w_bar)


def _resize(image: np.ndarray, height: int, width: int) -> np.ndarray:
    src_h, src_w, _channels = image.shape
    y = np.linspace(0, src_h - 1, height)
    x = np.linspace(0, src_w - 1, width)
    y0 = np.floor(y).astype(np.int32)
    x0 = np.floor(x).astype(np.int32)
    y1 = np.minimum(y0 + 1, src_h - 1)
    x1 = np.minimum(x0 + 1, src_w - 1)
    wy = (y - y0).astype(np.float32)[:, None, None]
    wx = (x - x0).astype(np.float32)[None, :, None]
    top = image[y0[:, None], x0[None, :]].astype(np.float32) * (1.0 - wx)
    top += image[y0[:, None], x1[None, :]].astype(np.float32) * wx
    bot = image[y1[:, None], x0[None, :]].astype(np.float32) * (1.0 - wx)
    bot += image[y1[:, None], x1[None, :]].astype(np.float32) * wx
    return np.rint(np.clip(top * (1.0 - wy) + bot * wy, 0, 255)).astype(np.uint8)


def _decode(blob: bytes) -> np.ndarray:
    from AppKit import NSBitmapImageRep
    from Foundation import NSData

    data = NSData.dataWithBytes_length_(blob, len(blob))
    rep = NSBitmapImageRep.imageRepWithData_(data)
    if rep is None:
        message = "image format is unsupported"
        raise RuntimeError(message)
    width = int(rep.pixelsWide())
    height = int(rep.pixelsHigh())
    channels = int(rep.bitsPerPixel()) // 8
    row_bytes = int(rep.bytesPerRow())
    planar = bool(rep.isPlanar())
    if width < 1 or height < 1 or channels < 3 or int(rep.bitsPerSample()) != 8 or planar:
        message = "image format is unsupported"
        raise RuntimeError(message)
    raw = np.frombuffer(rep.bitmapData(), dtype=np.uint8, count=row_bytes * height)
    view = raw.reshape(height, row_bytes)[:, : width * channels]
    return np.ascontiguousarray(view.reshape(height, width, channels)[:, :, :3])


def image_bytes(part: dict) -> bytes | None:
    """The still in one content part, or None when the part is text."""
    kind = part.get("type")
    named = kind in {"image", "image_url", "input_image"}
    if not named and "image" not in part and "image_url" not in part:
        return None
    raw = part.get("image_url", part.get("image"))
    if isinstance(raw, dict):
        raw = raw.get("url")
    if not isinstance(raw, str) or not raw:
        message = "image part has no data"
        raise RuntimeError(message)
    if raw.startswith("data:"):
        header, _, payload = raw.partition(",")
        if "base64" not in header:
            message = "image data url is not base64"
            raise RuntimeError(message)
        return base64.b64decode("".join(payload.split()), validate=True)
    return base64.b64decode(raw, validate=True)


def _note(console: Any, kind: str, count: int) -> None:
    if console is not None:
        console.note("vision", kind=kind, count=count)


def _path(key: tuple[Any, ...]):
    from favlo.vision_cache import cache_path

    root, digest, low, high = key
    return cache_path("qwen4_35b_a3b", str(root), digest, int(low), int(high))


def _load(key: tuple[Any, ...]) -> np.ndarray | None:
    from favlo.vision_cache import load_cache

    body = load_cache(_path(key))
    if body is None or "embedded" not in body:
        return None
    return body["embedded"]


def _store(key: tuple[Any, ...], embedded: np.ndarray) -> None:
    from favlo.vision_cache import store_cache

    store_cache(_path(key), {"embedded": np.ascontiguousarray(embedded, dtype=np.float32)})
