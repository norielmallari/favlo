"""Vision tower for one still. The language prefill overwrites image-pad rows.

The patch embed is the flattened Conv3d. Position rows are a bilinear sample of
the 48 by 48 table, then reordered into 2 by 2 merge blocks. Each block is
LayerNorm, full attention, and a tanh GELU MLP on device. The merger
LayerNorms each patch, concatenates the block, and applies erf GELU. The
vision file is loaded for that tower and released after the merged rows are
stored. A repeat of those bytes is read from ``~/.favlo/vision-cache/qwen4_35b_a3b/``.
"""

from __future__ import annotations

import base64
import ctypes
import hashlib
from typing import Any

import numpy as np

from favlo.memory import bind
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
EPS = 1e-6
THETA = 10000.0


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
    engine.record.vision()
    try:
        table = _weight(engine, "model.visual.pos_embed.weight")
        pos = _positions(table, grid_h, grid_w)
        cos, sin = _rotary(grid_h, grid_w)
        embedded = _tower(engine, pixels, pos, cos, sin)
    finally:
        engine.record.drop_vision()
    if not np.isfinite(embedded).all():
        message = "vision embedding is not finite"
        raise RuntimeError(message)
    _note(console, "merged", int(embedded.shape[0]))
    _store(key, embedded)
    return embedded


def _tower(
    engine: Any,
    pixels: np.ndarray,
    pos: np.ndarray,
    cos: np.ndarray,
    sin: np.ndarray,
) -> np.ndarray:
    """Merged rows. The vision weights are already resident."""
    patches = int(pixels.shape[0])
    merged = patches // (MERGE * MERGE)
    pad = (patches + 63) // 64 * 64
    buffers = _VisionBuffers(engine, patches, pad)
    try:
        _upload(buffers.pixels, pixels)
        _upload(buffers.pos, pos)
        _upload(buffers.cos, cos)
        _upload(buffers.sin, sin)
        command, encoder = engine.lib.encode()
        held: list[Any] = []
        _linear(
            engine, encoder, held, buffers.pixels, patches, PATCH_DIM,
            "model.visual.patch_embed.proj", buffers.hidden, HIDDEN, buffers,
        )
        _residual(encoder, held, engine, buffers.hidden, buffers.pos, patches * HIDDEN)
        for layer in range(DEPTH):
            _block(engine, encoder, held, buffers, layer, patches)
        _layernorm(
            encoder, held, engine, buffers.hidden, "model.visual.merger.norm",
            buffers.normed, patches,
        )
        _linear(
            engine, encoder, held, buffers.normed, merged, MERGE_DIM,
            "model.visual.merger.linear_fc1", buffers.packed, MERGE_DIM, buffers,
        )
        _gelu(encoder, held, engine, buffers.packed, merged * MERGE_DIM, erf=True)
        _linear(
            engine, encoder, held, buffers.packed, merged, MERGE_DIM,
            "model.visual.merger.linear_fc2", buffers.out, OUT, buffers,
        )
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        raw = weights.load(buffers.out, 0, merged * OUT * 4)
    finally:
        buffers.release()
    return np.frombuffer(raw, dtype=np.float32).reshape(merged, OUT).copy()


class _VisionBuffers:
    def __init__(self, engine: Any, patches: int, pad: int) -> None:
        self._held: list[Any] = []
        wide = pad * MERGE_DIM
        self.hidden = self._alloc(engine, patches * HIDDEN * 4)
        self.normed = self._alloc(engine, patches * HIDDEN * 4)
        self.packed = self._alloc(engine, patches * INTER * 4)
        self.wide = self._alloc(engine, wide * 4)
        self.half = self._alloc(engine, wide * 2)
        self.q = self._alloc(engine, patches * HIDDEN * 4)
        self.k = self._alloc(engine, patches * HIDDEN * 4)
        self.v = self._alloc(engine, patches * HIDDEN * 4)
        self.y = self._alloc(engine, patches * HIDDEN * 4)
        self.cos = self._alloc(engine, patches * HEAD * 4)
        self.sin = self._alloc(engine, patches * HEAD * 4)
        self.pos = self._alloc(engine, patches * HIDDEN * 4)
        self.pixels = self._alloc(engine, patches * PATCH_DIM * 4)
        self.out = self._alloc(engine, (patches // (MERGE * MERGE)) * OUT * 4)

    def _alloc(self, engine: Any, nbytes: int):
        handle = weights.allocate(max(nbytes, 16), owner=engine.owner, storage="shared")
        self._held.append(handle)
        return handle

    def release(self) -> None:
        for handle in self._held:
            handle.release()
        self._held.clear()


def _block(engine, encoder, held, buffers: _VisionBuffers, layer: int, patches: int) -> None:
    base = f"model.visual.blocks.{layer}."
    _layernorm(encoder, held, engine, buffers.hidden, base + "norm1", buffers.normed, patches)
    _linear(
        engine, encoder, held, buffers.normed, patches, HIDDEN,
        base + "attn.qkv", buffers.packed, HIDDEN * 3, buffers,
    )
    _kernel(
        encoder, held, engine, "vision_split_qkv",
        (buffers.packed, buffers.q, buffers.k, buffers.v),
        (patches,), (1152, patches), 32,
    )
    _groups(
        encoder, held, engine, "vision_rope72",
        (buffers.q, buffers.cos, buffers.sin), (patches,), patches, 1, 256,
    )
    _groups(
        encoder, held, engine, "vision_rope72",
        (buffers.k, buffers.cos, buffers.sin), (patches,), patches, 1, 256,
    )
    _groups(
        encoder, held, engine, "vision_attend72",
        (buffers.q, buffers.k, buffers.v, buffers.y),
        (patches,), HEADS, patches, 96,
    )
    _linear(
        engine, encoder, held, buffers.y, patches, HIDDEN,
        base + "attn.proj", buffers.normed, HIDDEN, buffers,
    )
    _residual(encoder, held, engine, buffers.hidden, buffers.normed, patches * HIDDEN)
    _layernorm(encoder, held, engine, buffers.hidden, base + "norm2", buffers.normed, patches)
    _linear(
        engine, encoder, held, buffers.normed, patches, HIDDEN,
        base + "mlp.linear_fc1", buffers.packed, INTER, buffers,
    )
    _gelu(encoder, held, engine, buffers.packed, patches * INTER, erf=False)
    _linear(
        engine, encoder, held, buffers.packed, patches, INTER,
        base + "mlp.linear_fc2", buffers.normed, HIDDEN, buffers,
    )
    _residual(encoder, held, engine, buffers.hidden, buffers.normed, patches * HIDDEN)


def _linear(
    engine, encoder, held, source, rows: int, inner: int, name: str, dest, cols: int, buffers,
) -> None:
    handle, offset, _shape = engine.weight(name + ".weight")
    bias, bias_at, _bias_shape = engine.weight(name + ".bias")
    pad = (rows + 63) // 64 * 64
    _kernel(
        encoder, held, engine, "vision_cast_half",
        (source, buffers.half), (rows, pad, inner), (pad * inner,), 256,
    )
    aligned = cols // 64 * 64
    if aligned:
        engine.lib.matmul(
            encoder, "matmul_f16", buffers.half, (handle, offset), buffers.wide,
            rows, aligned, inner, out_stride=aligned, held=held,
        )
    _kernel(
        encoder, held, engine, "vision_add_bias",
        (buffers.wide, (bias, bias_at), dest),
        (rows, cols, aligned, aligned), (cols, rows), 32,
    )
    tail = cols - aligned
    if tail:
        _kernel(
            encoder, held, engine, "vision_tail_f16",
            (buffers.half, (handle, offset + aligned * inner * 2), (bias, bias_at), dest),
            (rows, tail, inner, aligned, cols), (tail, rows), 32,
        )


def _layernorm(encoder, held, engine, source, name: str, dest, rows: int) -> None:
    gain, gain_at, _shape = engine.weight(name + ".weight")
    shift, shift_at, _bias = engine.weight(name + ".bias")
    _groups(
        encoder, held, engine, "vision_layernorm",
        (source, (gain, gain_at), (shift, shift_at), dest),
        (HIDDEN, float(EPS)), rows, 1, 256,
    )


def _residual(encoder, held, engine, left, right, count: int) -> None:
    _kernel(encoder, held, engine, "vision_residual", (left, right), (), (count,), 256)


def _gelu(encoder, held, engine, values, count: int, *, erf: bool) -> None:
    name = "vision_gelu_erf" if erf else "vision_gelu_tanh"
    _kernel(encoder, held, engine, name, (values,), (), (count,), 256)


def _kernel(encoder, held, engine, name: str, buffers, uniforms, grid, threads: int) -> None:
    width = grid[0]
    height = grid[1] if len(grid) > 1 else 1
    _bind(encoder, held, engine, name, buffers, uniforms)
    encoder.dispatchThreads_threadsPerThreadgroup_(
        _mtl(width, height), _mtl(threads),
    )


def _groups(
    encoder, held, engine, name, buffers, uniforms, groups: int, rows: int, threads: int,
) -> None:
    _bind(encoder, held, engine, name, buffers, uniforms)
    encoder.dispatchThreadgroups_threadsPerThreadgroup_(_mtl(groups, rows), _mtl(threads))


def _bind(encoder, held, engine, name: str, buffers, uniforms) -> None:
    encoder.setComputePipelineState_(engine.lib.pipelines[name])
    for index, item in enumerate(buffers):
        if isinstance(item, tuple):
            bind(encoder, index, item[0], int(item[1]))
        else:
            bind(encoder, index, item)
    for offset, value in enumerate(uniforms):
        if isinstance(value, float):
            raw = ctypes.c_float(value)
        else:
            raw = ctypes.c_uint32(int(value))
        held.append(raw)
        encoder.setBytes_length_atIndex_(raw, 4, len(buffers) + offset)


def _upload(handle, values: np.ndarray) -> None:
    weights.store(handle, 0, np.ascontiguousarray(values, dtype=np.float32).tobytes())


def _mtl(width: int, height: int = 1):
    import Metal

    return Metal.MTLSizeMake(width, height, 1)


def _rotary(grid_h: int, grid_w: int) -> tuple[np.ndarray, np.ndarray]:
    height, width = _merge_ids(grid_h, grid_w)
    inv = 1.0 / (THETA ** (np.arange(0, HEAD // 2, 2, dtype=np.float64) / (HEAD // 2)))
    freq = np.concatenate((height[:, None] * inv, width[:, None] * inv), axis=1)
    emb = np.concatenate((freq, freq), axis=1)
    return np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)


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
