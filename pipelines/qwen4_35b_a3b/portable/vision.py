"""Vision tower for one still. The language prefill overwrites image-pad rows.

The patch embed is the flattened Conv3d. Position rows are a bilinear sample of
the 48 by 48 table on device, then reordered into 2 by 2 merge blocks. Each
block is LayerNorm, full attention, and a tanh GELU MLP. Linears and the
attention windows are NAX ``matmul2d``. The merger LayerNorms each patch,
concatenates the block, and applies erf GELU. The vision file is loaded for
that tower and released after the merged rows are stored. A repeat of those
bytes is read from ``~/.favlo/vision-cache/qwen4_35b_a3b/``.
"""

from __future__ import annotations

import base64
import ctypes
import hashlib
import json
import math
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from qwen4_35b_a3b.portable.progress import VisionRow


def _cuda() -> bool:
    from favlo.host import select_device

    return select_device(("metal41", "cuda")) == "cuda"


def _weights():
    from favlo.memory import memory as weights

    return weights


def _bind(encoder, index, handle, offset: int = 0) -> None:
    from favlo.memory import bind

    bind(encoder, index, handle, offset)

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
VIDEO_MIN_PIXELS = 4096
VIDEO_MAX_PIXELS = 25165824
MIN_VIDEO_FRAMES = 4
MAX_VIDEO_FRAMES = 768
DEFAULT_FPS = 2.0
EPS = 1e-6
THETA = 10000.0
HEAD_PAD = 128
INTER_PAD = 4352
WIN = 2048


def install(
    engine: Any,
    ids: list[int],
    images: list[bytes],
    image_id: int,
    console: Any,
    *,
    videos: list[tuple[bytes, float]] | None = None,
    video_id: int | None = None,
    vision_start: int | None = None,
    vision_end: int | None = None,
    encode_text: Any = None,
) -> tuple[list[int], dict[int, bytes]]:
    """Expand each image pad and each video, and return fp16 rows keyed by prompt index."""
    expanded = ids
    placed: dict[int, bytes] = {}
    if images:
        rows = [_embed(engine, blob, console) for blob in images]
        expanded, spans = _expand(expanded, [int(row.shape[0]) for row in rows], image_id)
        for start, row in zip(spans, rows, strict=True):
            _place(placed, start, row)
    if videos:
        if video_id is None or vision_start is None or vision_end is None or encode_text is None:
            message = "video expansion needs the vision token ids"
            raise RuntimeError(message)
        clips = [_video_rows(engine, blob, fps, console) for blob, fps in videos]
        meta = [[(time, int(row.shape[0])) for row, time in clip] for clip in clips]
        expanded, spans = expand_video_ids(
            expanded, meta, int(video_id), int(vision_start), int(vision_end), encode_text
        )
        flat = [row for clip in clips for row, _time in clip]
        for start, row in zip(spans, flat, strict=True):
            _place(placed, start, row)
    return expanded, placed


def _place(placed: dict[int, bytes], start: int, row: np.ndarray) -> None:
    packed = np.ascontiguousarray(row, dtype=np.float16)
    for offset in range(int(packed.shape[0])):
        placed[start + offset] = packed[offset].tobytes()


def _embed(engine: Any, blob: bytes, console: Any) -> np.ndarray:
    key = (str(engine.record.root), hashlib.sha256(blob).digest(), MIN_PIXELS, MAX_PIXELS)
    cached = _load(key)
    if cached is not None:
        _note(console, "cache", int(cached.shape[0]))
        return cached
    from favlo.still import as_rgb, decode_still

    rgb = as_rgb(decode_still(blob))
    engine.record.vision()
    try:
        embedded = _project(engine, _pack_frames([rgb, rgb]), console)
    finally:
        engine.record.drop_vision()
    _store(key, embedded)
    return embedded


def _video_rows(engine: Any, blob: bytes, fps: float, console: Any) -> list[tuple[np.ndarray, float]]:
    """One merged pair per row. Two source frames share one temporal patch."""
    sampled, source_fps, indices = _sample_frames(blob, fps)
    pairs = pair_frames(sampled)
    times = timestamps(indices, source_fps)
    if len(times) != len(pairs):
        message = "video timestamps do not match the paired frames"
        raise RuntimeError(message)
    digest = hashlib.sha256(blob).digest()
    picked = _pad_indices(indices)
    size = video_size(len(indices), int(sampled[0].shape[0]), int(sampled[0].shape[1]))
    pending: list[tuple[tuple, tuple[np.ndarray, np.ndarray], float, np.ndarray | None]] = []
    for index, (pair, stamp) in enumerate(zip(pairs, times, strict=True)):
        pair_ids = picked[index * TEMPORAL : (index + 1) * TEMPORAL]
        token = struct.pack("<ii", pair_ids[0], pair_ids[1]) + struct.pack("<f", fps)
        key = (
            str(engine.record.root),
            hashlib.sha256(digest + token).digest(),
            VIDEO_MIN_PIXELS,
            VIDEO_MAX_PIXELS,
        )
        pending.append((key, pair, stamp, _load(key)))
    rows: list[tuple[np.ndarray, float]] = []
    if any(cached is None for _key, _pair, _stamp, cached in pending):
        engine.record.vision()
        try:
            for key, pair, stamp, cached in pending:
                if cached is None:
                    cached = _project(engine, _pack_frames(list(pair), size), console)
                    _store(key, cached)
                else:
                    _note(console, "cache", int(cached.shape[0]))
                rows.append((cached, stamp))
        finally:
            engine.record.drop_vision()
        return rows
    for _key, _pair, stamp, cached in pending:
        _note(console, "cache", int(cached.shape[0]))
        rows.append((cached, stamp))
    return rows


def _project(engine: Any, packed: tuple[np.ndarray, int, int], console: Any) -> np.ndarray:
    pixels, grid_h, grid_w = packed
    _note(console, "patches", int(pixels.shape[0]))
    if _cuda():
        from qwen4_35b_a3b.cuda.vision import project

        embedded = project(engine, packed, console)
        _note(console, "merged", int(embedded.shape[0]))
        return embedded
    cos, sin = _rotary(grid_h, grid_w)
    embedded = _tower(engine, pixels, cos, sin, grid_h, grid_w, console)
    if not np.isfinite(embedded).all():
        message = "vision embedding is not finite"
        raise RuntimeError(message)
    _note(console, "merged", int(embedded.shape[0]))
    return embedded


def _tower(
    engine: Any,
    pixels: np.ndarray,
    cos: np.ndarray,
    sin: np.ndarray,
    grid_h: int,
    grid_w: int,
    console: Any,
) -> np.ndarray:
    """Merged rows. The vision weights are already resident."""
    patches = int(pixels.shape[0])
    merged = patches // (MERGE * MERGE)
    pad = (patches + 63) // 64 * 64
    buffers = _VisionBuffers(engine, patches, pad)
    progress = VisionRow(console, DEPTH + 2)
    pipe = _Pipe(engine, progress)
    try:
        _upload(buffers.pixels, pixels)
        _upload(buffers.cos, cos)
        _upload(buffers.sin, sin)

        def patch_embed(encoder, held) -> None:
            handle, offset, _shape = engine.weight("model.visual.pos_embed.weight")
            _kernel(
                encoder, held, engine, "vision_pos",
                ((handle, offset), buffers.pos),
                (grid_h, grid_w), (patches * HIDDEN,), 256,
            )
            _linear(
                engine, encoder, held, buffers.pixels, patches, PATCH_DIM,
                "model.visual.patch_embed.proj", buffers.hidden, HIDDEN, buffers,
            )
            _residual(encoder, held, engine, buffers.hidden, buffers.pos, patches * HIDDEN)

        pipe.submit(patch_embed)
        for layer in range(DEPTH):
            def block(encoder, held, layer=layer) -> None:
                _block(engine, encoder, held, buffers, layer, patches)

            pipe.submit(block)

        def merger(encoder, held) -> None:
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

        pipe.submit(merger)
        pipe.finish()
        raw = _weights().load(buffers.out, 0, merged * OUT * 4)
    finally:
        if pipe.pending is not None:
            pipe.finish()
        progress.close()
        buffers.release()
    return np.frombuffer(raw, dtype=np.float32).reshape(merged, OUT).copy()


class _Pipe:
    """Keep one command buffer in flight while the host encodes the next layer."""

    def __init__(self, engine: Any, progress: VisionRow) -> None:
        self.engine = engine
        self.progress = progress
        self.pending: tuple[Any, list[Any]] | None = None

    def submit(self, encode) -> None:
        command, encoder = self.engine.lib.encode()
        held: list[Any] = []
        encode(encoder, held)
        encoder.endEncoding()
        if self.pending is not None:
            _wait(self.pending[0])
            self.progress.add()
        command.commit()
        self.pending = (command, held)

    def finish(self) -> None:
        if self.pending is None:
            return
        _wait(self.pending[0])
        self.progress.add()
        self.pending = None


def _wait(command: Any) -> None:
    """The held setBytes values stay until the GPU finishes."""
    command.waitUntilCompleted()
    status = int(command.status())
    error = command.error()
    _weights().retire(command)
    if status != 4:
        message = f"command status {status} {error}"
        raise RuntimeError(message)


class _VisionBuffers:
    def __init__(self, engine: Any, patches: int, pad: int) -> None:
        self._held: list[Any] = []
        wide = pad * MERGE_DIM
        win = min(WIN, patches)
        win_pad = (win + 63) // 64 * 64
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
        self.fc1_w = self._alloc(engine, INTER_PAD * HIDDEN * 2)
        self.qpack = self._alloc(engine, pad * HEAD_PAD * 2)
        self.kpack = self._alloc(engine, pad * HEAD_PAD * 2)
        self.vpack = self._alloc(engine, pad * HEAD_PAD * 2)
        self.kwin = self._alloc(engine, win_pad * HEAD_PAD * 2)
        self.vwin = self._alloc(engine, win_pad * HEAD_PAD * 2)
        self.vt = self._alloc(engine, HEAD_PAD * win_pad * 2)
        self.scores = self._alloc(engine, pad * win_pad * 4)
        self.probs = self._alloc(engine, pad * win_pad * 2)
        self.row_max = self._alloc(engine, pad * 4)
        self.row_sum = self._alloc(engine, pad * 4)
        self.row_out = self._alloc(engine, pad * HEAD_PAD * 4)
        self.contrib = self._alloc(engine, pad * HEAD_PAD * 4)

    def _alloc(self, engine: Any, nbytes: int):
        handle = _weights().allocate(max(nbytes, 16), owner=engine.owner, storage="shared")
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
    _attend(engine, encoder, held, buffers, patches)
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


def _attend(engine, encoder, held, buffers: _VisionBuffers, patches: int) -> None:
    """Full attention. Each head scores 2048-key windows with NAX matmul2d."""
    pad = (patches + 63) // 64 * 64
    for head in range(HEADS):
        _kernel(
            encoder, held, engine, "vision_pack_head",
            (buffers.q, buffers.qpack), (patches, pad, head), (pad * HEAD_PAD,), 256,
        )
        _kernel(
            encoder, held, engine, "vision_pack_head",
            (buffers.k, buffers.kpack), (patches, pad, head), (pad * HEAD_PAD,), 256,
        )
        _kernel(
            encoder, held, engine, "vision_pack_head",
            (buffers.v, buffers.vpack), (patches, pad, head), (pad * HEAD_PAD,), 256,
        )
        _kernel(
            encoder, held, engine, "vision_attend_clear",
            (buffers.row_max, buffers.row_sum, buffers.row_out),
            (pad,), (pad * HEAD_PAD,), 256,
        )
        start = 0
        while start < patches:
            valid = min(WIN, patches - start)
            padded = (valid + 63) // 64 * 64
            _kernel(
                encoder, held, engine, "vision_copy_win",
                (buffers.kpack, buffers.kwin),
                (start, valid, padded), (padded * HEAD_PAD,), 256,
            )
            engine.lib.matmul(
                encoder, "matmul_f16", buffers.qpack, buffers.kwin, buffers.scores,
                patches, valid, HEAD_PAD, out_stride=padded, held=held,
            )
            _kernel(
                encoder, held, engine, "vision_attend_window",
                (buffers.scores, buffers.probs, buffers.row_max, buffers.row_sum, buffers.row_out),
                (patches, valid, padded, padded), (patches,), 256,
            )
            extra = pad - patches
            if extra:
                _kernel(
                    encoder, held, engine, "zero_f16",
                    ((buffers.probs, patches * padded * 2),),
                    (), (extra * padded,), 256,
                )
            _kernel(
                encoder, held, engine, "vision_copy_win",
                (buffers.vpack, buffers.vwin),
                (start, valid, padded), (padded * HEAD_PAD,), 256,
            )
            _kernel(
                encoder, held, engine, "vision_transpose_128",
                (buffers.vwin, buffers.vt), (padded,), (padded * HEAD_PAD,), 256,
            )
            engine.lib.matmul(
                encoder, "matmul_f16", buffers.probs, buffers.vt, buffers.contrib,
                patches, HEAD_PAD, padded, out_stride=HEAD_PAD, held=held,
            )
            _kernel(
                encoder, held, engine, "vision_attend_add",
                (buffers.row_out, buffers.contrib), (pad,), (pad * HEAD_PAD,), 256,
            )
            start += valid
        _kernel(
            encoder, held, engine, "vision_attend_store",
            (buffers.row_sum, buffers.row_out, buffers.y),
            (patches, head), (patches * HEAD,), 256,
        )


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
    pad_cols = (cols + 63) // 64 * 64
    weight = (handle, offset)
    if pad_cols != cols:
        _kernel(
            encoder, held, engine, "vision_pad_weight",
            ((handle, offset), buffers.fc1_w),
            (cols, pad_cols, inner), (pad_cols * inner,), 256,
        )
        weight = buffers.fc1_w
    engine.lib.matmul(
        encoder, "matmul_f16", buffers.half, weight, buffers.wide,
        rows, pad_cols, inner, out_stride=pad_cols, held=held,
    )
    _kernel(
        encoder, held, engine, "vision_add_bias",
        (buffers.wide, (bias, bias_at), dest),
        (rows, cols, pad_cols, cols), (cols, rows), 32,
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
            _bind(encoder, index, item[0], int(item[1]))
        else:
            _bind(encoder, index, item)
    for offset, value in enumerate(uniforms):
        if isinstance(value, float):
            raw = ctypes.c_float(value)
        else:
            raw = ctypes.c_uint32(int(value))
        held.append(raw)
        encoder.setBytes_length_atIndex_(raw, 4, len(buffers) + offset)


def _upload(handle, values: np.ndarray) -> None:
    _weights().store(handle, 0, np.ascontiguousarray(values, dtype=np.float32).tobytes())


def _mtl(width: int, height: int = 1):
    import Metal

    return Metal.MTLSizeMake(width, height, 1)


def _rotary(grid_h: int, grid_w: int) -> tuple[np.ndarray, np.ndarray]:
    height, width = _merge_ids(grid_h, grid_w)
    inv = 1.0 / (THETA ** (np.arange(0, HEAD // 2, 2, dtype=np.float64) / (HEAD // 2)))
    freq = np.concatenate((height[:, None] * inv, width[:, None] * inv), axis=1)
    emb = np.concatenate((freq, freq), axis=1)
    return np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)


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


def pair_frames(frames: list[np.ndarray]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Group sampled frames by the temporal patch of two. An odd tail repeats."""
    if not frames:
        return []
    rows = list(frames)
    if len(rows) % TEMPORAL:
        rows.append(rows[-1])
    return [(rows[index], rows[index + 1]) for index in range(0, len(rows), TEMPORAL)]


def sample_indices(total: int, source_fps: float, target_fps: float) -> list[int]:
    """Uniform frame indices. The count is at least four, at most 768, and never past the clip."""
    if total < 1:
        return []
    rate = source_fps if source_fps > 0 else 24.0
    count = int(total / rate * target_fps)
    count = min(max(count, MIN_VIDEO_FRAMES), MAX_VIDEO_FRAMES, total)
    if count < 1:
        return []
    return [int(round(float(value))) for value in np.linspace(0, total - 1, count)]


def timestamps(indices: list[int], source_fps: float) -> list[float]:
    """Midpoint time of each temporal pair, in seconds."""
    picked = _pad_indices(indices)
    if not picked:
        return []
    rate = source_fps if source_fps > 0 else 24.0
    stamps = [index / rate for index in picked]
    return [
        (stamps[index] + stamps[index + TEMPORAL - 1]) / 2
        for index in range(0, len(stamps), TEMPORAL)
    ]


def video_size(frames: int, height: int, width: int) -> tuple[int, int]:
    """Spatial size for one clip. The pixel budget covers every temporal slot."""
    if frames < TEMPORAL:
        message = "video has fewer frames than the temporal patch"
        raise RuntimeError(message)
    factor = FACTOR
    if height < factor or width < factor:
        scale = max(factor / height, factor / width)
        height = int(height * scale)
        width = int(width * scale)
    if max(height, width) / min(height, width) > 200:
        message = "video aspect ratio is too large"
        raise RuntimeError(message)
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    t_bar = math.ceil(frames / TEMPORAL) * TEMPORAL
    video_cap = VIDEO_MAX_PIXELS
    if _cuda():
        video_cap = min(video_cap, _pixel_cap() * t_bar)
    if t_bar * h_bar * w_bar > video_cap:
        beta = math.sqrt((t_bar * height * width) / video_cap)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif t_bar * h_bar * w_bar < VIDEO_MIN_PIXELS:
        beta = math.sqrt(VIDEO_MIN_PIXELS / (t_bar * height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return int(h_bar), int(w_bar)


def _pad_indices(indices: list[int]) -> list[int]:
    if not indices:
        return []
    picked = list(indices)
    if len(picked) % TEMPORAL:
        picked.extend([picked[-1]] * (TEMPORAL - len(picked) % TEMPORAL))
    return picked


def expand_video_ids(
    ids: list[int],
    clips: list[list[tuple[float, int]]],
    video_id: int,
    vision_start: int,
    vision_end: int,
    encode_text: Any,
) -> tuple[list[int], list[int]]:
    """Replace each video placeholder with one timestamped span per merged frame."""
    out: list[int] = []
    spans: list[int] = []
    clip = 0
    index = 0
    while index < len(ids):
        triple = index + 2 < len(ids) and ids[index : index + 3] == [vision_start, video_id, vision_end]
        if not triple:
            out.append(int(ids[index]))
            index += 1
            continue
        if clip >= len(clips):
            message = "the prompt has more video pads than videos"
            raise RuntimeError(message)
        for stamp, length in clips[clip]:
            out.extend(int(token) for token in encode_text(f"<{stamp:.1f} seconds>"))
            out.append(vision_start)
            spans.append(len(out))
            out.extend([video_id] * int(length))
            out.append(vision_end)
        clip += 1
        index += 3
    if clip != len(clips):
        message = "the prompt has fewer video pads than videos"
        raise RuntimeError(message)
    return out, spans


def _pack(rgb: np.ndarray) -> tuple[np.ndarray, int, int]:
    return _pack_frames([rgb, rgb])


def _pack_frames(
    frames: list[np.ndarray], size: tuple[int, int] | None = None
) -> tuple[np.ndarray, int, int]:
    if len(frames) != TEMPORAL:
        message = "a temporal patch needs two frames"
        raise RuntimeError(message)
    if size is None:
        height, width = _smart_size(int(frames[0].shape[0]), int(frames[0].shape[1]))
    else:
        height, width = size
    stacked = []
    for rgb in frames:
        if rgb.shape[0] != height or rgb.shape[1] != width:
            rgb = _resize(rgb, height, width)
        stacked.append((rgb.astype(np.float32) / np.float32(255.0) - np.float32(0.5)) / np.float32(0.5))
    grid_h = height // PATCH
    grid_w = width // PATCH
    block = np.stack(stacked, axis=0)
    block = block.reshape(
        1, TEMPORAL, grid_h // MERGE, MERGE, PATCH, grid_w // MERGE, MERGE, PATCH, CHANNELS
    )
    block = block.transpose(0, 2, 5, 3, 6, 8, 1, 4, 7)
    return np.ascontiguousarray(block.reshape(-1, PATCH_DIM), dtype=np.float32), grid_h, grid_w


def _sample_frames(blob: bytes, fps: float) -> tuple[list[np.ndarray], float, list[int]]:
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        message = "video decode needs ffmpeg"
        raise RuntimeError(message)
    handle = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    path = Path(handle.name)
    try:
        handle.write(blob)
        handle.close()
        width, height, source, total = _probe(path)
        indices = sample_indices(total, source, fps)
        if not indices:
            message = "video decode returned no frames"
            raise RuntimeError(message)
        unique = list(dict.fromkeys(indices))
        raw = _ffmpeg_frames(path, unique)
    finally:
        path.unlink(missing_ok=True)
    frame = width * height * CHANNELS
    if frame < 1 or len(raw) != frame * len(unique):
        message = "video decode returned no frames"
        raise RuntimeError(message)
    decoded = [
        np.frombuffer(raw[index * frame : (index + 1) * frame], dtype=np.uint8)
        .reshape(height, width, CHANNELS)
        .copy()
        for index in range(len(unique))
    ]
    by_index = dict(zip(unique, decoded, strict=True))
    return [by_index[index] for index in indices], source, indices


def _probe(path: Path) -> tuple[int, int, float, int]:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,avg_frame_rate,nb_frames,duration",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        message = "video probe failed"
        raise RuntimeError(message)
    payload = json.loads(result.stdout.decode("utf-8", "replace") or "{}")
    streams = payload.get("streams") or []
    if not streams:
        message = "video has no picture stream"
        raise RuntimeError(message)
    stream = streams[0]
    width = int(stream.get("width") or 0)
    height = int(stream.get("height") or 0)
    rate = str(stream.get("avg_frame_rate") or "0/1")
    num, _, den = rate.partition("/")
    source = float(num) / float(den or 1)
    if width < 1 or height < 1:
        message = "video has no picture stream"
        raise RuntimeError(message)
    source = source if source > 0 else 24.0
    total = _frame_count(stream, source)
    if total < 1:
        message = "video decode returned no frames"
        raise RuntimeError(message)
    return width, height, source, total


def _frame_count(stream: dict, source: float) -> int:
    raw = stream.get("nb_frames")
    if isinstance(raw, str) and raw.isdigit():
        return int(raw)
    try:
        seconds = float(stream.get("duration") or 0)
    except (TypeError, ValueError):
        seconds = 0.0
    if seconds > 0 and source > 0:
        return max(1, int(round(seconds * source)))
    return 0


def _ffmpeg_frames(path: Path, indices: list[int]) -> bytes:
    picked = "+".join(f"eq(n\\,{index})" for index in indices)
    result = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-vf",
            f"select={picked}",
            "-fps_mode",
            "vfr",
            "-frames:v",
            str(len(indices)),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ],
        capture_output=True,
        check=False,
    )
    if result.returncode != 0 or not result.stdout:
        message = "video decode failed"
        raise RuntimeError(message)
    return result.stdout


def _merge_ids(grid_h: int, grid_w: int) -> tuple[np.ndarray, np.ndarray]:
    height = np.arange(grid_h, dtype=np.int64)[:, None].repeat(grid_w, axis=1)
    width = np.arange(grid_w, dtype=np.int64)[None, :].repeat(grid_h, axis=0)
    height = height.reshape(grid_h // MERGE, MERGE, grid_w // MERGE, MERGE)
    width = width.reshape(grid_h // MERGE, MERGE, grid_w // MERGE, MERGE)
    return height.transpose(0, 2, 1, 3).reshape(-1), width.transpose(0, 2, 1, 3).reshape(-1)


def _pixel_cap() -> int:
    if _cuda():
        from qwen4_35b_a3b.cuda.layout import MAX_PATCHES

        return MAX_PATCHES * PATCH * PATCH
    return MAX_PIXELS


def _smart_size(height: int, width: int) -> tuple[int, int]:
    cap = _pixel_cap()
    h_bar = max(FACTOR, round(height / FACTOR) * FACTOR)
    w_bar = max(FACTOR, round(width / FACTOR) * FACTOR)
    if h_bar * w_bar > cap:
        beta = ((height * width) / cap) ** 0.5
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


def image_bytes(part: dict) -> bytes | None:
    """The still in one content part, or None when the part is text."""
    kind = part.get("type")
    named = kind in {"image", "image_url", "input_image"}
    if not named and "image" not in part and "image_url" not in part:
        return None
    return _media_bytes(part, "image_url", "image", "image")


def video_bytes(part: dict) -> tuple[bytes, float] | None:
    """The clip in one content part, and the sample rate. None when the part is not video."""
    kind = part.get("type")
    named = kind in {"video", "video_url", "input_video"}
    if not named and "video" not in part and "video_url" not in part:
        return None
    blob = _media_bytes(part, "video_url", "video", "video")
    return blob, _video_fps(part)


def _video_fps(part: dict) -> float:
    raw = part.get("fps")
    nested = part.get("video_url")
    if raw is None and isinstance(nested, dict):
        raw = nested.get("fps")
    if raw is None:
        return DEFAULT_FPS
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        message = "video fps is not a number"
        raise RuntimeError(message) from exc
    if value <= 0 or value > 30:
        message = "video fps is out of range"
        raise RuntimeError(message)
    return value


def _media_bytes(part: dict, primary: str, secondary: str, label: str) -> bytes:
    raw = part.get(primary, part.get(secondary))
    if isinstance(raw, dict):
        raw = raw.get("url")
    if not isinstance(raw, str) or not raw:
        message = f"{label} part has no data"
        raise RuntimeError(message)
    if raw.startswith("data:"):
        header, _, payload = raw.partition(",")
        if "base64" not in header:
            message = f"{label} data url is not base64"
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
