"""CUDA vision tower. Linears are int8. The residual stays float32."""

from __future__ import annotations

import ctypes

import numpy as np

from qwen4_35b_a3b.cuda.engine import check
from qwen4_35b_a3b.cuda.layout import (
    MAX_PATCHES,
    MERGE,
    PATCH,
    TEMPORAL,
    VISION_DEPTH,
    VISION_HEAD,
    VISION_HIDDEN,
    VISION_INTER,
    VISION_OUT,
)
from qwen4_35b_a3b.portable.progress import VisionRow

PATCH_DIM = 3 * TEMPORAL * PATCH * PATCH
MERGE_DIM = VISION_HIDDEN * MERGE * MERGE
THETA = 10000.0


def project(engine, packed, console) -> np.ndarray:
    pixels, grid_h, grid_w = packed
    patches = int(pixels.shape[0])
    if patches > MAX_PATCHES:
        message = f"still has {patches} patches, past the {MAX_PATCHES} CUDA cap"
        raise RuntimeError(message)
    progress = VisionRow(console, VISION_DEPTH + 2)
    try:
        hidden = _tower(engine, pixels, grid_h, grid_w, progress)
    finally:
        progress.close()
    if not np.isfinite(hidden).all():
        message = "vision embedding is not finite"
        raise RuntimeError(message)
    return hidden


def _tower(engine, pixels: np.ndarray, grid_h: int, grid_w: int, progress: VisionRow) -> np.ndarray:
    lib = engine.lib
    patches = int(pixels.shape[0])
    merged = patches // (MERGE * MERGE)
    hidden = lib.q4_alloc(patches * VISION_HIDDEN * 4)
    normed = lib.q4_alloc(patches * VISION_HIDDEN * 4)
    wide = lib.q4_alloc(patches * max(VISION_INTER, VISION_HIDDEN * 3, MERGE_DIM) * 4)
    query = lib.q4_alloc(patches * VISION_HIDDEN * 4)
    key = lib.q4_alloc(patches * VISION_HIDDEN * 4)
    value = lib.q4_alloc(patches * VISION_HIDDEN * 4)
    attn = lib.q4_alloc(patches * VISION_HIDDEN * 4)
    packed = lib.q4_alloc(max(patches * PATCH_DIM, merged * MERGE_DIM) * 4)
    pos = lib.q4_alloc(patches * VISION_HIDDEN * 4)
    out = lib.q4_alloc(merged * VISION_OUT * 4)
    cos, sin = _rotary_tables(engine, grid_h, grid_w)
    held = [hidden, normed, wide, query, key, value, attn, packed, pos, out, cos, sin]
    try:
        pix = np.ascontiguousarray(pixels, dtype=np.float32)
        check(lib.q4_h2d(packed, pix.ctypes.data_as(ctypes.c_void_p), pix.nbytes), "pixels")
        table, offset, _shape, _dtype = engine.record.weight("model.visual.pos_embed.weight")
        check(lib.q4_vision_pos(engine._at(table, offset), pos, grid_h, grid_w), "pos")
        _linear(engine, packed, patches, PATCH_DIM, "model.visual.patch_embed.proj", hidden, VISION_HIDDEN)
        check(lib.q4_add(hidden, pos, patches * VISION_HIDDEN), "pos add")
        progress.add()
        for layer in range(VISION_DEPTH):
            _block(engine, layer, hidden, normed, wide, query, key, value, attn, cos, sin, patches)
            progress.add()
        _layernorm(engine, hidden, "model.visual.merger.norm", normed, patches)
        check(lib.q4_vision_merge(normed, wide, merged), "merge")
        _linear(engine, wide, merged, MERGE_DIM, "model.visual.merger.linear_fc1", packed, MERGE_DIM)
        check(lib.q4_gelu(packed, merged * MERGE_DIM, 1), "merge gelu")
        _linear(engine, packed, merged, MERGE_DIM, "model.visual.merger.linear_fc2", out, VISION_OUT)
        progress.add()
        check(lib.q4_sync(), "vision")
        raw = engine._download(out, merged * VISION_OUT * 4)
        return np.frombuffer(raw, dtype=np.float32).reshape(merged, VISION_OUT).copy()
    finally:
        for pointer in held:
            lib.q4_free(pointer)


def _block(engine, layer, hidden, normed, wide, query, key, value, attn, cos, sin, patches) -> None:
    base = f"model.visual.blocks.{layer}."
    _layernorm(engine, hidden, base + "norm1", normed, patches)
    _linear(engine, normed, patches, VISION_HIDDEN, base + "attn.qkv", wide, VISION_HIDDEN * 3)
    check(engine.lib.q4_vision_split(wide, query, key, value, patches), "qkv split")
    check(engine.lib.q4_vision_attn(query, key, value, cos, sin, attn, patches), "vision attn")
    _linear(engine, attn, patches, VISION_HIDDEN, base + "attn.proj", normed, VISION_HIDDEN)
    check(engine.lib.q4_add(hidden, normed, patches * VISION_HIDDEN), "attn residual")
    _layernorm(engine, hidden, base + "norm2", normed, patches)
    _linear(engine, normed, patches, VISION_HIDDEN, base + "mlp.linear_fc1", wide, VISION_INTER)
    check(engine.lib.q4_gelu(wide, patches * VISION_INTER, 0), "mlp gelu")
    _linear(engine, wide, patches, VISION_INTER, base + "mlp.linear_fc2", normed, VISION_HIDDEN)
    check(engine.lib.q4_add(hidden, normed, patches * VISION_HIDDEN), "mlp residual")


def _linear(engine, source, rows, inner, name, dest, cols) -> None:
    handle, offset, shape, dtype = engine.record.weight(name + ".weight")
    width = int(shape[1]) if len(shape) > 1 else inner
    if dtype == "int8":
        codes = engine._at(handle, offset)
        scales = engine._at(handle, offset + int(shape[0]) * width)
        check(engine.lib.q4_gemm_i8(source, codes, scales, dest, rows, cols, inner), name)
    else:
        check(engine.lib.q4_gemm_f16(source, engine._at(handle, offset), dest, rows, cols, inner), name)
    bias_name = name + ".bias"
    if bias_name in engine.record.tensors:
        bias, bias_at, _shape, _dtype = engine.record.weight(bias_name)
        check(engine.lib.q4_bias(dest, engine._at(bias, bias_at), rows, cols), name + " bias")


def _layernorm(engine, source, name, dest, rows) -> None:
    gain, gain_at, _shape, _dtype = engine.record.weight(name + ".weight")
    shift, shift_at, _shape, _dtype = engine.record.weight(name + ".bias")
    check(
        engine.lib.q4_vision_ln(
            source,
            engine._at(gain, gain_at),
            engine._at(shift, shift_at),
            dest,
            VISION_HIDDEN,
            rows,
        ),
        name,
    )


def _rotary_tables(engine, grid_h: int, grid_w: int):
    height, width = _merge_ids(grid_h, grid_w)
    inv = 1.0 / (THETA ** (np.arange(0, VISION_HEAD // 2, 2, dtype=np.float64) / (VISION_HEAD // 2)))
    freq = np.concatenate((height[:, None] * inv, width[:, None] * inv), axis=1)
    emb = np.concatenate((freq, freq), axis=1)
    cos = np.ascontiguousarray(np.cos(emb).astype(np.float32))
    sin = np.ascontiguousarray(np.sin(emb).astype(np.float32))
    lib = engine.lib
    cos_dev = lib.q4_alloc(cos.nbytes)
    sin_dev = lib.q4_alloc(sin.nbytes)
    check(lib.q4_h2d(cos_dev, cos.ctypes.data_as(ctypes.c_void_p), cos.nbytes), "cos")
    check(lib.q4_h2d(sin_dev, sin.ctypes.data_as(ctypes.c_void_p), sin.nbytes), "sin")
    return cos_dev, sin_dev


def _merge_ids(grid_h: int, grid_w: int) -> tuple[np.ndarray, np.ndarray]:
    height = np.arange(grid_h, dtype=np.int64)[:, None].repeat(grid_w, axis=1)
    width = np.arange(grid_w, dtype=np.int64)[None, :].repeat(grid_h, axis=0)
    height = height.reshape(grid_h // MERGE, MERGE, grid_w // MERGE, MERGE)
    width = width.reshape(grid_h // MERGE, MERGE, grid_w // MERGE, MERGE)
    return height.transpose(0, 2, 1, 3).reshape(-1), width.transpose(0, 2, 1, 3).reshape(-1)
