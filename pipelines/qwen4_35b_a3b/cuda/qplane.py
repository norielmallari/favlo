"""Q4_K and Q8_0 packers for the CUDA record.

Layouts follow the public block maps: Q4_K is 256 weights in 144 bytes,
Q8_0 is 32 weights in 34 bytes. NumPy stays on the quantize command.
"""

from __future__ import annotations

import numpy as np

QK_K = 256
Q4K_BYTES = 144
QK8 = 32
Q8_BYTES = 34


def q4k_bytes(rows: int, inner: int) -> int:
    if int(inner) % QK_K:
        message = "Q4_K inner dimension must be a multiple of 256"
        raise ValueError(message)
    return int(rows) * (int(inner) // QK_K) * Q4K_BYTES


def q8_0_bytes(rows: int, inner: int) -> int:
    if int(inner) % QK8:
        message = "Q8_0 inner dimension must be a multiple of 32"
        raise ValueError(message)
    return int(rows) * (int(inner) // QK8) * Q8_BYTES


def pack_q8_0(weight: np.ndarray) -> bytes:
    matrix = np.ascontiguousarray(weight, dtype=np.float32)
    if matrix.ndim != 2:
        message = "Q8_0 pack expects a matrix"
        raise ValueError(message)
    rows, inner = matrix.shape
    if inner % QK8:
        message = "Q8_0 inner dimension must be a multiple of 32"
        raise ValueError(message)
    blocks = inner // QK8
    grouped = matrix.reshape(rows, blocks, QK8)
    peak = np.max(np.abs(grouped), axis=2)
    scale = np.where(peak > 0.0, peak / 127.0, 0.0).astype(np.float32)
    inv = np.zeros_like(scale)
    np.divide(1.0, scale, out=inv, where=scale > 0.0)
    codes = np.clip(np.rint(grouped * inv[:, :, None]), -127, 127).astype(np.int8)
    packed = np.empty((rows, blocks, Q8_BYTES), dtype=np.uint8)
    packed[:, :, :2] = scale.astype(np.float16).view(np.uint8).reshape(rows, blocks, 2)
    packed[:, :, 2:] = codes.view(np.uint8)
    return packed.tobytes()


def unpack_q8_0(blob: bytes, rows: int, inner: int) -> np.ndarray:
    blocks = inner // QK8
    packed = np.frombuffer(blob, dtype=np.uint8).reshape(rows, blocks, Q8_BYTES)
    scale = packed[:, :, :2].copy().view(np.float16).astype(np.float32).reshape(rows, blocks)
    codes = packed[:, :, 2:].view(np.int8).astype(np.float32)
    return (codes * scale[:, :, None]).reshape(rows, inner)


def pack_q4k(weight: np.ndarray) -> bytes:
    matrix = np.ascontiguousarray(weight, dtype=np.float32)
    if matrix.ndim != 2:
        message = "Q4_K pack expects a matrix"
        raise ValueError(message)
    rows, inner = matrix.shape
    if inner % QK_K:
        message = "Q4_K inner dimension must be a multiple of 256"
        raise ValueError(message)
    supers = inner // QK_K
    grouped = matrix.reshape(rows, supers, 8, 32)
    low = grouped.min(axis=3)
    high = grouped.max(axis=3)
    offset = np.minimum(low, 0.0)
    span = high - offset
    scale = np.where(span > 0.0, span / 15.0, 0.0).astype(np.float32)
    mins = (-offset).astype(np.float32)
    d = np.max(scale, axis=2) / 63.0
    dmin = np.max(mins, axis=2) / 63.0
    scaled = np.zeros_like(scale)
    minted = np.zeros_like(mins)
    np.divide(scale, d[:, :, None], out=scaled, where=d[:, :, None] > 0.0)
    np.divide(mins, dmin[:, :, None], out=minted, where=dmin[:, :, None] > 0.0)
    sc = np.clip(np.rint(scaled), 0, 63).astype(np.uint8)
    mn = np.clip(np.rint(minted), 0, 63).astype(np.uint8)
    recon_d = d.astype(np.float16).astype(np.float32)
    recon_dmin = dmin.astype(np.float16).astype(np.float32)
    step = recon_d[:, :, None] * sc.astype(np.float32)
    base = recon_dmin[:, :, None] * mn.astype(np.float32)
    inv = np.zeros_like(step)
    np.divide(1.0, step, out=inv, where=step > 0.0)
    codes = np.clip(np.rint((grouped + base[:, :, :, None]) * inv[:, :, :, None]), 0, 15).astype(np.uint8)
    packed = np.zeros((rows, supers, Q4K_BYTES), dtype=np.uint8)
    packed[:, :, 0:2] = recon_d.astype(np.float16).view(np.uint8).reshape(rows, supers, 2)
    packed[:, :, 2:4] = recon_dmin.astype(np.float16).view(np.uint8).reshape(rows, supers, 2)
    packed[:, :, 4:16] = _pack_scales(sc, mn)
    packed[:, :, 16:144] = _pack_qs(codes)
    return packed.tobytes()


def unpack_q4k(blob: bytes, rows: int, inner: int) -> np.ndarray:
    supers = inner // QK_K
    packed = np.frombuffer(blob, dtype=np.uint8).reshape(rows, supers, Q4K_BYTES)
    d = packed[:, :, 0:2].copy().view(np.float16).astype(np.float32).reshape(rows, supers)
    dmin = packed[:, :, 2:4].copy().view(np.float16).astype(np.float32).reshape(rows, supers)
    sc, mn = _unpack_scales(packed[:, :, 4:16])
    codes = _unpack_qs(packed[:, :, 16:144])
    values = d[:, :, None, None] * sc[:, :, :, None].astype(np.float32) * codes.astype(np.float32)
    values -= dmin[:, :, None, None] * mn[:, :, :, None].astype(np.float32)
    return values.reshape(rows, inner)


def _pack_scales(sc: np.ndarray, mn: np.ndarray) -> np.ndarray:
    rows, supers, _ = sc.shape
    out = np.zeros((rows, supers, 12), dtype=np.uint8)
    out[:, :, 0:4] = sc[:, :, 0:4] & 63
    out[:, :, 4:8] = mn[:, :, 0:4] & 63
    out[:, :, 0:4] |= (sc[:, :, 4:8] >> 4) << 6
    out[:, :, 4:8] |= (mn[:, :, 4:8] >> 4) << 6
    out[:, :, 8:12] = (sc[:, :, 4:8] & 15) | ((mn[:, :, 4:8] & 15) << 4)
    return out


def _unpack_scales(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sc = np.zeros(raw.shape[:2] + (8,), dtype=np.uint8)
    mn = np.zeros_like(sc)
    sc[:, :, 0:4] = raw[:, :, 0:4] & 63
    mn[:, :, 0:4] = raw[:, :, 4:8] & 63
    sc[:, :, 4:8] = (raw[:, :, 8:12] & 15) | ((raw[:, :, 0:4] >> 6) << 4)
    mn[:, :, 4:8] = (raw[:, :, 8:12] >> 4) | ((raw[:, :, 4:8] >> 6) << 4)
    return sc, mn


def _pack_qs(codes: np.ndarray) -> np.ndarray:
    rows, supers, _, _ = codes.shape
    flat = codes.reshape(rows, supers, 4, 64)
    low = flat[:, :, :, 0:32]
    high = flat[:, :, :, 32:64]
    return (low | (high << 4)).reshape(rows, supers, 128)


def _unpack_qs(raw: np.ndarray) -> np.ndarray:
    rows, supers, _ = raw.shape
    grouped = raw.reshape(rows, supers, 4, 32)
    low = grouped & 15
    high = grouped >> 4
    return np.concatenate((low, high), axis=3).reshape(rows, supers, 8, 32)
