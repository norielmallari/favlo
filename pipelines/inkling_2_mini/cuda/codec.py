"""NVFP4 and MXFP8 reconstruction. The host check uses these tables.

NVIDIA's NVFP4 rule: an E2M1 code times an E4M3 block scale times an fp32
outer scale. The outer scale is the tensor amax divided by 448 * 6, and that
divisor is this checkpoint's outer-scale denominator (2688). MXFP8 is E4M3
with one E8M0 power-of-two scale per 32 elements along K.
"""

from __future__ import annotations

import numpy as np

E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def e4m3_to_float(byte: int) -> float:
    """Decode one NVIDIA E4M3FN byte. The max finite value is 448."""
    value = int(byte) & 0xFF
    sign = (value >> 7) & 1
    exp = (value >> 3) & 0xF
    man = value & 0x7
    if exp == 0:
        mag = man * 2.0**-9
    elif exp == 15:
        mag = float("nan") if man == 7 else (1.0 + man / 8.0) * 256.0
    else:
        mag = (1.0 + man / 8.0) * 2.0 ** (exp - 7)
    return -mag if sign else mag


def e8m0_to_float(byte: int) -> float:
    """Decode one E8M0 scale. The bias is 127. A zero byte is the smallest power."""
    return float(2.0 ** (int(byte) - 127))


def nvfp4_row(packed: np.ndarray, scales: np.ndarray, global_scale: float) -> np.ndarray:
    """Dequant one packed row. ``packed`` is K/2 bytes, ``scales`` is K/16 bytes."""
    width = int(packed.shape[0]) * 2
    out = np.empty(width, dtype=np.float32)
    for index in range(width):
        byte = int(packed[index // 2])
        nibble = (byte >> 4) if index & 1 else byte & 0xF
        sign = -1.0 if nibble >= 8 else 1.0
        code = E2M1[nibble & 7] * sign
        out[index] = code * e4m3_to_float(int(scales[index // 16])) * float(global_scale)
    return out


def mxfp8_row(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Dequant one MXFP8 row. ``codes`` is K bytes, ``scales`` is K/32 bytes."""
    width = int(codes.shape[0])
    out = np.empty(width, dtype=np.float32)
    for index in range(width):
        out[index] = e4m3_to_float(int(codes[index])) * e8m0_to_float(int(scales[index // 32]))
    return out


def bf16_to_f16(raw: bytes) -> np.ndarray:
    """Round BF16 bytes to FP16. The high 16 bits of an f32 are the BF16 payload."""
    wide = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
    return wide.view(np.float32).astype(np.float16)
