"""MX block quant for this checkpoint's planes.

fp4 E2M1 and fp8 E4M3 use one E8M0 scale for every 32 values along K.
The scale rounds up so the block peak fits the format endpoint.
"""

from __future__ import annotations

import numpy as np

FP4_ENDPOINT = 6.0
FP8_ENDPOINT = 448.0
FP4_MAGNITUDES = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], np.float32)
ALIGN = 128
PREAD_CHUNK = 8 * 1024 * 1024
NGRAM_ROW = 128
NGRAM_SCALE = NGRAM_ROW // 32
NGRAM_STRIDE = NGRAM_ROW + NGRAM_SCALE
NGRAM_HALF_STRIDE = NGRAM_ROW * 2


def ngram_stride(kind: str) -> int:
    """Byte stride of one n-gram row. ``fp8`` is 132 and ``half`` is 256."""
    if kind == "fp8":
        return NGRAM_STRIDE
    if kind == "half":
        return NGRAM_HALF_STRIDE
    message = f"ngram must be fp8 or half, not {kind}"
    raise ValueError(message)


def ngram_kind(stride: int) -> str:
    """Pack kind for a stored n-gram stride."""
    if int(stride) == NGRAM_STRIDE:
        return "fp8"
    if int(stride) == NGRAM_HALF_STRIDE:
        return "half"
    message = f"ngram stride {stride} is not 132 or 256"
    raise ValueError(message)


def align_up(nbytes: int, boundary: int = ALIGN) -> int:
    return (int(nbytes) + boundary - 1) // boundary * boundary


def e8m0(amax: np.ndarray, endpoint: float) -> np.ndarray:
    """One scale byte per block. A zero block stores 0."""
    out = np.zeros(amax.shape, np.uint8)
    positive = amax > 0
    if not np.any(positive):
        return out
    ratio = amax[positive] / np.float32(endpoint)
    exponent = np.ceil(np.log2(np.maximum(ratio, np.float32(np.finfo(np.float32).tiny))))
    codes = np.clip(exponent.astype(np.int32) + 127, 0, 254).astype(np.uint8)
    out[positive] = codes
    return out


def scale_values(codes: np.ndarray) -> np.ndarray:
    factor = np.ldexp(np.ones(codes.shape, np.float32), codes.astype(np.int32) - 127)
    return np.where(codes == 0, np.float32(0), factor)


def _fp4_nibbles(samples: np.ndarray) -> np.ndarray:
    magnitude = np.abs(samples)[..., None]
    index = np.argmin(np.abs(magnitude - FP4_MAGNITUDES), axis=-1).astype(np.uint8)
    sign = np.where(samples < 0, np.uint8(8), np.uint8(0))
    return index | sign


def _e4m3(samples: np.ndarray) -> np.ndarray:
    sign = np.where(samples < 0, np.uint8(0x80), np.uint8(0))
    absolute = np.minimum(np.abs(samples), np.float32(FP8_ENDPOINT))
    subnormal = absolute < np.float32(2.0**-6)
    sub_bits = np.clip(np.rint(absolute / np.float32(2.0**-9)), 0, 7).astype(np.uint8)
    floored = np.floor(np.log2(np.maximum(absolute, np.float32(2.0**-6)))).astype(np.int32)
    exponent = np.clip(floored, -6, 8)
    unit = absolute / np.ldexp(np.ones_like(absolute), exponent)
    mantissa = np.rint((unit - np.float32(1)) * np.float32(8)).astype(np.int32)
    carry = mantissa >= 8
    mantissa = np.where(carry, 0, mantissa)
    exponent = np.where(carry, exponent + 1, exponent)
    saturated = exponent > 8
    field = np.clip(exponent + 7, 0, 15).astype(np.uint8)
    normal = (field << 3) | np.clip(mantissa, 0, 7).astype(np.uint8)
    normal = np.where(saturated, np.uint8(0x7E), normal)
    bits = np.where(subnormal, sub_bits, normal)
    bits = np.where(absolute == 0, np.uint8(0), bits)
    return bits | sign


def quantize_rows(matrix: np.ndarray, bits: int) -> tuple[np.ndarray, np.ndarray]:
    """Quantize ``[rows, K]`` float32. Returns packed codes and E8M0 scales."""
    if bits not in (4, 8):
        message = f"unsupported bit width {bits}"
        raise ValueError(message)
    values = np.ascontiguousarray(matrix, np.float32)
    rows, width = values.shape
    multiple = 256 if bits == 4 else 128
    padded = align_up(width, multiple)
    if padded != width:
        wider = np.zeros((rows, padded), np.float32)
        wider[:, :width] = values
        values = wider
        width = padded
    blocks = values.reshape(rows, width // 32, 32)
    scales = e8m0(np.max(np.abs(blocks), axis=-1), FP4_ENDPOINT if bits == 4 else FP8_ENDPOINT)
    decoded = scale_values(scales)[..., None]
    decoded = np.where(decoded == 0, np.float32(1), decoded)
    normalized = blocks / decoded
    if bits == 4:
        nibbles = _fp4_nibbles(normalized).reshape(rows, width)
        low = nibbles[:, 0::2]
        high = nibbles[:, 1::2]
        codes = (low | (high << 4)).reshape(-1)
    else:
        codes = _e4m3(normalized).reshape(-1)
    return np.ascontiguousarray(codes), np.ascontiguousarray(scales.reshape(-1))


def restore_rows(
    codes: np.ndarray, scales: np.ndarray, rows: int, width: int, bits: int
) -> np.ndarray:
    """Inverse of ``quantize_rows`` for the unpadded width."""
    scale = scales.reshape(rows, -1)
    factor = scale_values(scale)
    if bits == 4:
        packed = codes.reshape(rows, width // 2)
        nibbles = np.empty((rows, width), np.uint8)
        nibbles[:, 0::2] = packed & np.uint8(0x0F)
        nibbles[:, 1::2] = packed >> np.uint8(4)
        magnitude = FP4_MAGNITUDES[nibbles & np.uint8(7)]
        signed = np.where(nibbles & np.uint8(8), -magnitude, magnitude)
    else:
        signed = _restore_e4m3(codes.reshape(rows, width))
    return (signed.reshape(rows, width // 32, 32) * factor[..., None]).reshape(rows, width)


def _restore_e4m3(codes: np.ndarray) -> np.ndarray:
    sign = np.where(codes & np.uint8(0x80), np.float32(-1), np.float32(1))
    field = (codes & np.uint8(0x78)) >> np.uint8(3)
    mantissa = codes & np.uint8(0x07)
    normal = np.ldexp(1.0 + mantissa.astype(np.float32) / np.float32(8), field.astype(np.int32) - 7)
    subnormal = np.ldexp(mantissa.astype(np.float32), -9)
    values = np.where(field == 0, subnormal, normal).astype(np.float32)
    values = np.where((codes & np.uint8(0x7F)) == np.uint8(0x7F), np.float32(np.nan), values)
    return sign * values


def relative_rms(original: np.ndarray, restored: np.ndarray) -> float:
    base = float(np.sqrt(np.mean(np.square(original), dtype=np.float64)))
    if base == 0.0:
        return 0.0
    error = float(np.sqrt(np.mean(np.square(original - restored), dtype=np.float64)))
    return error / base


def bf16_bytes_to_fp32(raw: bytes) -> np.ndarray:
    words = np.frombuffer(raw, dtype="<u2")
    return (words.astype(np.uint32) << 16).view(np.float32)


def fp32_to_fp16_bytes(values: np.ndarray) -> bytes:
    return np.ascontiguousarray(values, np.float32).astype(np.float16).tobytes()
