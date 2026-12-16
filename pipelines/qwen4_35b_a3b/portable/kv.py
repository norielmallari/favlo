"""Key/value width. half is 256 fp16 lanes. fp8 is those lanes as E4M3.

One E8M0 scale covers 32 lanes. The first two blocks are the rotated halves,
lanes 0–31 and 32–63. Each plane stores every token's 256 codes, then the
eight scales for those tokens, so a score matmul can bind both planes.
"""

from __future__ import annotations

import math

import numpy as np

HEAD = 256
BLOCK = 32
SCALES = HEAD // BLOCK
HALF_RECORD = HEAD * 2
FP8_CODES = HEAD
FP8_SCALES = SCALES
FP8_RECORD = FP8_CODES + FP8_SCALES
PLANES = 40
_ALIASES = {"f16": "half", "fp16": "half", "e4m3": "fp8_e4m3", "fp8": "fp8_e4m3"}


def kv_mode(name: str | None) -> str:
    """``half`` or ``fp8_e4m3``. Empty means half."""
    text = "half" if name is None or name == "" else str(name)
    text = _ALIASES.get(text, text)
    if text not in ("half", "fp8_e4m3"):
        message = f"kv cache {name} is not half or fp8_e4m3"
        raise ValueError(message)
    return text


def record_bytes(mode: str | None) -> int:
    """Bytes of one head at one position."""
    if kv_mode(mode) == "fp8_e4m3":
        return FP8_RECORD
    return HALF_RECORD


def cache_bytes(mode: str | None, positions: int) -> int:
    """All forty planes at ``positions``."""
    return PLANES * int(positions) * record_bytes(mode)


def quantize_head(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """E4M3 codes and eight E8M0 scales for one 256-wide head."""
    row = np.asarray(values, dtype=np.float32).reshape(HEAD)
    codes = np.zeros(HEAD, dtype=np.uint8)
    scales = np.zeros(SCALES, dtype=np.uint8)
    for block in range(SCALES):
        chunk = row[block * BLOCK : (block + 1) * BLOCK]
        peak = float(np.max(np.abs(chunk)))
        if not math.isfinite(peak) or peak == 0.0:
            continue
        exponent, scale = _exponent(peak)
        scales[block] = exponent
        for index, value in enumerate(chunk):
            codes[block * BLOCK + index] = _encode_e4m3(float(value) / scale)
    return codes, scales


def dequantize_head(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """fp32 lanes from one head's codes and scales."""
    out = np.zeros(HEAD, dtype=np.float32)
    raw = np.asarray(codes, dtype=np.uint8).reshape(HEAD)
    exp = np.asarray(scales, dtype=np.uint8).reshape(SCALES)
    for block in range(SCALES):
        scale = 0.0 if int(exp[block]) == 0 else math.ldexp(1.0, int(exp[block]) - 127)
        for index in range(BLOCK):
            out[block * BLOCK + index] = _decode_e4m3(int(raw[block * BLOCK + index])) * scale
    return out


def pack_record(codes: np.ndarray, scales: np.ndarray) -> bytes:
    """256 codes followed by the eight scales for one head."""
    body = bytearray(FP8_RECORD)
    body[:FP8_CODES] = np.asarray(codes, dtype=np.uint8).reshape(HEAD).tobytes()
    body[FP8_CODES:] = np.asarray(scales, dtype=np.uint8).reshape(SCALES).tobytes()
    return bytes(body)


def code_bytes(positions: int) -> int:
    """Code plane for one head across ``positions``."""
    return int(positions) * FP8_CODES


def scale_bytes(positions: int) -> int:
    """Scale plane for one head across ``positions``."""
    return int(positions) * FP8_SCALES


def _exponent(peak: float) -> tuple[int, float]:
    """Smallest E8M0 whose finite E4M3 range covers ``peak``."""
    exponent = math.ceil(math.log2(peak / 448.0)) + 127
    exponent = min(254, max(1, int(exponent)))
    scale = math.ldexp(1.0, exponent - 127)
    if peak > 448.0 * scale and exponent < 254:
        exponent += 1
        scale *= 2.0
    while exponent > 1 and peak <= 448.0 * (scale * 0.5):
        exponent -= 1
        scale *= 0.5
    return exponent, scale


def _decode_e4m3(code: int) -> float:
    sign = -1.0 if code & 0x80 else 1.0
    field = (code & 0x78) >> 3
    mantissa = code & 0x07
    if (code & 0x7F) == 0x7F:
        return math.nan
    if field == 0:
        magnitude = mantissa * math.ldexp(1.0, -9)
    else:
        magnitude = math.ldexp(1.0 + mantissa * 0.125, field - 7)
    return sign * magnitude


def _encode_e4m3(value: float) -> int:
    sign = 0x80 if value < 0.0 else 0
    magnitude = abs(value)
    if not math.isfinite(magnitude) or magnitude == 0.0:
        return sign
    if magnitude >= 448.0:
        return sign | 0x7E
    best = sign
    error = magnitude
    for field in range(16):
        last = 6 if field == 15 else 7
        for mantissa in range(last + 1):
            code = (field << 3) | mantissa
            gap = abs(_decode_e4m3(code) - magnitude)
            if gap < error:
                error = gap
                best = sign | code
    return best
