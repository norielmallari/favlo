"""Four-knot solver, token grid, and the image mask. 24 fps, frames are 4n+1."""

from __future__ import annotations

import numpy as np

FPS = 24
ROPE_LEN = 1024
HEAD = 128
ROPE_T = HEAD - 4 * (HEAD // 6)
ROPE_H = 2 * (HEAD // 6)
ROPE_W = 2 * (HEAD // 6)
_INDICES = (0, 250, 500, 750)
_SHIFT = 8.0


def frames_from_duration(seconds: float) -> int:
    if seconds <= 0:
        message = "duration must be positive"
        raise ValueError(message)
    counted = max(int(seconds * FPS), 5)
    return 1 + 4 * ((counted - 1) // 4)


def snap_frames(seconds: float) -> int:
    raw = max(int(round(seconds * FPS)), 5)
    remainder = (raw - 1) % 4
    snapped = raw - remainder
    if remainder >= 2:
        snapped += 4
    return max(snapped, 5)


def sigma_at(index: int) -> float:
    u = 1.0 - (index / 1000.0)
    return (_SHIFT * u) / (1.0 + (_SHIFT - 1.0) * u)


def timesteps() -> tuple[float, float, float, float]:
    return tuple(1000.0 * sigma_at(index) for index in _INDICES)  # type: ignore[return-value]


def sigmas() -> tuple[float, float, float, float]:
    return tuple(sigma_at(index) for index in _INDICES)  # type: ignore[return-value]


def latent_grid(frames: int, height: int, width: int) -> tuple[int, int, int]:
    if frames < 1 or (frames - 1) % 4 != 0:
        message = f"frames must be 4n+1, got {frames}"
        raise ValueError(message)
    if height % 32 != 0 or width % 32 != 0:
        message = f"edges must be multiples of 32, got {width}x{height}"
        raise ValueError(message)
    time = (frames - 1) // 4 + 1
    return time, height // 16, width // 16


def token_grid(frames: int, height: int, width: int) -> tuple[int, int, int]:
    time, lat_h, lat_w = latent_grid(frames, height, width)
    return time, lat_h // 2, lat_w // 2


def image_mask(time: int, height: int, width: int) -> np.ndarray:
    mask = np.ones((1, time, height, width), dtype=np.float32)
    mask[:, 0] = 0.0
    return mask


def text_mask(time: int, height: int, width: int) -> np.ndarray:
    return np.ones((1, time, height, width), dtype=np.float32)


def blend(latent: np.ndarray, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return (1.0 - mask) * image + mask * latent


def token_timesteps(mask: np.ndarray, timestep: float) -> np.ndarray:
    spatial = mask[0, :, ::2, ::2]
    return (spatial * np.float32(timestep)).astype(np.float32)


def rope_tables() -> np.ndarray:
    def axis(width: int) -> np.ndarray:
        freqs = 1.0 / (10000.0 ** (np.arange(0, width, 2, dtype=np.float64) / width))
        angles = np.arange(ROPE_LEN, dtype=np.float64)[:, None] * freqs[None, :]
        return np.concatenate([np.cos(angles), np.sin(angles)], axis=1).astype(np.float32)

    return np.concatenate([axis(ROPE_T).reshape(-1), axis(ROPE_H).reshape(-1), axis(ROPE_W).reshape(-1)])


def relative_bucket(query: int, key: int, *, buckets: int = 32, max_distance: int = 128) -> int:
    relative = key - query
    half_buckets = buckets // 2
    bucket = half_buckets if relative > 0 else 0
    distance = abs(relative)
    exact = half_buckets // 2
    if distance < exact:
        return bucket + distance
    span = max_distance / exact
    large = exact + int(np.log(distance / exact) / np.log(span) * (half_buckets - exact))
    return bucket + min(large, half_buckets - 1)


def sinusoidal(position: float, width: int = 256) -> np.ndarray:
    half = width // 2
    freqs = np.exp(-np.log(10000.0) * np.arange(half, dtype=np.float64) / half)
    args = np.float64(position) * freqs
    return np.concatenate([np.cos(args), np.sin(args)]).astype(np.float32)
