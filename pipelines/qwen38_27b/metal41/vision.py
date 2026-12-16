"""Image tokens for the Qwen3.5 vision tower.

The chat template writes one ``<|image_pad|>``. This module expands that token
to the merged grid and builds the interleaved temporal, height, and width
positions. A chat image is an ``http`` or ``https`` URL, a data URL, or
base64. ``favlo.still`` decodes a still to uint8 RGB or RGBA, and this tower reads the color planes. Pixel values follow the
checkpoint processor: rescale by 1/255, then mean 0.5 and standard deviation
0.5. A side that is already a multiple of 32 is kept. Any other side is
resampled with Catmull-Rom so both sides stay on that grid and the pixel
count stays inside 65536 through 16777216. ``detail`` and per-part
``min_pixels`` and ``max_pixels`` choose the budget inside those edges.
``embed_image`` runs the Metal tower for one still; the file cache lives in
``tower``.
"""

from __future__ import annotations

import base64
import ipaddress
import math
import socket
import struct
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

import numpy as np

IMAGE_PAD = 248056
PATCH = 16
TEMPORAL = 2
MERGE = 2
FACTOR = PATCH * MERGE
MIN_PIXELS = 65536
MAX_PIXELS = 16777216
MAX_RATIO = 200
MAX_IMAGE_BYTES = 64 * 1024 * 1024
CHANNELS = 3
_FETCH_SECONDS = 30.0

_PNG = b"\x89PNG\r\n\x1a\n"


def embed_image(
    runtime: Any,
    blob: bytes,
    *,
    min_pixels: int = MIN_PIXELS,
    max_pixels: int = MAX_PIXELS,
) -> tuple[np.ndarray, int, int]:
    """Merged rows ``[tokens, 5120]`` and the patch grid for one still image."""
    from qwen38_27b.metal41.tower import embed_image as _embed

    return _embed(runtime, blob, min_pixels=min_pixels, max_pixels=max_pixels)


def collect_images(
    messages: list[dict[str, Any]], *, note: Any = None
) -> list[tuple[bytes, int, int]]:
    """Image bytes and the pixel budget, in placeholder order.

    ``note`` receives ``vision image N`` before that image's bytes are read.
    """
    found: list[tuple[bytes, int, int]] = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            continue
        if index == 0 and message.get("role") == "system":
            continue
        _walk_content(message.get("content"), found, note)
    return found


def expand_image_tokens(ids: list[int], counts: list[int]) -> list[int]:
    """Replace each image placeholder with ``counts`` copies of itself."""
    expanded: list[int] = []
    image = 0
    for token in ids:
        if token != IMAGE_PAD:
            expanded.append(int(token))
            continue
        if image >= len(counts):
            message = "the prompt has an image token with no image"
            raise RuntimeError(message)
        expanded.extend([IMAGE_PAD] * counts[image])
        image += 1
    if image != len(counts):
        message = "the prompt has fewer image tokens than images"
        raise RuntimeError(message)
    return expanded


def language_positions(
    ids: list[int], merged: list[tuple[int, int]]
) -> tuple[tuple[tuple[int, int, int, int], ...], int]:
    """Interleaved M-RoPE segments. Text uses one id on every axis.

    Each segment is ``(token, length, origin, width)``. Width 0 is text: the
    id at a token is ``origin`` plus the offset inside the segment, on every
    axis. An image keeps ``origin`` as its temporal id and uses ``width`` for
    the merged column. The next text id is one past the largest id the image
    used. ``fill_mrope`` writes a chunk of these ids on device.
    """
    segments: list[tuple[int, int, int, int]] = []
    cursor = 0
    image = 0
    index = 0
    text_at: int | None = None
    text_origin = 0

    def close_text(end: int) -> None:
        nonlocal text_at
        if text_at is None:
            return
        segments.append((text_at, end - text_at, text_origin, 0))
        text_at = None

    while index < len(ids):
        if ids[index] != IMAGE_PAD:
            if text_at is None:
                text_at = index
                text_origin = cursor
            cursor += 1
            index += 1
            continue
        close_text(index)
        if image >= len(merged):
            message = "image tokens ran past the prepared grids"
            raise RuntimeError(message)
        height, width = merged[image]
        image += 1
        count = height * width
        if index + count > len(ids) or any(token != IMAGE_PAD for token in ids[index : index + count]):
            message = "image tokens do not match the merged grid"
            raise RuntimeError(message)
        segments.append((index, count, cursor, width))
        cursor += max(height, width, 1)
        index += count
    close_text(index)
    if image != len(merged):
        message = "a prepared image was not in the prompt"
        raise RuntimeError(message)
    return tuple(segments), cursor


def position_at(
    segments: tuple[tuple[int, int, int, int], ...], index: int
) -> tuple[int, int, int] | None:
    """The three M-RoPE ids at ``index``, or None when no segment covers it."""
    for token, length, origin, width in segments:
        if index < token or index >= token + length:
            continue
        local = index - token
        if width <= 0:
            pos = origin + local
            return pos, pos, pos
        row = local // width
        col = local - row * width
        return origin, origin + row, origin + col
    return None


def pack_segments(segments: tuple[tuple[int, int, int, int], ...]) -> bytes:
    """Four uint32s per segment, the layout ``fill_mrope`` reads."""
    flat: list[int] = []
    for token, length, origin, width in segments:
        flat.extend((int(token), int(length), int(origin), int(width)))
    if not flat:
        return b""
    return struct.pack(f"<{len(flat)}I", *flat)


def prepare_image(
    image: np.ndarray,
    *,
    min_pixels: int = MIN_PIXELS,
    max_pixels: int = MAX_PIXELS,
) -> tuple[np.ndarray, tuple[int, int]]:
    """Normalized patches in merge-block order, and the patch grid ``(h, w)``.

    ``image`` is uint8 RGB or RGBA from ``favlo.still``.
    """
    from favlo.still import as_rgb

    image = as_rgb(image)
    height, width = _smart_size(
        image.shape[0], image.shape[1], min_pixels=min_pixels, max_pixels=max_pixels
    )
    if (height, width) != image.shape[:2]:
        image = _resize(image, height, width)
    pixels = image.astype(np.float32) * np.float32(1.0 / 255.0)
    pixels = (pixels - np.float32(0.5)) / np.float32(0.5)
    grid_h = height // PATCH
    grid_w = width // PATCH
    return _patches(pixels, grid_h, grid_w), (grid_h, grid_w)


def merged_grid(grid: tuple[int, int]) -> tuple[int, int]:
    height, width = grid
    return height // MERGE, width // MERGE


def log_prepared(runtime: Any, prepared: list[tuple[np.ndarray, tuple[int, int]]]) -> None:
    """Log each still's patch grid and merged token count."""
    note = getattr(runtime, "_status", None)
    if not callable(note):
        return
    for index, (patches, grid) in enumerate(prepared, start=1):
        height, width = merged_grid(grid)
        note(
            f"vision image {index} patches {int(patches.shape[0])} "
            f"grid {grid[0]}x{grid[1]} merged {height * width}"
        )


def _walk_content(content: Any, found: list[tuple[bytes, int, int]], note: Any) -> None:
    if isinstance(content, str) or content is None:
        return
    if not isinstance(content, list):
        return
    for item in content:
        if not isinstance(item, dict):
            continue
        kind = item.get("type")
        if kind == "video" or "video" in item or "video_url" in item:
            message = "video input is not supported"
            raise RuntimeError(message)
        if kind in {"image", "image_url"} or "image" in item or "image_url" in item:
            if callable(note):
                note(f"vision image {len(found) + 1}")
            low, high = _pixel_bounds(item)
            found.append((_image_bytes(item), low, high))


def _image_bytes(item: dict[str, Any]) -> bytes:
    raw = item.get("image_url", item.get("image", item.get("url")))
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
        try:
            return base64.b64decode("".join(payload.split()), validate=True)
        except (ValueError, TypeError) as exc:
            message = "image data url is not base64"
            raise RuntimeError(message) from exc
    if "://" in raw:
        if not raw.startswith(("http://", "https://")):
            message = "image url must be http or https"
            raise RuntimeError(message)
        return _fetch_image(raw)
    try:
        return base64.b64decode(raw, validate=True)
    except (ValueError, TypeError) as exc:
        message = "image url must be http, https, or base64"
        raise RuntimeError(message) from exc


def _pixel_bounds(item: dict[str, Any]) -> tuple[int, int]:
    nested = item.get("image_url")
    if not isinstance(nested, dict):
        nested = item.get("image")
    if not isinstance(nested, dict):
        nested = {}
    low = _pixel_field(item, nested, "min_pixels")
    high = _pixel_field(item, nested, "max_pixels")
    detail = nested.get("detail", item.get("detail"))
    if detail is not None and detail not in {"auto", "low", "high", "original"}:
        message = f"image detail {detail} is unsupported"
        raise RuntimeError(message)
    if low is None and high is None:
        if detail == "low":
            return MIN_PIXELS, MIN_PIXELS
        return MIN_PIXELS, MAX_PIXELS
    low = MIN_PIXELS if low is None else low
    high = MAX_PIXELS if high is None else high
    if low < MIN_PIXELS or high > MAX_PIXELS or low > high:
        message = f"image pixels {low}..{high} are outside {MIN_PIXELS}..{MAX_PIXELS}"
        raise RuntimeError(message)
    return low, high


def _pixel_field(item: dict[str, Any], nested: dict[str, Any], key: str) -> int | None:
    value = item[key] if key in item else nested.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        message = f"image {key} is not an integer"
        raise RuntimeError(message)
    return value


def _fetch_image(url: str) -> bytes:
    _check_url(url)
    opener = urllib.request.build_opener(_PublicRedirect())
    request = urllib.request.Request(url, headers={"User-Agent": "favlo"})
    try:
        with opener.open(request, timeout=_FETCH_SECONDS) as response:
            chunks: list[bytes] = []
            total = 0
            while True:
                block = response.read(65536)
                if not block:
                    break
                total += len(block)
                if total > MAX_IMAGE_BYTES:
                    message = "image url is too large"
                    raise RuntimeError(message)
                chunks.append(block)
    except urllib.error.URLError as exc:
        message = "image url could not be fetched"
        raise RuntimeError(message) from exc
    if not chunks:
        message = "image url is empty"
        raise RuntimeError(message)
    return b"".join(chunks)


def _check_url(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname
    if parsed.scheme not in {"http", "https"} or not host:
        message = "image url must be http or https"
        raise RuntimeError(message)
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        found = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        message = "image url did not resolve"
        raise RuntimeError(message) from exc
    for info in found:
        address = ipaddress.ip_address(info[4][0])
        if not address.is_global:
            message = "image url is not a public address"
            raise RuntimeError(message)


class _PublicRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        _check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _smart_size(
    height: int,
    width: int,
    *,
    min_pixels: int = MIN_PIXELS,
    max_pixels: int = MAX_PIXELS,
) -> tuple[int, int]:
    """The Qwen2-VL resize: multiples of 32 inside the pixel limits."""
    if height < 1 or width < 1:
        message = f"image size {width}x{height} is empty"
        raise RuntimeError(message)
    if min_pixels < 1 or max_pixels < min_pixels:
        message = f"image pixels {min_pixels}..{max_pixels} are empty"
        raise RuntimeError(message)
    if max(height, width) / min(height, width) > MAX_RATIO:
        message = f"image aspect {width}x{height} exceeds {MAX_RATIO}"
        raise RuntimeError(message)

    def nearest(value: int) -> int:
        return max(FACTOR, int(math.floor(value / FACTOR + 0.5)) * FACTOR)

    out_h = nearest(height)
    out_w = nearest(width)
    pixels = out_h * out_w
    if pixels > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        out_h = max(FACTOR, int(math.floor(height / beta / FACTOR)) * FACTOR)
        out_w = max(FACTOR, int(math.floor(width / beta / FACTOR)) * FACTOR)
    elif pixels < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        out_h = int(math.ceil(height * beta / FACTOR)) * FACTOR
        out_w = int(math.ceil(width * beta / FACTOR)) * FACTOR
    return out_h, out_w


def _resize(image: np.ndarray, height: int, width: int) -> np.ndarray:
    """Catmull-Rom resize of uint8 HWC."""
    src_h, src_w, channels = image.shape
    out = np.empty((height, width, channels), dtype=np.uint8)
    ys = np.linspace(0, src_h - 1, height)
    xs = np.linspace(0, src_w - 1, width)
    padded = np.pad(image, ((2, 2), (2, 2), (0, 0)), mode="edge")
    for row, y in enumerate(ys):
        y0 = int(math.floor(y))
        fy = y - y0
        for col, x in enumerate(xs):
            x0 = int(math.floor(x))
            fx = x - x0
            acc = np.zeros(channels, dtype=np.float32)
            for ky in range(-1, 3):
                wy = _cubic(fy - ky)
                sample = padded[y0 + ky + 2, x0 + 1 : x0 + 5].astype(np.float32)
                weights = np.array([_cubic(fx - kx) for kx in range(-1, 3)], dtype=np.float32)
                acc += wy * (sample * weights[:, None]).sum(axis=0)
            out[row, col] = np.clip(np.rint(acc), 0, 255).astype(np.uint8)
    return out


def _cubic(offset: float) -> float:
    ax = abs(offset)
    if ax <= 1.0:
        return (1.5 * ax - 2.5) * ax * ax + 1.0
    if ax < 2.0:
        return ((-0.5 * ax + 2.5) * ax - 4.0) * ax + 2.0
    return 0.0


def _patches(pixels: np.ndarray, grid_h: int, grid_w: int) -> np.ndarray:
    """Conv3d patches. Time repeats the frame. Order is a 2×2 merge block."""
    count = grid_h * grid_w
    packed = np.empty((count, CHANNELS * TEMPORAL * PATCH * PATCH), dtype=np.float32)
    blocks_w = grid_w // MERGE
    seq = 0
    for block in range((grid_h // MERGE) * blocks_w):
        bh = block // blocks_w
        bw = block - bh * blocks_w
        for intra in range(MERGE * MERGE):
            ih = intra // MERGE
            iw = intra - ih * MERGE
            y0 = (bh * MERGE + ih) * PATCH
            x0 = (bw * MERGE + iw) * PATCH
            tile = pixels[y0 : y0 + PATCH, x0 : x0 + PATCH]
            cursor = 0
            flat = packed[seq]
            for channel in range(CHANNELS):
                plane = tile[:, :, channel]
                for _time in range(TEMPORAL):
                    flat[cursor : cursor + PATCH * PATCH] = plane.reshape(-1)
                    cursor += PATCH * PATCH
            seq += 1
    return packed


