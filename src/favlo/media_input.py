"""Bytes for one chat image or video part.

A part may name a ``data:`` URL, raw base64, a public ``http`` or ``https``
URL, or a stored ``favlo://`` URI of the matching kind. ``file://`` is
refused. Voice and music URIs are read here and are not chat parts.
The request and the stored chain keep the URI.
"""

from __future__ import annotations

import base64
import ipaddress
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from favlo.images import load_image
from favlo.logs import favlo_home
from favlo.music import load_music
from favlo.videos import load_video
from favlo.voice import load_voice

MAX_IMAGE_BYTES = 64 * 1024 * 1024
MAX_VIDEO_BYTES = 256 * 1024 * 1024
MAX_AUDIO_BYTES = 64 * 1024 * 1024
_FETCH_SECONDS = 30.0
_ID = re.compile(r"^[A-Za-z0-9_-]+$")
_KINDS = {
    "images": frozenset({"png"}),
    "videos": frozenset({"mp4"}),
    "voice": frozenset({"wav", "mp3", "flac"}),
    "music": frozenset({"wav", "mp3", "flac"}),
}
_CAPS = {
    "images": MAX_IMAGE_BYTES,
    "videos": MAX_VIDEO_BYTES,
    "voice": MAX_AUDIO_BYTES,
    "music": MAX_AUDIO_BYTES,
}


def image_bytes(part: dict[str, Any], *, home: Path | None = None) -> bytes:
    """The still named by one image part."""
    return _part_bytes(part, "image_url", "image", "image", "images", home)


def video_bytes(part: dict[str, Any], *, home: Path | None = None) -> bytes:
    """The clip named by one video part."""
    return _part_bytes(part, "video_url", "video", "video", "videos", home)


def stored_bytes(
    uri: str,
    *,
    expect: str | None = None,
    home: Path | None = None,
) -> bytes:
    """Bytes for one stored ``favlo://`` URI.

    ``expect`` is ``images``, ``videos``, ``voice``, or ``music`` when the
    caller already knows the kind. A mismatch is refused.
    """
    kind, item_id, ext = _parse_favlo(uri)
    if expect is not None and kind != expect:
        message = f"favlo URI is not a stored {_noun(expect)}"
        raise RuntimeError(message)
    blob = _read_stored(kind, item_id, ext, home)
    if blob is None:
        message = f"stored {_noun(kind)} is missing"
        raise RuntimeError(message)
    cap = _CAPS[kind]
    if len(blob) > cap:
        message = f"{_noun(kind)} is too large"
        raise RuntimeError(message)
    return blob


def _part_bytes(
    part: dict[str, Any],
    primary: str,
    secondary: str,
    label: str,
    expect: str,
    home: Path | None,
) -> bytes:
    raw = part.get(primary, part.get(secondary, part.get("url")))
    if isinstance(raw, dict):
        raw = raw.get("url")
    if not isinstance(raw, str) or not raw:
        message = f"{label} part has no data"
        raise RuntimeError(message)
    if raw.startswith("data:"):
        blob = _data_url(raw, label)
    elif raw.startswith("favlo://"):
        blob = stored_bytes(raw, expect=expect, home=home)
    elif "://" in raw:
        if not raw.startswith(("http://", "https://")):
            message = f"{label} url must be http or https"
            raise RuntimeError(message)
        blob = _fetch(raw, label, _CAPS[expect])
    else:
        blob = _raw_base64(raw, label)
    cap = _CAPS[expect]
    if len(blob) > cap:
        message = f"{label} is too large" if label == "video" else f"{label} url is too large"
        raise RuntimeError(message)
    return blob


def _data_url(raw: str, label: str) -> bytes:
    header, _, payload = raw.partition(",")
    if "base64" not in header:
        message = f"{label} data url is not base64"
        raise RuntimeError(message)
    try:
        return base64.b64decode("".join(payload.split()), validate=True)
    except (ValueError, TypeError) as exc:
        message = f"{label} data url is not base64"
        raise RuntimeError(message) from exc


def _raw_base64(raw: str, label: str) -> bytes:
    try:
        return base64.b64decode(raw, validate=True)
    except (ValueError, TypeError) as exc:
        message = f"{label} url must be http, https, or base64"
        raise RuntimeError(message) from exc


def _fetch(url: str, label: str, cap: int) -> bytes:
    _check_url(url, label)
    opener = urllib.request.build_opener(_PublicRedirect(label))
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
                if total > cap:
                    if label == "video":
                        message = "video is too large"
                    else:
                        message = f"{label} url is too large"
                    raise RuntimeError(message)
                chunks.append(block)
    except RuntimeError:
        raise
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        message = "video fetch failed" if label == "video" else f"{label} url could not be fetched"
        raise RuntimeError(message) from exc
    if not chunks:
        message = f"{label} url is empty"
        raise RuntimeError(message)
    return b"".join(chunks)


def _check_url(url: str, label: str) -> None:
    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname
    if parsed.scheme not in {"http", "https"} or not host:
        message = f"{label} url must be http or https"
        raise RuntimeError(message)
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        found = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        message = f"{label} url did not resolve"
        raise RuntimeError(message) from exc
    for info in found:
        address = ipaddress.ip_address(info[4][0])
        if not address.is_global:
            message = f"{label} url is not a public address"
            raise RuntimeError(message)


class _PublicRedirect(urllib.request.HTTPRedirectHandler):
    def __init__(self, label: str) -> None:
        super().__init__()
        self._label = label

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        _check_url(newurl, self._label)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _parse_favlo(uri: str) -> tuple[str, str, str | None]:
    parsed = urllib.parse.urlparse(uri)
    if (
        parsed.scheme != "favlo"
        or parsed.query
        or parsed.fragment
        or parsed.username
        or parsed.password
        or parsed.port is not None
    ):
        message = "favlo URI is not a stored media file"
        raise RuntimeError(message)
    kind = parsed.netloc
    name = parsed.path[1:] if parsed.path.startswith("/") else parsed.path
    if kind not in _KINDS or not name or "/" in name or "\\" in name:
        message = "favlo URI is not a stored media file"
        raise RuntimeError(message)
    stem, dot, ext = name.rpartition(".")
    if dot and ext in _KINDS[kind] and stem and "." not in stem:
        item_id, suffix = stem, ext
    else:
        item_id, suffix = name, None
    if not _ID.fullmatch(item_id):
        message = "favlo URI is not a stored media file"
        raise RuntimeError(message)
    return kind, item_id, suffix


def _read_stored(
    kind: str,
    item_id: str,
    ext: str | None,
    home: Path | None,
) -> bytes | None:
    root = favlo_home() if home is None else home
    if kind == "images":
        if ext not in {None, "png"}:
            return None
        return load_image(item_id, home=root)
    if kind == "videos":
        if ext not in {None, "mp4"}:
            return None
        return load_video(item_id, home=root)
    load = load_music if kind == "music" else load_voice
    try:
        loaded = load(item_id, ext, home=root, default="wav")
    except ValueError:
        return None
    if loaded is None:
        return None
    return loaded[0]


def _noun(kind: str) -> str:
    if kind == "images":
        return "image"
    if kind == "videos":
        return "video"
    return kind
