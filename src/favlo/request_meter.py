"""Disk-load and vision notes for the request that is open.

The console records each note as it is logged. ``usage_object`` copies them
onto the response after ``reset`` arms this process for that call. A process
that has not been armed leaves the usage object unchanged.
"""

from __future__ import annotations

import re
import threading
from typing import Any

_LOCK = threading.Lock()
_ARMED = False
_PREFIX_LOAD = 0
_VISION: list[dict[str, Any]] = []
_LAST = ""

_VISION_LINE = re.compile(r"^vision (patches|merged|cache|cached) (\d+)$")
_LOAD_LINE = re.compile(r"^prefix load (\d+) tokens$")


def reset() -> None:
    """Clear the notes and arm collection for the request that is about to run."""
    global _ARMED, _PREFIX_LOAD, _LAST
    with _LOCK:
        _ARMED = True
        _PREFIX_LOAD = 0
        _VISION.clear()
        _LAST = ""


def finish() -> None:
    """Drop the notes once the response has copied them."""
    global _ARMED, _PREFIX_LOAD, _LAST
    with _LOCK:
        _ARMED = False
        _PREFIX_LOAD = 0
        _VISION.clear()
        _LAST = ""


def observe_line(line: str) -> None:
    """Record one formatted console line. The same line twice is one note."""
    global _PREFIX_LOAD, _LAST
    text = line.strip()
    if not text:
        return
    with _LOCK:
        if not _ARMED or text == _LAST:
            return
        _LAST = text
        loaded = _LOAD_LINE.match(text)
        if loaded is not None:
            _PREFIX_LOAD = int(loaded.group(1))
            return
        vision = _VISION_LINE.match(text)
        if vision is None:
            return
        _VISION.append({"kind": vision.group(1), "count": int(vision.group(2))})


def apply_usage(usage: dict[str, Any]) -> None:
    """Copy the armed notes onto one usage object."""
    with _LOCK:
        if not _ARMED:
            return
        loaded = _PREFIX_LOAD
        vision = [dict(item) for item in _VISION]
    for key in ("input_tokens_details", "prompt_tokens_details"):
        details = usage.get(key)
        if isinstance(details, dict):
            details["prefix_load_tokens"] = loaded
    if vision:
        usage["vision"] = vision
