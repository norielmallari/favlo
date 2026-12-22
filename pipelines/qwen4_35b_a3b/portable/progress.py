"""Console rows for this pipeline.

``begin``, ``count``, and ``end`` post and return. The host thread paints.
A count in the token loop does not format a line and does not wait.
"""

from __future__ import annotations

import time
from typing import Any

from favlo.console import format_rate, publish_count


class LoadRow:
    """One ``load`` row. A missing console counts nothing and paints nothing."""

    def __init__(self, console: Any, total: int, detail: str) -> None:
        self.console = console
        self.done = 0
        self.progress = None
        self.started = time.perf_counter()
        if console is None or total <= 0 or not getattr(console, "shows_bars", False):
            return
        self.progress = console.begin("load", total=total, unit="bytes", detail=detail)

    def add(self, step: int) -> None:
        if self.progress is None or step <= 0:
            return
        self.done += int(step)
        publish_count(self.console, self.progress, self.done)

    def close(self) -> None:
        progress = self.progress
        if progress is None:
            return
        self.progress = None
        elapsed = max(time.perf_counter() - self.started, 1e-3)
        end_phase(self.console, progress, format_rate("load", self.done, elapsed, unit="bytes"))


class VisionRow:
    """One ``sample`` row for the vision tower. The painted label is ``vision``."""

    def __init__(self, console: Any, total: int) -> None:
        self.console = console
        self.done = 0
        self.progress = None
        self.started = time.perf_counter()
        if console is None or total <= 0 or not getattr(console, "shows_bars", False):
            return
        self.progress = console.begin("sample", total=total, unit="layers", detail="vision")

    def add(self, step: int = 1) -> None:
        if self.progress is None or step <= 0:
            return
        self.done += int(step)
        publish_count(self.console, self.progress, self.done)

    def close(self) -> None:
        progress = self.progress
        if progress is None:
            return
        self.progress = None
        elapsed = max(time.perf_counter() - self.started, 1e-3)
        end_phase(
            self.console,
            progress,
            format_rate("sample", self.done, elapsed, unit="layers"),
        )


def begin_decode(console: Any) -> Any:
    """An open-ended decode row. Plain mode and a missing console stay quiet."""
    if console is None or not getattr(console, "live_decode", False):
        return None
    return console.begin("decode", total=0, unit="tok")


def note_decode(console: Any, progress: Any, done: int) -> None:
    if progress is None:
        return
    publish_count(console, progress, int(done))


def end_phase(console: Any, progress: Any, summary: str) -> None:
    if progress is None:
        log = getattr(console, "log", None) if console is not None else None
        if callable(log) and summary:
            log(summary)
        return
    if getattr(progress, "closed", False):
        return
    console.end(progress, summary)
