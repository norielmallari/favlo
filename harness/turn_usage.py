"""Request rates taken from a response usage object."""

from __future__ import annotations

from typing import Any

from harness.file_session import RequestRate, parse_requests


def rates_from_client(client: Any) -> list[RequestRate]:
    """Rates recorded by the shared chat client for this process."""
    raw = getattr(client, "turn_usage", None)
    if not isinstance(raw, list):
        return []
    return parse_requests(usage_log([item for item in raw if isinstance(item, dict)]))


def usage_log(records: list[dict[str, Any]]) -> str:
    """The console lines one response usage object stands in for."""
    lines: list[str] = []
    for record in records:
        prompt = _count(record.get("prompt_tokens"))
        lines.append(f"prompt tokens {prompt}")
        loaded = _count(record.get("prefix_load_tokens"))
        cached = _count(record.get("cached_tokens"))
        if loaded:
            lines.append(f"prefix load {loaded} tokens")
        if cached:
            lines.append(f"cache hit {cached}")
        elif not loaded:
            lines.append("cache miss")
        for note in record.get("vision") or []:
            if not isinstance(note, dict):
                continue
            kind = note.get("kind")
            count = note.get("count")
            if kind in {"patches", "merged", "cache", "cached"} and isinstance(count, int):
                lines.append(f"vision {kind} {count}")
        timings = record.get("timings") if isinstance(record.get("timings"), dict) else {}
        lines.append(_clock("prefill", timings.get("prompt_n"), timings.get("prompt_per_second")))
        lines.append(
            _clock("decode", timings.get("predicted_n"), timings.get("predicted_per_second"))
        )
    return "\n".join(lines)


def _count(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return value


def _clock(phase: str, count: object, per_second: object) -> str:
    tokens = _count(count)
    rate = 0.0
    if isinstance(per_second, (int, float)) and not isinstance(per_second, bool):
        rate = float(per_second)
    if tokens <= 0 or rate <= 0:
        return f"{phase} 0 tok/s"
    seconds = tokens / float(rate)
    return f"{phase} {float(rate):.2f} tok/s ({tokens} tok in {seconds:.2f}s)"
