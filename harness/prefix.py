"""Score a prefix reload on the listener.

Two short Responses calls. After the first decode line, the resident model
is unloaded on that same listener. The second call must load that prefix
from disk and extend it. Exit 0 when that load holds. ``auto`` is refused
because the second request may be a different checkpoint.

    uv run python -m harness.prefix --model example-model
"""

from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request
from typing import Any

from harness.benchmarks.serve import Server
from harness.coding.loop import prefix_problems
from harness.file_session import parse_requests
from harness.turn_usage import usage_log

_FIRST = "Reply with the single word apple."
_SECOND = "Reply with the single word oats."


def argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Score a prefix reload on the listener.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--preserve-thinking", choices=("on", "off"), default="off")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = argument_parser()
    args = parser.parse_args(argv)
    stem = args.model.partition(":")[0]
    if stem == "auto":
        print("auto does not score a prefix reload", flush=True)
        return 1
    server = Server(pipeline=stem)
    records: list[dict[str, Any]] = []
    try:
        server.start()
        base = f"http://127.0.0.1:{server.port}/v1"
        reply, first = _reply(base, _body(args.model, _FIRST))
        records.append(first)
        print("unloading model", flush=True)
        server.restart()
        _text, second = _reply(
            base,
            _body(
                args.model,
                [
                    {"type": "message", "role": "user", "content": _FIRST},
                    {"type": "message", "role": "assistant", "content": reply},
                    {"type": "message", "role": "user", "content": _SECOND},
                ],
            ),
        )
        records.append(second)
        problems = prefix_problems(
            parse_requests(usage_log(records)),
            preserve_thinking=args.preserve_thinking == "on",
        )
    finally:
        server.stop()
    for note in problems:
        print(note, flush=True)
    if problems:
        return 1
    print("passed")
    return 0


def _body(model: str, content: str | list[dict[str, str]]) -> dict[str, Any]:
    return {
        "model": model,
        "input": content,
        "stream": False,
        "store": False,
        "reasoning": {"effort": "none"},
        "max_output_tokens": 32,
    }


def _reply(base: str, body: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    request = urllib.request.Request(
        f"{base}/responses",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            payload = json.loads(response.read().decode())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise SystemExit(f"HTTP {exc.code} {detail}") from exc
    text = _output_text(payload)
    print(text, flush=True)
    usage = payload.get("usage") if isinstance(payload, dict) else None
    return text, _record(usage if isinstance(usage, dict) else {})


def _record(usage: dict[str, Any]) -> dict[str, Any]:
    """One turn, in the shape ``usage_log`` reads."""
    details = usage.get("input_tokens_details")
    if not isinstance(details, dict):
        details = {}
    vision = usage.get("vision")
    timings = usage.get("timings")
    return {
        "prompt_tokens": _count(usage.get("input_tokens")),
        "completion_tokens": _count(usage.get("output_tokens")),
        "cached_tokens": _count(details.get("cached_tokens")),
        "prefix_load_tokens": _count(details.get("prefix_load_tokens")),
        "vision": vision if isinstance(vision, list) else [],
        "timings": timings if isinstance(timings, dict) else {},
    }


def _count(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return value


def _output_text(body: object) -> str:
    if not isinstance(body, dict):
        return ""
    output = body.get("output")
    if not isinstance(output, list):
        return ""
    parts: list[str] = []
    for item in output:
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        content = item.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type") == "output_text":
                parts.append(str(part.get("text") or ""))
    return "".join(parts)


if __name__ == "__main__":
    raise SystemExit(main())
