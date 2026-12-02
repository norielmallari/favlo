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
from harness.coding.loop import _wait_latest_decode, prefix_problems
from harness.file_session import parse_requests, pipeline_log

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
    try:
        server.start()
        base = f"http://127.0.0.1:{server.port}/v1"
        reply = _reply(base, _body(args.model, _FIRST))
        _wait_latest_decode(server, stem)
        print("unloading model", flush=True)
        server.restart()
        _reply(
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
        _wait_latest_decode(server, stem)
        problems = prefix_problems(
            parse_requests(pipeline_log(server.log.text(), stem)),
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


def _reply(base: str, body: dict[str, Any]) -> str:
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
    return text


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
