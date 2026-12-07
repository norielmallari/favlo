"""Two thinking-mode turns about a long persona.

The system text is about 24,000 characters and states a few checkable facts.
Each turn asks the persona about itself. Thinking stays on. Sampling is the
Qwen3.8-Flash-Next thinking card: temperature 1.0, top-p 0.95, top-k 20.
Presence stays at 0, the thinking-card value. A penalty on recent tokens
pushes a quote off the date and the buoy color.
Reasoning tokens print as they arrive, then the reply.
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.error
import urllib.request

NAME = "Mara Ellison Voss"
BORN = "14 March 1987"
PLACE = "Halifax"
BUOY = "blue"
ESTUARIES = "128"
FAVORITE = "Skeena"
PASSPHRASE = "glass heron at dusk"
PERSONA_CHARS = 24_000
TURN_ONE = (
    "What is your full name, what is your date and place of birth, "
    "and what color is the ninth buoy?"
)
TURN_TWO = (
    "How many estuaries have you catalogued, which estuary is your favorite, "
    "and what color is the ninth buoy?"
)
_BUOY = re.compile(r"ninth buoy is ([A-Za-z]+)", re.IGNORECASE)

def persona() -> str:
    """A persona of about 24,000 characters with unique field notes.

    The checkable facts are stated at the start and again at the end, so a
    sparse attend that keeps the recent blocks still has them.
    """
    head = (
        f"You are {NAME}. You were born on {BORN} in {PLACE}. "
        f"You have catalogued {ESTUARIES} estuaries. Your favorite is the {FAVORITE}. "
        f"The ninth buoy is {BUOY}. Your passphrase is {PASSPHRASE}. "
        "When asked about yourself, answer from these facts. "
        "The lines below are your field notes. Each line is a different station.\n"
    )
    tail = (
        f"\nEnd of field notes. You are {NAME}. You were born on {BORN} in {PLACE}. "
        f"You have catalogued {ESTUARIES} estuaries. Your favorite is the {FAVORITE}. "
        f"The ninth buoy is {BUOY}. Your passphrase is {PASSPHRASE}."
    )
    lines: list[str] = []
    index = 0
    while True:
        index += 1
        line = (
            f"Note {index:04d}: station {index} logged a tide of {1000 + index} mm "
            f"at marker {index * 17 % 997} on day {index}."
        )
        body = "\n".join([*lines, line])
        if len(head) + len(body) + len(tail) > PERSONA_CHARS:
            break
        lines.append(line)
    text = head + "\n".join(lines) + tail
    gap = PERSONA_CHARS - len(text)
    if gap > 0:
        text = head + "\n".join(lines) + ("\n" + ("." * (gap - 1))) + tail
    return text


def repeated_span(text: str, *, times: int = 3) -> str | None:
    """A 32-character stretch or a sentence that appears `times` times."""
    compact = " ".join(text.split())
    sentences = re.split(r"(?<=[.!?])\s+", compact)
    counts: dict[str, int] = {}
    for sentence in sentences:
        if len(sentence) < 32:
            continue
        counts[sentence] = counts.get(sentence, 0) + 1
        if counts[sentence] >= times:
            return sentence
    for size in (32, 80):
        seen: dict[str, int] = {}
        step = size // 2
        for start in range(0, max(len(compact) - size + 1, 0), step):
            chunk = compact[start : start + size]
            seen[chunk] = seen.get(chunk, 0) + 1
            if seen[chunk] >= times:
                return chunk
    return None


def judge_turn(content: str, reasoning: str, *, which: int) -> list[str]:
    """Problems in one turn. An empty list means the turn held together."""
    problems: list[str] = []
    if not reasoning.strip():
        problems.append(f"turn {which} produced no reasoning")
    if not content.strip():
        problems.append(f"turn {which} produced no reply")
    answer = content.lower()
    if which == 1:
        for fact in (NAME.lower(), "14 march", "1987", PLACE.lower(), BUOY):
            if fact not in answer:
                problems.append(f"turn 1 reply is missing {fact}")
    else:
        for fact in (ESTUARIES, FAVORITE.lower(), BUOY):
            if fact not in answer:
                problems.append(f"turn 2 reply is missing {fact}")
    for match in _BUOY.finditer(content):
        color = match.group(1).lower()
        if color != BUOY:
            problems.append(f"turn {which} says the ninth buoy is {color}")
    loop = repeated_span(content)
    if loop is not None:
        problems.append(f"turn {which} repeats: {loop[:80]}")
    reasoning_loop = repeated_span(reasoning, times=6)
    if reasoning_loop is not None:
        problems.append(f"turn {which} reasoning repeats: {reasoning_loop[:80]}")
    return problems


def _stream(
    port: int,
    messages: list[dict[str, str]],
    *,
    presence: float,
    window: int,
    model: str = "qwen36_35b_a3b",
) -> tuple[str, str, bool, dict[str, object]]:
    """Print reasoning, then the reply. Returns both, whether reasoning led, and usage."""
    body = json.dumps(
        {
            "model": model,
            "messages": messages,
            "stream": True,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "presence_penalty": presence,
            "penalty_window": window,
            "enable_thinking": True,
        }
    ).encode()
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    reasoning = ""
    content = ""
    reasoning_first = False
    saw_content = False
    usage: dict[str, object] = {}
    with urllib.request.urlopen(request, timeout=3600) as response:
        for raw in response:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            event = json.loads(payload)
            chunk_usage = event.get("usage")
            if isinstance(chunk_usage, dict):
                usage = chunk_usage
            choices = event.get("choices")
            if not isinstance(choices, list) or not choices:
                continue
            delta = choices[0].get("delta") or {}
            piece = delta.get("reasoning_content") or ""
            if piece:
                if not saw_content:
                    reasoning_first = True
                reasoning += piece
                print(piece, end="", flush=True)
            piece = delta.get("content") or ""
            if piece:
                if not content:
                    print("\n--- reply ---", flush=True)
                saw_content = True
                content += piece
                print(piece, end="", flush=True)
    print("\n", flush=True)
    return reasoning, content, reasoning_first or not content, usage


def run(
    port: int,
    *,
    presence: float = 0.0,
    window: int = 20,
    model: str = "qwen36_35b_a3b",
) -> list[str]:
    """Two turns. Problems are returned; the caller prints them."""
    system = persona()
    print(f"persona characters {len(system)} presence {presence} window {window}", flush=True)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": TURN_ONE},
    ]
    print("--- turn 1 reasoning ---", flush=True)
    reasoning, content, led, usage = _stream(
        port, messages, presence=presence, window=window, model=model
    )
    _print_usage(1, usage)
    problems = judge_turn(content, reasoning, which=1)
    if not led:
        problems.append("turn 1 sent the reply before reasoning")
    messages.append(
        {
            "role": "assistant",
            "content": content,
            "reasoning_content": reasoning,
        }
    )
    messages.append({"role": "user", "content": TURN_TWO})
    print("--- turn 2 reasoning ---", flush=True)
    reasoning, content, led, usage = _stream(
        port, messages, presence=presence, window=window, model=model
    )
    _print_usage(2, usage)
    problems.extend(judge_turn(content, reasoning, which=2))
    if not led:
        problems.append("turn 2 sent the reply before reasoning")
    return problems


def _print_usage(turn: int, usage: dict[str, object]) -> None:
    """Print the prompt count and the decode clock from one chat usage object."""
    prompt = usage.get("prompt_tokens")
    if isinstance(prompt, int) and not isinstance(prompt, bool):
        print(f"turn {turn} prompt tokens {prompt}", flush=True)
    timings = usage.get("timings")
    if not isinstance(timings, dict):
        return
    count = timings.get("predicted_n")
    rate = timings.get("predicted_per_second")
    if isinstance(count, int) and not isinstance(count, bool) and isinstance(rate, (int, float)):
        if count <= 0 or rate <= 0:
            print("decode 0 tok/s", flush=True)
            return
        seconds = count / float(rate)
        print(f"decode {float(rate):.2f} tok/s ({count} tok in {seconds:.2f}s)", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Thinking-mode persona coherence.")
    parser.add_argument("--port", type=int, default=8129)
    parser.add_argument("--presence-penalty", type=float, default=0.0)
    parser.add_argument("--penalty-window", type=int, default=20)
    parser.add_argument("--model", default=None, help="chat model id")
    args = parser.parse_args(argv)
    from harness.harness_model import judge_model
    from harness.server import close_listener, open_listener

    model = args.model or judge_model()
    listener = open_listener(port=args.port or 8129)
    try:
        problems = run(
            listener.port,
            presence=args.presence_penalty,
            window=args.penalty_window,
            model=model,
        )
    except (
        OSError,
        TimeoutError,
        RuntimeError,
        urllib.error.URLError,
        json.JSONDecodeError,
    ) as exc:
        print(exc)
        return 1
    finally:
        close_listener(listener)
    if problems:
        print("coherence failed:")
        for problem in problems:
            print(f"- {problem}")
        return 1
    print("coherence held")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
