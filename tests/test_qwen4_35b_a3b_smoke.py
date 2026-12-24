"""Carrot completions for qwen4_35b_a3b. Skips when the record is not installed."""

from __future__ import annotations

import re
import time
from typing import Any

import pytest

from favlo.console import format_rate
from qwen4_35b_a3b.portable import pipeline
from qwen4_35b_a3b.portable.chat import Chat
from qwen4_35b_a3b.portable.record import installed_record
from qwen4_35b_a3b.portable.sampling import VARIANTS
from qwen4_35b_a3b.portable.turn import _engine, _split

CARROT_PROMPT = (
    "Amanda and Celestia have 15 carrots. They collect more carrots for Favlo the Horse. "
    "After collecting, they have 21 carrots. How many carrots did they collect?"
)
_STOP = {248044, 248046}
_INSTRUCT_TOKENS = 384
_THINK_TOKENS = 768
_ANSWER = re.compile(
    r"(?:\*\*|__)?(?:6|six)(?:\*\*|__)?(?:\s+\w+){0,3}\s+carrots?\b",
    re.IGNORECASE,
)


@pytest.fixture(scope="module")
def carrot_runtime():
    root = installed_record()
    if root is None:
        pytest.skip("quantized record is not installed")
    runtime = pipeline.open_runtime(root)
    try:
        yield runtime
    finally:
        runtime.close()


def _complete(
    runtime: Any,
    *,
    thinking: bool,
    temperature: float,
    effort: str | None = None,
) -> str:
    engine = _engine(runtime)
    chat = Chat(runtime.record.root)
    name = effort if effort is not None else ("high" if thinking else "off")
    prompt = chat.encode(
        [{"role": "user", "content": CARROT_PROMPT}],
        None,
        effort=name,
        preserve_thinking=True,
    )
    started = time.perf_counter()
    engine.prefill(prompt, {})
    prefill_seconds = max(time.perf_counter() - started, 1e-3)
    print(format_rate("prefill", len(prompt), prefill_seconds), flush=True)
    card = VARIANTS["thinking" if thinking else "instruct"]
    sampler = {
        "temperature": temperature,
        "top_p": float(card["top_p"]) if temperature else 1.0,
        "top_k": int(card["top_k"]) if temperature else 0,
        "presence": float(card["presence_penalty"]) if temperature else 0.0,
    }
    limit = _THINK_TOKENS if thinking else _INSTRUCT_TOKENS
    started = time.perf_counter()
    token = engine.first(sampler)
    produced: list[int] = []
    while token not in _STOP and len(produced) < limit:
        produced.append(token)
        if len(produced) >= limit:
            break
        token = engine.decode(token, sampler)
    decode_seconds = max(time.perf_counter() - started, 1e-3)
    print(format_rate("decode", max(len(produced), 1), decode_seconds), flush=True)
    return chat.decode(produced)


def test_greedy_instruct(carrot_runtime: Any) -> None:
    text = _complete(carrot_runtime, thinking=False, temperature=0.0)
    _reasoning, answer, _calls = _split(text)
    assert _ANSWER.search(answer or text)


def test_instruct_card(carrot_runtime: Any) -> None:
    text = _complete(carrot_runtime, thinking=False, temperature=0.7)
    _reasoning, answer, _calls = _split(text)
    assert _ANSWER.search(answer or text)


def test_thinking_card(carrot_runtime: Any) -> None:
    text = _complete(carrot_runtime, thinking=True, temperature=1.0)
    reasoning, answer, _calls = _split(text)
    assert reasoning
    assert _ANSWER.search(answer)


def test_effort_low(carrot_runtime: Any) -> None:
    text = _complete(carrot_runtime, thinking=True, temperature=1.0, effort="low")
    reasoning, answer, _calls = _split(text)
    assert reasoning
    assert _ANSWER.search(answer)


def test_effort_high(carrot_runtime: Any) -> None:
    text = _complete(carrot_runtime, thinking=True, temperature=1.0, effort="high")
    reasoning, answer, _calls = _split(text)
    assert reasoning
    assert _ANSWER.search(answer)


def test_effort_xhigh(carrot_runtime: Any) -> None:
    text = _complete(carrot_runtime, thinking=True, temperature=1.0, effort="xhigh")
    reasoning, answer, _calls = _split(text)
    assert reasoning
    assert _ANSWER.search(answer)
