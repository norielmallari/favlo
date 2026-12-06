"""Serve entry for Qwen4-35B-A3B."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from favlo.language_pipeline import LanguagePipeline
from favlo.pipeline import Runtime
from qwen4_35b_a3b.portable import commands
from qwen4_35b_a3b.portable.record import Record
from qwen4_35b_a3b.portable.sampling import (
    CONTEXT_LENGTH,
    DEFAULT_REASONING_EFFORT,
    DEFAULT_THINKING,
    DEFAULT_VARIANT,
    VARIANTS,
)
from qwen4_35b_a3b.portable.turn import run_turn


class Session(Runtime):
    def __init__(self, record: Record) -> None:
        self.record = record
        self._owner = record.owner
        self._stop = None

    def close(self) -> None:
        self.record.close()


class Qwen4Pipeline(LanguagePipeline):
    context_length = CONTEXT_LENGTH
    variants = VARIANTS
    default_variant = DEFAULT_VARIANT
    default_thinking = DEFAULT_THINKING
    default_reasoning_effort = DEFAULT_REASONING_EFFORT

    def has_vision(self) -> bool:
        return True

    def main(self, argv: Sequence[str]) -> int:
        return commands.main(list(argv))

    def open_runtime(self, path: Path, **kwargs: object) -> Session:
        session = Session.__new__(Session)
        owner = kwargs.get("owner")
        text = owner if isinstance(owner, str) and owner else f"qwen4_35b_a3b:{id(session)}"
        session.record = Record(path, text)
        session._owner = text
        session._stop = None
        return session

    def handle_responses(self, reply, runtime, body, selection, args, state) -> None:
        del state
        run_turn(reply, runtime, body, selection, args)


pipeline = Qwen4Pipeline()
handle_responses = pipeline
