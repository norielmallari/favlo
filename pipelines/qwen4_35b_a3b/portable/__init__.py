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

    def on_open(self, runtime, reply, selection) -> None:
        from qwen4_35b_a3b.metal41.firing import open_request
        from qwen4_35b_a3b.portable.turn import _engine

        super().on_open(runtime, reply, selection)
        _engine(runtime)
        open_request(runtime)

    def prepare(self, reply, runtime, body, selection, args, state) -> None:
        super().prepare(reply, runtime, body, selection, args, state)
        runtime._foem_prompt = None
        runtime._foem_decode = []
        runtime._foem_images = []
        runtime._foem_videos = []

    def on_finish(self, runtime, selection, *, complete: bool) -> None:
        from qwen4_35b_a3b.metal41.firing import finish_request
        from qwen4_35b_a3b.portable.turns import finish_store

        super().on_finish(runtime, selection, complete=complete)
        finish_request(runtime, selection, complete=complete)
        finish_store(runtime, selection, complete=complete)

    def main(self, argv: Sequence[str]) -> int:
        return commands.main(list(argv))

    def open_runtime(self, path: Path, **kwargs: object) -> Session:
        session = Session.__new__(Session)
        owner = kwargs.get("owner")
        text = owner if isinstance(owner, str) and owner else f"qwen4_35b_a3b:{id(session)}"
        session.record = Record(path, text, kwargs.get("console"))
        from qwen4_35b_a3b.portable.kv import kv_mode

        named = kwargs.get("kv_cache")
        session.kv_cache = kv_mode(named if isinstance(named, str) else None)
        session._owner = text
        session._stop = None
        return session

    def handle_responses(self, reply, runtime, body, selection, args, state) -> None:
        del state
        run_turn(reply, runtime, body, selection, args)


pipeline = Qwen4Pipeline()
handle_responses = pipeline


def idle_heartbeat(runtime, selection=None) -> None:
    """Write the finished expert histogram. The worker lull calls this."""
    from qwen4_35b_a3b.metal41.firing import idle_heartbeat as pump

    pump(runtime, selection)
