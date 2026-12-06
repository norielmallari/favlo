"""Metal device package. Serve loads the portable entry."""

from __future__ import annotations


def __getattr__(name: str):
    if name in {"pipeline", "handle_responses"}:
        from qwen4_35b_a3b.portable import pipeline

        return pipeline
    message = f"module {__name__} has no attribute {name}"
    raise AttributeError(message)
