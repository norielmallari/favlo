"""Sampler card for Qwen4-35B-A3B. Numbers are this model's card."""

from __future__ import annotations

VARIANTS = {
    "thinking": {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "presence_penalty": 0.0,
        "reasoning_effort": "high",
    },
    "instruct": {
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "presence_penalty": 1.5,
        "reasoning_effort": "off",
    },
}
DEFAULT_VARIANT = "thinking"
DEFAULT_THINKING = True
DEFAULT_REASONING_EFFORT = "high"
CONTEXT_LENGTH = 131072
