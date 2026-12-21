"""Sampler card for Qwen4-35B-A3B.

The checkpoint card's thinking draw is temperature 1.0, top-p 0.95, top-k 20,
presence penalty 0. The non-thinking draw is temperature 0.7, top-p 0.8,
top-k 20, presence penalty 1.5. Min-p and repetition penalty stay unset here.
A registry row or a request sets them. Unset means min-p 0 and repetition
penalty 1, which leave the draw unchanged. Temperature 0 is an argmax. A positive temperature draws a fresh 32-bit
value on each token. A request seed does not change that draw. ``draw_seed``
with a seed is the test replay.
"""

from __future__ import annotations

import secrets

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
# The checkpoint template keeps earlier traces when this field is omitted.
PRESERVE_THINKING = True
CONTEXT_LENGTH = 131072


def draw_seed(seed: int | None, position: int) -> int:
    """Uniform source for one positive-temperature token.

    A live draw passes no seed and receives a fresh 32-bit value. A seed
    mixes with the position so a test can replay one token.
    """
    if seed is None:
        return secrets.randbits(32) or 1
    mixed = (int(seed) + int(position)) & 0xFFFFFFFF
    return mixed or 1
