"""Live key-cache length for this pipeline.

The served window is the checkpoint context. The buffer opens at one step and
grows by that step until the prompt fits, and it stops at the window. The
n-gram cache takes only the bytes that growth can still spare.
"""

from __future__ import annotations

from qwen4_35b_a3b.portable.sampling import CONTEXT_LENGTH

CONTEXT_CAP = CONTEXT_LENGTH
CONTEXT_STEP = 4096
PLANES = 40
POSITION = 512
_SLACK = 512 * 1024 * 1024


def kv_bytes(positions: int) -> int:
    """Bytes of the half cache at ``positions``, forty planes of 512."""
    return PLANES * int(positions) * POSITION


def context_target(length: int, ctx: int) -> int:
    """Next step that covers ``length``, or ``ctx`` when it already does."""
    need = int(length)
    held = int(ctx)
    if need <= held:
        return held
    if need > CONTEXT_CAP:
        message = f"prompt length {need} is past the {CONTEXT_CAP} context window"
        raise RuntimeError(message)
    target = ((need + CONTEXT_STEP - 1) // CONTEXT_STEP) * CONTEXT_STEP
    return min(target, CONTEXT_CAP)


def ngram_cache_budget(room: int, ctx: int) -> int:
    """Host bytes left after the cache can still grow to the served window.

    Growth keeps the old buffer until the new one is filled, so the reserve
    is the window plus the previous step.
    """
    previous = max(CONTEXT_CAP - CONTEXT_STEP, int(ctx))
    peak = kv_bytes(CONTEXT_CAP) + kv_bytes(previous)
    return max(0, int(room) - peak - _SLACK)
