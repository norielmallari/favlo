"""GPTQ rounding on the fp4 expert grid, with the FOEM column update.

Frantar et al., "GPTQ: Accurate Post-Training Quantization for Generative
Pre-trained Transformers", 2022, Algorithm 1. Zheng et al., "First-Order Error
Matters", AAAI 2026, arXiv:2507.11017, Algorithm 1. Columns are rounded in
order. Each residual is spread over the columns not yet rounded, weighted by
the upper Cholesky factor of the inverse input Gram. FOEM shrinks that
residual by ``beta`` times the column's drift from the original weights, then
pulls the next column toward those original weights by the same factor.

The grid is the one the kernels read: E2M1, one round-up E8M0 scale per 32
along K. ``beta`` 0 is GPTQ. The published FOEM tables use ``beta`` 0.1.
fp8 planes stay on round-to-nearest.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from qwen4_35b_a3b.portable.codec import (
    FP4_ENDPOINT,
    FP4_MAGNITUDES,
    e8m0,
    scale_values,
)

BLOCK = 32
BETA = 0.1
SEQUENCE_LENGTH = 2048
_PIECES = {"swe": 4, "code": 2, "tool": 2, "chat": 2}


def _round_column(values: np.ndarray, scale: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nearest E2M1 codes and the restored column."""
    safe = np.where(scale == 0, np.float32(1), scale)
    coded = values / safe
    magnitude = np.abs(coded)[:, None]
    choice = np.argmin(np.abs(magnitude - FP4_MAGNITUDES), axis=1).astype(np.uint8)
    sign = np.where(values < 0, np.uint8(8), np.uint8(0))
    code = choice | sign
    restored = np.where(
        scale == 0,
        np.float32(0),
        np.where(values < 0, np.float32(-1), np.float32(1)) * FP4_MAGNITUDES[choice] * scale,
    )
    return code, restored


def _pack_nibbles(nibbles: np.ndarray) -> np.ndarray:
    return nibbles[:, 0::2] | (nibbles[:, 1::2] << np.uint8(4))


def _inverse_factor(hessian: np.ndarray, damp: float) -> tuple[np.ndarray, np.ndarray]:
    """Upper factor of ``(H + damp)^-1``, and the dead-column mask."""
    base = np.array(hessian, dtype=np.float64, copy=True)
    last = None
    for factor in (1.0, 10.0, 100.0):
        gram = np.array(base, copy=True)
        diagonal = np.diag(gram).copy()
        dead = diagonal <= 0.0
        gram[dead, dead] = 1.0
        diagonal[dead] = 1.0
        gram[np.diag_indices_from(gram)] += (damp * factor) * float(np.mean(diagonal))
        try:
            lower = np.linalg.cholesky(gram)
        except np.linalg.LinAlgError as exc:
            last = exc
            continue
        eye = np.eye(gram.shape[0], dtype=np.float64)
        inverse_lower = np.linalg.solve(lower, eye)
        inverse = inverse_lower.T @ inverse_lower
        upper = np.linalg.cholesky(inverse).T
        return np.ascontiguousarray(upper, dtype=np.float32), dead
    message = "input Gram is not positive definite"
    raise np.linalg.LinAlgError(message) from last


def foem_fp4(
    matrix: np.ndarray,
    hessian: np.ndarray,
    *,
    beta: float = BETA,
    damp: float = 0.01,
    block: int = 128,
    chunk: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack ``[rows, K]`` as fp4. ``hessian`` is the Gram along K.

    Returns packed nibbles ``[rows, K / 2]`` and E8M0 scales ``[rows, K / 32]``.
    """
    weight = np.ascontiguousarray(matrix, dtype=np.float32)
    rows, inner = weight.shape
    if inner % BLOCK or block % BLOCK or hessian.shape != (inner, inner):
        message = f"inner {inner} block {block} does not match the Gram {hessian.shape}"
        raise ValueError(message)
    upper, dead = _inverse_factor(hessian, damp)
    packed = np.empty((rows, inner // 2), dtype=np.uint8)
    scales = np.empty((rows, inner // BLOCK), dtype=np.uint8)
    for start in range(0, rows, chunk):
        stop = min(start + chunk, rows)
        work = np.array(weight[start:stop], dtype=np.float32)
        original = np.array(work, dtype=np.float32)
        work[:, dead] = 0.0
        nibbles = np.empty(work.shape, dtype=np.uint8)
        for b0 in range(0, inner, block):
            b1 = min(b0 + block, inner)
            width = b1 - b0
            part = work[:, b0:b1]
            orig = original[:, b0:b1]
            errors = np.zeros((stop - start, width), dtype=np.float32)
            factor = upper[b0:b1, b0:b1]
            scale = np.ones(stop - start, dtype=np.float32)
            for i in range(width):
                column = b0 + i
                if dead[column]:
                    nibbles[:, column] = 0
                    if column % BLOCK == 0:
                        scales[start:stop, column // BLOCK] = 0
                    continue
                if column % BLOCK == 0:
                    amax = np.max(np.abs(part[:, i : i + BLOCK]), axis=1)
                    biased = e8m0(amax, FP4_ENDPOINT)
                    scales[start:stop, column // BLOCK] = biased
                    scale = scale_values(biased)
                code, restored = _round_column(part[:, i], scale)
                nibbles[:, column] = code
                diagonal = float(factor[i, i])
                if diagonal == 0.0:
                    message = f"column {column} has a zero inverse diagonal"
                    raise RuntimeError(message)
                drift = part[:, i] - orig[:, i]
                error = ((part[:, i] - restored) - np.float32(beta) * drift) / np.float32(diagonal)
                errors[:, i] = error
                if i + 1 < width:
                    coeff = np.array(factor[i, i + 1 :], dtype=np.float32, copy=True)
                    coeff[dead[column + 1 : b1]] = 0.0
                    part[:, i + 1 :] -= error[:, None] * coeff
                    nxt = column + 1
                    if not dead[nxt]:
                        part[:, i + 1] -= np.float32(beta) * (part[:, i + 1] - orig[:, i + 1])
            if b1 < inner:
                coeff = np.array(upper[b0:b1, b1:], dtype=np.float32, copy=True)
                coeff[:, dead[b1:]] = 0.0
                work[:, b1:] -= errors @ coeff
                if not dead[b1]:
                    work[:, b1] -= np.float32(beta) * (work[:, b1] - original[:, b1])
            if not np.isfinite(work).all():
                message = "FOEM update left a non-finite weight"
                raise RuntimeError(message)
        packed[start:stop] = _pack_nibbles(nibbles)
    return packed, scales


def restore_fp4(packed: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Float matrix from packed nibbles and E8M0 scales."""
    rows, half = packed.shape
    inner = half * 2
    codes = np.empty((rows, inner), dtype=np.uint8)
    codes[:, 0::2] = packed & 0xF
    codes[:, 1::2] = packed >> 4
    sign = np.where(codes & 0x8, np.float32(-1.0), np.float32(1.0))
    values = sign * FP4_MAGNITUDES[codes & 0x7]
    factor = scale_values(scales)
    restored = values.reshape(rows, inner // BLOCK, BLOCK) * factor[..., None]
    return restored.reshape(rows, inner)


def image_bytes(packed: np.ndarray, scales: np.ndarray) -> bytes:
    """Codes then scales, the fp4 expert image layout."""
    return np.ascontiguousarray(packed).tobytes() + np.ascontiguousarray(scales).tobytes()


def relative_error(
    weight: np.ndarray,
    packed: np.ndarray,
    scales: np.ndarray,
    hessian: np.ndarray,
    *,
    sample: int = 256,
) -> float:
    """``tr(E H E^T) / tr(W H W^T)`` on at most ``sample`` rows."""
    step = max(1, weight.shape[0] // sample)
    rows = slice(0, weight.shape[0], step)
    got = weight[rows].astype(np.float64)
    error = got - restore_fp4(packed[rows], scales[rows]).astype(np.float64)
    gram = np.asarray(hessian, dtype=np.float64)
    denom = float(np.sum((got @ gram) * got))
    if denom == 0.0:
        return 0.0
    return float(np.sum((error @ gram) * error) / denom)


def _sequence_label() -> str:
    from favlo.calibration_corpus import QUOTAS

    return ",".join(f"{kind}:{quota}" for kind, quota in QUOTAS)


def _rows(kind: str) -> list:
    from favlo.calibration_corpus import load

    return load(kind)


def _call_start(root: Path, ids: list[int]) -> int | None:
    """Token index 128 before the first tool call, or None when the row has none."""
    from qwen4_35b_a3b.portable.chat import Chat

    text = Chat(root).decode(ids)
    if "<tool_call>" not in text:
        return None
    lo = 0
    hi = len(ids)
    while lo < hi:
        mid = (lo + hi) // 2
        if "<tool_call>" in Chat(root).decode(ids[:mid]):
            hi = mid
        else:
            lo = mid + 1
    return max(0, lo - 128)


def _window(root: Path, kind: str, row: object, cap: int) -> list[int]:
    from qwen4_35b_a3b.portable.chat import encode_chat

    if not isinstance(row, dict):
        message = "calibration row is not an object"
        raise TypeError(message)
    messages = row["messages"]
    tools = row.get("tools")
    ids = encode_chat(root, messages, tools, False)
    start = 0
    if kind == "swe":
        found = _call_start(root, ids)
        if found is None:
            return []
        start = found
    return ids[start : start + _PIECES[kind] * cap]


def calibration_sequences(root: Path) -> list[list[int]]:
    """128 sequences of 2048 tokens from the shared calibration corpus.

    The dialogs are the same files Qwen3.8 calibrates with. This checkpoint's
    chat template renders them.
    """
    from favlo.calibration_corpus import QUOTAS
    from favlo.logs import artifacts_dir

    cached = artifacts_dir() / "qwen4_35b_a3b" / "sequences.npy"
    label_path = cached.with_suffix(".label")
    label = _sequence_label()
    count = sum(quota for _kind, quota in QUOTAS)
    if cached.is_file() and label_path.is_file() and label_path.read_text() == label:
        held = np.load(cached)
        if held.ndim == 2 and held.shape == (count, SEQUENCE_LENGTH):
            return [row.astype(np.int64).tolist() for row in held]
    cap = SEQUENCE_LENGTH
    sequences: list[list[int]] = []
    for kind, quota in QUOTAS:
        pending: list[int] = []
        got = 0
        for row in _rows(kind):
            if got >= quota:
                break
            try:
                ids = _window(root, kind, row, cap)
            except (RuntimeError, json.JSONDecodeError, ValueError, KeyError, TypeError):
                continue
            pending.extend(ids)
            while len(pending) >= cap and got < quota:
                sequences.append(pending[:cap])
                pending = pending[cap:]
                got += 1
                print(f"sequence {len(sequences)} {kind}", flush=True)
        if got < quota:
            message = f"{kind} packed {got} sequences, need {quota}"
            raise RuntimeError(message)
    array = np.asarray(sequences, dtype=np.int32)
    cached.parent.mkdir(parents=True, exist_ok=True)
    np.save(cached, array)
    label_path.write_text(label)
    return sequences


def load_progress(path: Path) -> set[int]:
    if not path.is_file():
        return set()
    body = json.loads(path.read_text())
    done = body.get("layers")
    if not isinstance(done, list):
        return set()
    return {int(item) for item in done}


def store_progress(path: Path, layers: set[int]) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps({"beta": BETA, "layers": sorted(layers)}))
    temporary.replace(path)
