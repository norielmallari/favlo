"""Write the int8 output projections. The runtime only loads this file.

The head and each attention output projection are one int8 code per weight and
one fp32 scale per row. Experts are not read.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from inkling_2_mini.cuda.disk import Tensors
from inkling_2_mini.cuda.layout import HEAD_ROWS, HIDDEN, LAYERS, Q_DIM, VOCAB

OUTPUT = "output-int8.npz"
_WEIGHT = "model-00001-of-00001.safetensors"


def quantize_rows(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Round ``matrix`` to int8. The scale is the row amax divided by 127."""
    rows, inner = matrix.shape
    codes = np.empty((rows, inner), dtype=np.int8)
    scale = np.empty(rows, dtype=np.float32)
    step = 4096
    for start in range(0, rows, step):
        stop = min(rows, start + step)
        block = np.asarray(matrix[start:stop], dtype=np.float32)
        peak = np.max(np.abs(block), axis=1)
        scale[start:stop] = np.where(peak > 0, peak / 127.0, 0).astype(np.float32)
        inv = np.divide(
            1.0,
            scale[start:stop],
            out=np.zeros(stop - start, dtype=np.float32),
            where=scale[start:stop] > 0,
        )
        codes[start:stop] = np.clip(np.rint(block * inv[:, None]), -127, 127).astype(np.int8)
    return np.ascontiguousarray(codes), np.ascontiguousarray(scale)


def write(root: Path) -> Path:
    """Quantize the head and the attention output projections into ``root``."""
    tensors = Tensors(Path(root) / _WEIGHT)
    try:
        head = tensors.f16("model.llm.unembed.weight", (VOCAB, HIDDEN))[:HEAD_ROWS]
        if head.shape[0] < HEAD_ROWS:
            padded = np.zeros((HEAD_ROWS, HIDDEN), dtype=np.float16)
            padded[: head.shape[0]] = head
            head = padded
        arrays: dict[str, np.ndarray] = {}
        arrays["unembed"], arrays["unembed_scale"] = quantize_rows(head)
        for index in range(LAYERS):
            weight = tensors.f16(f"model.llm.layers.{index}.attn.wo_ud.weight", (HIDDEN, Q_DIM))
            arrays[f"wo_{index}"], arrays[f"wo_scale_{index}"] = quantize_rows(weight)
    finally:
        tensors.close()
    path = Path(root) / OUTPUT
    np.savez(path, **arrays)
    return path


def main() -> None:
    from favlo.registry import resolve

    selection = resolve("inkling_2_mini")
    path = write(selection.path)
    print(path.name, flush=True)


if __name__ == "__main__":
    main()
