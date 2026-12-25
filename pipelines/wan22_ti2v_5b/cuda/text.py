"""umT5-XXL encoder on the int8 CUDA pack."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from wan22_ti2v_5b.cuda import ops
from wan22_ti2v_5b.cuda.layout import TEXT_LEN, UMT5_HEADS, UMT5_LAYERS
from wan22_ti2v_5b.cuda.schedule import relative_bucket

_BUCKETS = 32
_FIELDS = (
    ("q", "attn.q.weight"),
    ("k", "attn.k.weight"),
    ("v", "attn.v.weight"),
    ("o", "attn.o.weight"),
    ("gate", "ffn.gate.0.weight"),
    ("up", "ffn.fc1.weight"),
    ("down", "ffn.fc2.weight"),
)


class TextEncoder:
    def __init__(self, root: Path) -> None:
        self.root = root
        self._tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self._embed = np.load(root / "embed.npy")
        self._norm = np.load(root / "norm.npy").astype(np.float32).reshape(-1)
        buckets = _buckets(TEXT_LEN)
        self._layers = [_Layer(root, buckets, layer) for layer in range(UMT5_LAYERS)]

    def encode(self, prompt: str) -> tuple[np.ndarray, np.ndarray]:
        if not prompt.strip():
            message = "prompt is empty"
            raise ValueError(message)
        ids = self._tokenizer.encode(prompt).ids
        if len(ids) > TEXT_LEN:
            message = f"prompt is longer than {TEXT_LEN} tokens"
            raise ValueError(message)
        hidden = np.zeros((TEXT_LEN, self._embed.shape[1]), dtype=np.float32)
        if ids:
            hidden[: len(ids)] = np.asarray(self._embed[ids], dtype=np.float32)
        mask = np.zeros(TEXT_LEN, dtype=bool)
        mask[: len(ids)] = True
        for layer in self._layers:
            hidden = layer.forward(hidden, mask)
            hidden[~mask] = 0.0
        hidden = ops.rmsnorm_f32(hidden, self._norm, 1e-6)
        hidden[~mask] = 0.0
        return hidden, mask


class _Layer:
    def __init__(self, root: Path, buckets: np.ndarray, layer: int) -> None:
        stem = f"blocks.{layer}"
        self.norm1 = np.load(root / f"{stem}.norm1.npy").astype(np.float32).reshape(-1)
        self.norm2 = np.load(root / f"{stem}.norm2.npy").astype(np.float32).reshape(-1)
        self.weights = {}
        for name, suffix in _FIELDS:
            with np.load(root / f"{stem}.{suffix}.npz") as packed:
                codes = np.array(packed["packed"])
                scales = np.array(packed["scales"])
                ops.pin(codes)
                ops.pin(scales)
                self.weights[name] = (codes, scales)
        pos = np.load(root / f"{stem}.pos.npy").astype(np.float32)
        self.bias = np.transpose(pos[buckets], (2, 0, 1)).astype(np.float32)

    def forward(self, hidden: np.ndarray, mask: np.ndarray) -> np.ndarray:
        normed = ops.rmsnorm_f32(hidden, self.norm1, 1e-6)
        query = ops.linear_i8_f32(normed, *self.weights["q"], None)
        key = ops.linear_i8_f32(normed, *self.weights["k"], None)
        value = ops.linear_i8_f32(normed, *self.weights["v"], None)
        mixed = ops.attend_f32(
            query,
            key,
            value,
            heads=UMT5_HEADS,
            scale=1.0,
            bias=self.bias,
            key_mask=mask,
        )
        hidden = ops.add_f32(hidden, ops.linear_i8_f32(mixed, *self.weights["o"], None))
        hidden[~mask] = 0.0
        normed = ops.rmsnorm_f32(hidden, self.norm2, 1e-6)
        gate = ops.gelu_f32(ops.linear_i8_f32(normed, *self.weights["gate"], None))
        up = ops.linear_i8_f32(normed, *self.weights["up"], None)
        hidden = ops.add_f32(hidden, ops.linear_i8_f32(ops.mul_f32(gate, up), *self.weights["down"], None))
        return hidden


def _buckets(length: int) -> np.ndarray:
    table = np.empty((length, length), dtype=np.int32)
    for query in range(length):
        for key in range(length):
            table[query, key] = relative_bucket(query, key, buckets=_BUCKETS)
    return table
