"""Wan2.2 TI2V-5B diffusion transformer on the int8 CUDA pack."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from wan22_ti2v_5b.cuda import ops
from wan22_ti2v_5b.cuda.layout import DIM, HEADS, LAYERS
from wan22_ti2v_5b.cuda.schedule import rope_tables, sinusoidal

STEMS = ("patch", "text0", "text2", "time0", "time2", "time_proj", "head")
BLOCK_MATRICES = (
    "self_q",
    "self_k",
    "self_v",
    "self_o",
    "cross_q",
    "cross_k",
    "cross_v",
    "cross_o",
    "ffn0",
    "ffn2",
)
IN_DIM = 48


class DiT:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.stems = {name: _linear(root, name) for name in STEMS}
        self.head_mod = np.load(root / "head_mod.npy").astype(np.float32)
        self.blocks = [_Block(root / "blocks" / f"{index:02d}") for index in range(LAYERS)]
        for weight, bias in self.stems.values():
            ops.pin(weight)
            ops.pin(bias)
        for block in self.blocks:
            for name in BLOCK_MATRICES:
                codes, scales, bias, _logical = getattr(block, name)
                ops.pin(codes)
                ops.pin(scales)
                ops.pin(bias)
        self.tables = rope_tables()
        self._cached_text: np.ndarray | None = None
        self._cached_context: np.ndarray | None = None
        self._cross: list[tuple[np.ndarray, np.ndarray]] | None = None

    def velocity(
        self,
        latent: np.ndarray,
        token_time: np.ndarray,
        text: np.ndarray,
        text_mask: np.ndarray,
        grid: tuple[int, int, int],
    ) -> np.ndarray:
        del text_mask
        time, height, width = grid
        tokens = self._patch(latent)
        if self._cached_text is not text:
            hidden = ops.gelu(ops.linear_f16(text, *self.stems["text0"]))
            self._cached_context = ops.linear_f16(hidden, *self.stems["text2"])
            self._cached_text = text
            self._cross = None
        temb, proj = self._times(token_time.reshape(-1))
        if self._cross is None:
            self._cross = []
            for block in self.blocks:
                key = ops.qk_norm(ops.linear_i8(self._cached_context, *block.cross_k), block.cross_norm_k)
                value = ops.linear_i8(self._cached_context, *block.cross_v)
                self._cross.append((key, value))
        for index, block in enumerate(self.blocks):
            tokens = self._block(tokens, proj, index, height, width)
        out = self._head(tokens, temb)
        return _unpatch(out, time, height, width)

    def _patch(self, latent: np.ndarray) -> np.ndarray:
        channels, frames, height, width = latent.shape
        folded = latent.reshape(channels, frames, height // 2, 2, width // 2, 2)
        folded = np.transpose(folded, (1, 2, 4, 0, 3, 5))
        rows = folded.reshape(-1, IN_DIM * 4).astype(np.float32)
        return ops.linear_f16(rows, *self.stems["patch"])

    def _times(self, token_time: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        values = np.unique(token_time.astype(np.float32))
        temb_of: dict[float, np.ndarray] = {}
        proj_of: dict[float, np.ndarray] = {}
        for value in values:
            wave = sinusoidal(float(value))[None, :]
            hidden = ops.silu(ops.linear_f16(wave, *self.stems["time0"]))
            temb = ops.linear_f16(hidden, *self.stems["time2"])[0]
            temb_of[float(value)] = temb
            proj_of[float(value)] = ops.linear_f16(ops.silu(temb)[None, :], *self.stems["time_proj"])[0]
        temb_rows = np.stack([temb_of[float(value)] for value in token_time])
        proj_rows = np.stack([proj_of[float(value)] for value in token_time])
        return temb_rows, proj_rows

    def _block(
        self,
        tokens: np.ndarray,
        proj: np.ndarray,
        index: int,
        height: int,
        width: int,
    ) -> np.ndarray:
        block = self.blocks[index]
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = np.split(
            proj + block.modulation, 6, axis=1
        )
        normed = ops.modulate(ops.layernorm(tokens), shift_msa, scale_msa)
        query = ops.qk_norm(ops.linear_i8(normed, *block.self_q), block.self_norm_q)
        key = ops.qk_norm(ops.linear_i8(normed, *block.self_k), block.self_norm_k)
        value = ops.linear_i8(normed, *block.self_v)
        query = ops.rope(query, self.tables, height, width)
        key = ops.rope(key, self.tables, height, width)
        mixed = ops.attend(query, key, value, heads=HEADS, scale=float(128**-0.5))
        tokens = ops.gate(tokens, ops.linear_i8(mixed, *block.self_o), gate_msa)
        normed = ops.layernorm(tokens, block.norm3, block.norm3_bias)
        query = ops.qk_norm(ops.linear_i8(normed, *block.cross_q), block.cross_norm_q)
        key, value = self._cross[index]
        mixed = ops.attend(query, key, value, heads=HEADS, scale=float(128**-0.5))
        tokens = ops.add(tokens, ops.linear_i8(mixed, *block.cross_o))
        normed = ops.modulate(ops.layernorm(tokens), shift_mlp, scale_mlp)
        hidden = ops.gelu(ops.linear_i8(normed, *block.ffn0))
        return ops.gate(tokens, ops.linear_i8(hidden, *block.ffn2), gate_mlp)

    def _head(self, tokens: np.ndarray, temb: np.ndarray) -> np.ndarray:
        shift = temb + self.head_mod[0]
        scale = temb + self.head_mod[1]
        normed = ops.modulate(ops.layernorm(tokens), shift, scale)
        return ops.linear_f16(normed, *self.stems["head"])


class _Block:
    def __init__(self, root: Path) -> None:
        self.modulation = np.load(root / "modulation.npy").astype(np.float32).reshape(1, -1)
        self.norm3 = np.load(root / "norm3.npy")
        self.norm3_bias = np.load(root / "norm3.bias.npy")
        self.self_norm_q = np.load(root / "self_norm_q.npy")
        self.self_norm_k = np.load(root / "self_norm_k.npy")
        self.cross_norm_q = np.load(root / "cross_norm_q.npy")
        self.cross_norm_k = np.load(root / "cross_norm_k.npy")
        for name in BLOCK_MATRICES:
            setattr(self, name, _packed(root / f"{name}.npz"))


def _linear(root: Path, name: str) -> tuple[np.ndarray, np.ndarray]:
    return np.load(root / f"{name}.npy"), np.load(root / f"{name}.bias.npy")


def _packed(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    with np.load(path) as packed:
        codes = np.array(packed["packed"])
        scales = np.array(packed["scales"])
        bias = np.array(packed["bias"])
        logical_k = int(packed["logical_k"])
    return codes, scales, bias, logical_k


def _unpatch(tokens: np.ndarray, time: int, height: int, width: int) -> np.ndarray:
    data = tokens.reshape(time, height, width, 1, 2, 2, IN_DIM)
    data = np.transpose(data, (6, 0, 3, 1, 4, 2, 5))
    return data.reshape(IN_DIM, time, height * 2, width * 2)
