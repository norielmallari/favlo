"""Inkling 2 Mini forward on CUDA.

BF16 planes are FP16. NVFP4 and MXFP8 experts stay packed and are multiplied
in that form. The head and the attention output projections are loaded from
the offline int8 file. Core passes reuse a slot when the same expert is still
resident. The 48 visits follow the published loop. Chat, the sampler, and the
prefix record stay on the portable path.
"""

from __future__ import annotations

import time
from collections import Counter, OrderedDict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from favlo.console import format_note, format_rate, publish_count
from favlo.host import available_bytes, device_budget
from favlo.prefix import aim_session
from inkling_2_mini.cuda.disk import Tensors
from inkling_2_mini.cuda.engine import Engine
from inkling_2_mini.cuda.layout import (
    ATTN_ROWS,
    CONTEXT_CAP,
    CONTEXT_FLOOR,
    CORE_END,
    CORE_START,
    EPS,
    EXPERTS,
    FULL_LAYERS,
    FUSED,
    HEAD_ROWS,
    HIDDEN,
    INTERMEDIATE,
    KV_DIM,
    KV_RECORD,
    LAYERS,
    LOGIT_SOFTCAP,
    OUTER_SCALE_DENOMINATOR,
    PAIR,
    Q_DIM,
    Q_L2,
    REL_DIM,
    REL_L2,
    ROW_K,
    ROW_V,
    TOP_K,
    UNPADDED_VOCAB,
    VOCAB,
    WINDOW,
)
from inkling_2_mini.cuda.prefix import VISIT_LAYERS, cache_slots, open_prefix
from inkling_2_mini.portable.closed import RequestClosed

_CONTEXTS = (65536, 32768, 16384, 8192, 4096, 2048, 1024)
_ROWS = 512
_Q_ROWS = Q_DIM + REL_DIM + Q_DIM


def piece_length(prompt: Sequence[int], applied: int, room: int, rows: int, marker: int) -> int:
    """Tokens to apply next. A user-message marker ends the piece when text still follows it."""
    stop = min(room, rows)
    if stop < 1:
        return 0
    end = min(applied + stop, len(prompt) - 1)
    for index in range(applied, end):
        if prompt[index] == marker:
            return index + 1 - applied
    return stop


def extend_past_template(
    prompt: Sequence[int], applied: int, count: int, room: int, rows: int, marker: int
) -> int:
    """Keep the first user marker in this piece so a one-turn prompt can resume past it."""
    end = applied + count
    if count < 1 or end >= len(prompt) or prompt[end - 1] != marker:
        return count
    if marker in prompt[: end - 1]:
        return count
    room_left = min(room, rows) - count
    if room_left < 1:
        return count
    return count + piece_length(prompt, end, room_left, rows, marker)


class _Tag:
    dense_tag = "fp16"


class _Experts:
    def __init__(
        self,
        rows: int,
        cols: int,
        data_off: int,
        data_stride: int,
        scale_off: int,
        scale_stride: int,
        global_scale: np.ndarray | None,
        nvfp4: bool,
    ) -> None:
        self.rows = rows
        self.cols = cols
        self.data_off = data_off
        self.data_stride = data_stride
        self.scale_off = scale_off
        self.scale_stride = scale_stride
        self.global_scale = global_scale
        self.nvfp4 = nvfp4
        self.host_data = -1
        self.host_scale = -1


class _Layer:
    index = 0
    full = False
    core = False
    nvfp4 = False
    nq = 0
    attn = 0
    wo = 0
    sink = 0
    q_scale = 0
    rel_scale = 0
    rel_table = 0
    attn_conv = 0
    mlp_conv = 0
    mlp_norm = 0
    router = 0
    router_bias = 0
    norms = 0
    k_conv = 0
    v_conv = 0
    k_proj = 0
    v_proj = 0
    ctl_down = 0
    ctl_fg = 0
    attn_query = 0
    mlp_query = 0
    w13: _Experts
    w2: _Experts


class CudaRuntime:
    """One open checkpoint. ``generate`` prefills, then decodes."""

    def __init__(
        self,
        path: Path,
        *,
        kv_cache: str = "half",
        console: Any = None,
        resident_percent: float | None = None,
        max_memory: str | int | None = None,
        owner: str | None = None,
    ) -> None:
        del resident_percent, max_memory
        self.root = Path(path)
        self.console = console
        self.kv_cache = "int8"
        self.weights = _Tag()
        self.owner = owner or f"inkling_2_mini:{id(self)}"
        self._ptrs: list[int] = []
        self._held: list[np.ndarray] = []
        self._stop = None
        self._request_id = 0
        self._cached_tokens = 0
        self._output_ids: list[int] = []
        self._hit_limit = False
        self._ids: list[int] = []
        self._filled = 0
        self._prefix_budget: int | None = None
        self._prefix_scratch: str | None = None
        self._vision_plan = None
        self.prefix = None
        self.engine = Engine()
        self.tensors: Tensors | None = None
        self.embed_host: np.ndarray | None = None
        self.context = CONTEXT_FLOOR
        self.rows = _ROWS
        self._rng = np.random.default_rng(0x1234567)
        self._user_marker_id: int | None = None
        self._live: dict[tuple[int, int], OrderedDict[tuple[int, str, int], tuple[int, int]]] = {}
        self._free: dict[tuple[int, int], list[tuple[int, int]]] = {}
        self._cache_budget = 0
        self._slot_count = 0
        self._hits = 0
        self._misses = 0
        self._atlas: np.ndarray | None = None
        weight = self.root / "model-00001-of-00001.safetensors"
        if not weight.is_file():
            message = "Inkling checkpoint is not in the models folder"
            raise FileNotFoundError(message)
        try:
            self.tensors = Tensors(weight)
            self._load(self.tensors)
            self._choose_context()
            self._allocate()
            self.reset()
            self.prefix = open_prefix(self)
        except Exception:
            self.close()
            raise
        kind = "resident" if self._atlas is not None else "streamed"
        self._status(
            f"loaded Inkling-2-Mini kv int8 context {self.context} rows {self.rows} "
            f"cuda int8 kv experts {kind} slots {self._slot_count} "
            f"{getattr(self, '_atlas_note', '')}"
        )

    def close(self) -> None:
        prefix = getattr(self, "prefix", None)
        if prefix is not None:
            self.prefix = None
            try:
                prefix.flush()
            except OSError:
                pass
        engine = getattr(self, "engine", None)
        for ptr in list(getattr(self, "_ptrs", ())):
            if engine is not None:
                engine.free(ptr)
        self._ptrs = []
        self._live = {}
        self._free = {}
        tensors = getattr(self, "tensors", None)
        if tensors is not None:
            tensors.close()
            self.tensors = None
        self.embed_host = None
        self._atlas = None

    def reset(self) -> None:
        self._ids = []
        self._filled = 0
        if self.prefix is not None:
            self.prefix.tokens = []
            self.prefix.dirty = False
        state = getattr(self, "state", None)
        if state:
            self.engine.zero(state, self.state_bytes)
            self._sync("reset")

    # ------------------------------------------------------------------
    # Device memory

    def _alloc(self, nbytes: int) -> int:
        ptr = self.engine.alloc(nbytes)
        self._ptrs.append(ptr)
        return ptr

    def _h2d(self, ptr: int, array: np.ndarray) -> None:
        """Queue a copy. The array stays alive until the next sync."""
        blob = np.ascontiguousarray(array)
        self._held.append(blob)
        self.engine.h2d(ptr, blob)

    def _h2d_bytes(self, ptr: int, blob: bytes) -> None:
        if not blob:
            return
        self._h2d(ptr, np.frombuffer(blob, dtype=np.uint8))

    def _d2h_bytes(self, ptr: int, nbytes: int) -> bytes:
        if nbytes <= 0:
            return b""
        array = np.empty(nbytes, dtype=np.uint8)
        self.engine.d2h(ptr, array)
        self._held.clear()
        return array.tobytes()

    def _upload(self, array: np.ndarray) -> int:
        blob = np.ascontiguousarray(array)
        ptr = self._alloc(blob.nbytes)
        self.engine.h2d(ptr, blob)
        self.engine.sync()
        return ptr

    def _launch(self, name: str, code: int) -> None:
        if code != 0:
            message = f"{name} failed ({code})"
            raise RuntimeError(message)

    def _sync(self, where: str) -> None:
        code = self.engine.lib.engine_sync()
        self._held.clear()
        if code != 0:
            message = f"{where} failed ({code})"
            raise RuntimeError(message)

    def _d2h(self, ptr: int, array: np.ndarray) -> None:
        self.engine.d2h(ptr, array)
        self._held.clear()

    # ------------------------------------------------------------------
    # Checkpoint

    def _load(self, tensors: Tensors) -> None:
        embed = tensors.f16("model.llm.embed.weight", (VOCAB, HIDDEN))
        self.embed_host = np.ascontiguousarray(embed)
        self.embed_norm = self._upload(self._f32(tensors, "model.llm.embed_norm.weight", (HIDDEN,)))
        self.final_norm = self._upload(self._f32(tensors, "model.llm.norm.weight", (HIDDEN,)))
        self._output = self._open_output()
        self.unembed = self._upload(self._output["unembed"])
        self.unembed_scale = self._upload(self._output["unembed_scale"])
        self.output_query = self._upload(
            self._f32(tensors, "model.llm.attn_res.output_query", (HIDDEN,)).reshape(1, HIDDEN)
        )
        cross_q = self._f32(tensors, "model.llm.middle_cycle_cross_pass_queries", (24, HIDDEN))
        cross_kv = self._f32(tensors, "model.llm.middle_cycle_cross_pass_kv_queries", (24, HIDDEN))
        self.cross = self._upload(np.concatenate([cross_q, cross_kv], axis=0))
        table = [0, 1, 2]
        for index in range(12):
            table.extend((2 * index, 24 + 2 * index, 25 + 2 * index, 2 * index + 1))
        self.rows_table = self._upload(np.asarray(table, dtype=np.uint32))
        self.layers = [self._layer(tensors, index) for index in range(LAYERS)]
        self._output.close()
        self._output = None
        self._stage_host(tensors)

    def _layer(self, tensors: Tensors, index: int) -> _Layer:
        layer = _Layer()
        layer.index = index
        layer.full = index in FULL_LAYERS
        layer.core = CORE_START <= index < CORE_END
        layer.nvfp4 = index < 20
        stem = f"model.llm.layers.{index}"
        attn = f"{stem}.attn"
        parts = [
            tensors.f16(f"{attn}.wq_du.weight", (Q_DIM, HIDDEN)),
            tensors.f16(f"{attn}.wr_du.weight", (REL_DIM, HIDDEN)),
            tensors.f16(f"{attn}.gate_attn.weight", (Q_DIM, HIDDEN)),
            tensors.f16(f"{attn}.wk_dv.weight", (KV_DIM, HIDDEN)),
            tensors.f16(f"{attn}.wv_dv.weight", (KV_DIM, HIDDEN)),
        ]
        layer.attn = self._upload(np.concatenate(parts, axis=0))
        layer.wo = self._upload(self._output[f"wo_{index}"])
        layer.wo_scale = self._upload(self._output[f"wo_scale_{index}"])
        layer.sink = self._upload(tensors.f16(f"{attn}.attn_sink_proj.weight", (24, HIDDEN)))
        layer.q_scale = self._upload(self._f32(tensors, f"{attn}.q_l2_clip.scale", (24, 128)))
        layer.rel_scale = self._upload(self._f32(tensors, f"{attn}.rel_l2_clip.scale", (24, 16)))
        layer.rel_table = self._upload(self._f32(tensors, f"{attn}.rel_logits_proj.proj", (16, 1024)))
        layer.attn_conv = self._upload(self._conv(tensors, f"{stem}.attn_sconv.weight", HIDDEN))
        layer.mlp_conv = self._upload(self._conv(tensors, f"{stem}.mlp_sconv.weight", HIDDEN))
        layer.mlp_norm = self._upload(self._f32(tensors, f"{stem}.mlp_norm.weight", (HIDDEN,)))
        layer.router = self._upload(tensors.f16(f"{stem}.mlp.gate.weight", (EXPERTS, HIDDEN)))
        layer.router_bias = self._upload(self._f32(tensors, f"{stem}.mlp.gate.bias", (EXPERTS,)))
        if layer.full:
            norms = np.stack(
                [
                    self._f32(tensors, f"{stem}.q_input_norm.weight", (HIDDEN,)),
                    self._f32(tensors, f"{stem}.k_input_norm.weight", (HIDDEN,)),
                    self._f32(tensors, f"{stem}.v_input_norm.weight", (HIDDEN,)),
                ]
            )
            layer.norms = self._upload(norms)
            layer.k_conv = self._upload(self._f32(tensors, f"{attn}.k_sconv.static_w", (4, KV_DIM)))
            layer.v_conv = self._upload(self._f32(tensors, f"{attn}.v_sconv.static_w", (4, KV_DIM)))
            layer.k_proj = self._upload(tensors.f16(f"{attn}.k_sconv.weight_proj", (32, HIDDEN)))
            layer.v_proj = self._upload(tensors.f16(f"{attn}.v_sconv.weight_proj", (32, HIDDEN)))
        else:
            layer.norms = self._upload(self._f32(tensors, f"{stem}.attn_norm.weight", (HIDDEN,)))
            layer.k_conv = self._upload(self._conv(tensors, f"{attn}.k_sconv.weight", KV_DIM))
            layer.v_conv = self._upload(self._conv(tensors, f"{attn}.v_sconv.weight", KV_DIM))
        layer.w13 = self._experts(tensors, index, "w13", FUSED, HIDDEN, layer.nvfp4)
        layer.w2 = self._experts(tensors, index, "w2", HIDDEN, INTERMEDIATE, layer.nvfp4)
        if layer.core:
            layer.ctl_down, layer.ctl_fg = self._controllers(tensors, index)
        if index == 0:
            layer.attn_query = 0
            layer.nq = 0
        else:
            layer.attn_query, layer.nq = self._query(tensors, f"model.llm.attn_res.attn_queries.{index - 1}")
        layer.mlp_query, _count = self._query(tensors, f"model.llm.attn_res.mlp_queries.{index}")
        return layer

    def _f32(self, tensors: Tensors, name: str, shape: tuple[int, ...]) -> np.ndarray:
        info = tensors.header[name]
        dtype = str(info["dtype"])
        if dtype == "F32":
            return tensors.f32(name, shape)
        return np.ascontiguousarray(tensors.f16(name, shape).astype(np.float32))

    def _conv(self, tensors: Tensors, name: str, channels: int) -> np.ndarray:
        array = self._f32(tensors, name, (channels, 1, 4))
        return np.ascontiguousarray(array.reshape(channels, 4))

    def _query(self, tensors: Tensors, name: str) -> tuple[int, int]:
        info = tensors.header[name]
        shape = tuple(int(item) for item in info["shape"])
        array = self._f32(tensors, name, shape).reshape(-1, HIDDEN)
        return self._upload(array), int(array.shape[0])

    def _controllers(self, tensors: Tensors, layer: int) -> tuple[int, int]:
        downs = []
        fgs = []
        for name in ("attn", "k", "v", "mlp"):
            stem = f"model.llm.layers.{layer}.controllers.{name}"
            downs.append(tensors.f16(f"{stem}.down_weight", (64, PAIR)))
            forget = tensors.f16(f"{stem}.forget_weight", (HIDDEN, 64))
            gain = tensors.f16(f"{stem}.gain_weight", (HIDDEN, 64))
            fgs.append(np.concatenate([forget, gain], axis=0))
        return self._upload(np.stack(downs)), self._upload(np.stack(fgs))

    def _experts(
        self, tensors: Tensors, layer: int, kind: str, rows: int, cols: int, nvfp4: bool
    ) -> _Experts:
        stem = f"model.llm.layers.{layer}.mlp.experts.{kind}"
        packed_cols = cols // 2 if nvfp4 else cols
        scale_cols = cols // 16 if nvfp4 else cols // 32
        data_off, data_n, _info = tensors.span(f"{stem}_weight")
        scale_off, scale_n, _scale = tensors.span(f"{stem}_weight_scale")
        data_stride = rows * packed_cols
        scale_stride = rows * scale_cols
        if data_n != EXPERTS * data_stride or scale_n != EXPERTS * scale_stride:
            message = f"{stem} packed shape does not match the config"
            raise ValueError(message)
        global_scale = None
        if nvfp4:
            amax = self._f32(tensors, f"{stem}_weight_amax", (EXPERTS,))
            denom = self._f32(tensors, f"{stem}_weight_outer_scale_denominator", (1,))
            if float(denom[0]) != OUTER_SCALE_DENOMINATOR:
                message = f"{stem} outer scale denominator is not {OUTER_SCALE_DENOMINATOR}"
                raise ValueError(message)
            global_scale = (amax / denom[0]).astype(np.float32)
        return _Experts(rows, cols, data_off, data_stride, scale_off, scale_stride, global_scale, nvfp4)

    def _stage_host(self, tensors: Tensors) -> None:
        """Keep every packed expert in host RAM when the machine has room for it."""
        packs = [pack for layer in self.layers for pack in (layer.w13, layer.w2)]
        total = sum(EXPERTS * (pack.data_stride + pack.scale_stride) for pack in packs)
        avail = available_bytes()
        self._atlas_note = f"need {total} avail {avail}"
        if avail < total + (2 << 30):
            return
        try:
            atlas = np.empty(total, dtype=np.uint8)
        except MemoryError:
            return
        cursor = 0
        for pack in packs:
            data_n = EXPERTS * pack.data_stride
            scale_n = EXPERTS * pack.scale_stride
            atlas[cursor : cursor + data_n] = np.frombuffer(
                tensors.read_at(pack.data_off, data_n), dtype=np.uint8
            )
            pack.host_data = cursor
            cursor += data_n
            atlas[cursor : cursor + scale_n] = np.frombuffer(
                tensors.read_at(pack.scale_off, scale_n), dtype=np.uint8
            )
            pack.host_scale = cursor
            cursor += scale_n
        self._atlas = atlas

    def _choose_context(self) -> None:
        free = max(0, (device_budget() or 0) - (512 << 20))
        rows = _ROWS
        for ctx in _CONTEXTS:
            if ctx > CONTEXT_CAP or ctx < CONTEXT_FLOOR:
                continue
            if self._kv_bytes(ctx) <= free:
                self.context = ctx
                self.rows = min(rows, ctx)
                return
        message = "Inkling does not fit"
        raise MemoryError(message)

    def _kv_bytes(self, ctx: int) -> int:
        total = 0
        for layer in VISIT_LAYERS:
            total += cache_slots(layer, ctx) * KV_RECORD * 2
        return total

    def _allocate(self) -> None:
        rows = self.rows
        plane = rows * HIDDEN * 4

        def hidden(count: int = 1) -> int:
            return self._alloc(count * plane)

        self.embed = hidden()
        self.prelude = hidden()
        self.pairs = [(hidden(), hidden()), (hidden(), hidden())]
        self.coda = hidden()
        self.final = hidden()
        self.scratch = hidden()
        self.stream3 = hidden(3)
        self.msg4 = hidden(4)
        self.msg48 = self._alloc(48 * HIDDEN * 4)
        self.merged3 = hidden(3)
        self.qkv = hidden(3)
        self.mlp_mix = hidden()
        self.mlp_ctl = hidden()
        self.moe_norm = hidden()
        self.moe_out = hidden()
        self.wo = hidden()
        self.attn_out = self._alloc(rows * Q_DIM * 4)
        self.proj = self._alloc(rows * ATTN_ROWS * 4)
        self.half = self._alloc(rows * ATTN_ROWS * 2)
        self.fgout = self._alloc(rows * PAIR * 4)
        self.sink = self._alloc(rows * 24 * 4)
        self.k_taps = self._alloc(rows * 32 * 4)
        self.v_taps = self._alloc(rows * 32 * 4)
        self.router_logits = self._alloc(rows * EXPERTS * 4)
        self.route_ids = self._alloc(rows * TOP_K * 4)
        self.route_w = self._alloc(rows * TOP_K * 4)
        self.gather_idx = self._alloc(rows * 4)
        self.gather_w = self._alloc(rows * 4)
        self.expert_out = self._alloc(rows * FUSED * 4)
        self.gated = self._alloc(rows * INTERMEDIATE * 4)
        self.h64 = self._alloc(rows * 64 * 4)
        self.h64_half = self._alloc(rows * 64 * 2)
        self.logits = self._alloc(HEAD_ROWS * 4)
        self.expert_w = self._alloc(FUSED * HIDDEN * 2)
        self.expert_batch = self._alloc(TOP_K * FUSED * HIDDEN * 2)
        self.token_repeat = self._alloc(TOP_K * HIDDEN * 4)
        self.packed = self._alloc(FUSED * HIDDEN)
        self.scale_buf = self._alloc(FUSED * (HIDDEN // 16))
        self.codes = self._alloc(rows * Q_DIM)
        self.ascales = self._alloc(rows * (Q_DIM // 32) * 4)
        self.expert_act = self._alloc(rows * HIDDEN * 4)
        part = 3 * HIDDEN + 3 * KV_DIM + 3 * KV_DIM + 3 * HIDDEN
        self.state_stride = part * 4
        self.state_bytes = 48 * self.state_stride
        self.state = self._alloc(self.state_bytes)
        self.k_cache = []
        self.v_cache = []
        for layer in VISIT_LAYERS:
            nbytes = cache_slots(layer, self.context) * KV_RECORD
            self.k_cache.append(self._alloc(nbytes))
            self.v_cache.append(self._alloc(nbytes))
        free = device_budget() or 0
        self._cache_budget = max(0, free - (128 << 20))
        self._build_slots()

    # ------------------------------------------------------------------
    # Math

    def _at(self, ptr: int, band: int) -> int:
        return ptr + band * self.rows * HIDDEN * 4

    def _zero_f(self, ptr: int, count: int) -> None:
        if count > 0:
            self.engine.zero(ptr, count * 4)

    def _linear(self, source: int, weight: int, dest: int, tokens: int, n: int, k: int, ldc: int) -> None:
        self._launch("cast", self.engine.lib.engine_cast_f16(source, self.half, tokens, k))
        self.engine.gemm32(self.half, weight, dest, tokens, n, k, ldc)

    def _rmsnorm(
        self,
        source: int,
        gamma: int,
        dest: int,
        tokens: int,
        *,
        bands: int = 1,
        src_ys: int = 0,
        dst_ys: int = 0,
        gamma_ys: int = 0,
    ) -> None:
        self._launch(
            "rmsnorm",
            self.engine.lib.engine_rmsnorm_f32(
                source, gamma, dest, tokens, bands, HIDDEN, src_ys, dst_ys, gamma_ys, EPS
            ),
        )

    def _mix(
        self,
        query: int,
        sources: list[int],
        dest: int,
        tokens: int,
        nq: int = 1,
        *,
        row: int = 0,
        dst_ys: int | None = None,
        gamma: int = 0,
        copies: int = 0,
        gamma_ys: int = 0,
    ) -> None:
        slots = list(sources[:6])
        while len(slots) < 6:
            slots.append(sources[0])
        stride = self.rows * HIDDEN if dst_ys is None else dst_ys
        use_gamma = gamma if gamma else dest
        use_copies = copies if gamma else 0
        self._launch(
            "mix",
            self.engine.lib.engine_mix(
                query,
                *slots,
                dest,
                self.rows_table + row * 4,
                use_gamma,
                tokens,
                nq,
                HIDDEN,
                len(sources),
                EPS,
                HIDDEN**-0.5,
                stride,
                use_copies,
                gamma_ys,
            ),
        )

    def _messages(self, layer_id: int, prev: tuple[int, int], tokens: int) -> tuple[Any, int]:
        index = layer_id - CORE_START
        if tokens == 1:
            if index == 0:
                self._mix(self.cross, [prev[0], prev[1]], self.msg48, 1, 48, row=3, dst_ys=HIDDEN)
            return (self.msg48, index * 4 * HIDDEN * 4), HIDDEN
        self._mix(self.cross, [prev[0], prev[1]], self.msg4, tokens, 4, row=3 + 4 * index)
        return self.msg4, self.rows * HIDDEN

    def _control(
        self,
        layer: _Layer,
        gate0: int,
        count: int,
        stream: int,
        s_ys: int,
        messages: tuple[Any, int],
        dest: int,
        tokens: int,
    ) -> None:
        base, m_ys = messages
        if isinstance(base, tuple):
            mptr, moff = base
        else:
            mptr, moff = base, 0
        ys = self.rows * HIDDEN
        for local in range(count):
            gate = gate0 + local
            stream_at = stream + local * s_ys * 4
            message_at = mptr + moff + (gate0 + local) * m_ys * 4
            dest_at = dest + local * ys * 4
            self._launch(
                "pair",
                self.engine.lib.engine_pair(stream_at, message_at, self.half, tokens, tokens, HIDDEN, EPS),
            )
            down = layer.ctl_down + gate * 64 * PAIR * 2
            self.engine.gemm32(self.half, down, self.h64, tokens, 64, PAIR, 64)
            self._launch("cast", self.engine.lib.engine_cast_f16(self.h64, self.h64_half, tokens, 64))
            fg = layer.ctl_fg + gate * PAIR * 64 * 2
            self.engine.gemm32(self.h64_half, fg, self.fgout, tokens, PAIR, 64, PAIR)
            self._launch(
                "blend",
                self.engine.lib.engine_blend(
                    stream_at, message_at, self.fgout, dest_at, tokens * HIDDEN, HIDDEN
                ),
            )

    def _state(self, visit: int, slot: int) -> int:
        return self.state + visit * self.state_stride + slot

    def _attention(self, layer: _Layer, visit: int, distinct: bool, pos0: int, tokens: int, dest: int) -> None:
        q = self.qkv
        k = self._at(self.qkv, 1) if distinct else q
        v = self._at(self.qkv, 2) if distinct else q
        if distinct:
            self._linear(q, layer.attn, self.proj, tokens, _Q_ROWS, HIDDEN, ATTN_ROWS)
            self._linear(k, layer.attn + ROW_K * HIDDEN * 2, self.proj + ROW_K * 4, tokens, KV_DIM, HIDDEN, ATTN_ROWS)
            self._linear(v, layer.attn + ROW_V * HIDDEN * 2, self.proj + ROW_V * 4, tokens, KV_DIM, HIDDEN, ATTN_ROWS)
        else:
            self._linear(q, layer.attn, self.proj, tokens, ATTN_ROWS, HIDDEN, ATTN_ROWS)
        self._linear(q, layer.sink, self.sink, tokens, 24, HIDDEN, 24)
        if layer.full:
            self._linear(k, layer.k_proj, self.k_taps, tokens, 32, HIDDEN, 32)
            self._linear(v, layer.v_proj, self.v_taps, tokens, 32, HIDDEN, 32)
        attn_state = self._state(visit, 0)
        k_state = self._state(visit, 3 * HIDDEN * 4)
        v_state = self._state(visit, 3 * HIDDEN * 4 + 3 * KV_DIM * 4)
        slots = 0 if layer.full else cache_slots(layer.index, self.context)
        mask = 0 if slots == 0 else slots - 1
        self._launch(
            "attn_prep",
            self.engine.lib.engine_attn_prep(
                self.proj,
                self.proj + ROW_K * 4,
                self.proj + ROW_V * 4,
                layer.q_scale,
                layer.rel_scale,
                layer.k_conv,
                layer.v_conv,
                self.k_taps,
                self.v_taps,
                k_state,
                v_state,
                self.k_cache[visit],
                self.v_cache[visit],
                tokens,
                pos0,
                1 if layer.full else 0,
                mask,
                EPS,
                Q_L2,
                REL_L2,
            ),
        )
        window = 0 if layer.full else WINDOW
        self._launch(
            "attend",
            self.engine.lib.engine_attend(
                self.proj,
                self.k_cache[visit],
                self.v_cache[visit],
                layer.rel_table,
                self.sink,
                self.attn_out,
                tokens,
                pos0,
                window,
                mask,
            ),
        )
        if tokens > 1:
            self._launch(
                "conv_tail",
                self.engine.lib.engine_conv_tail(self.proj + ROW_K * 4, k_state, tokens, KV_DIM, ATTN_ROWS),
            )
            self._launch(
                "conv_tail",
                self.engine.lib.engine_conv_tail(self.proj + ROW_V * 4, v_state, tokens, KV_DIM, ATTN_ROWS),
            )
        self._proj_i8(self.attn_out, layer.wo, layer.wo_scale, self.wo, tokens, HIDDEN, Q_DIM)
        self._conv_add(self.wo, layer.attn_conv, attn_state, dest, tokens)

    def _conv_add(self, source: int, weight: int, state: int, dest: int, tokens: int) -> None:
        self._launch(
            "conv_add",
            self.engine.lib.engine_conv_add(source, weight, state, dest, tokens, HIDDEN),
        )
        if tokens > 1:
            self._launch(
                "conv_tail",
                self.engine.lib.engine_conv_tail(source, state, tokens, HIDDEN, HIDDEN),
            )

    def _moe(self, layer: _Layer, visit: int, tokens: int, dest: int) -> None:
        if tokens == 1:
            self._moe_one(layer, visit, dest)
            return
        self._linear(self.moe_norm, layer.router, self.router_logits, tokens, EXPERTS, HIDDEN, EXPERTS)
        self._launch(
            "route",
            self.engine.lib.engine_route(
                self.router_logits, layer.router_bias, self.route_ids, self.route_w, tokens
            ),
        )
        ids = np.empty((tokens, TOP_K), dtype=np.uint32)
        weights = np.empty((tokens, TOP_K), dtype=np.float32)
        self._d2h(self.route_ids, ids)
        self._d2h(self.route_w, weights)
        self._zero_f(self.moe_out, tokens * HIDDEN)
        buckets: list[list[tuple[int, float]]] = [[] for _ in range(EXPERTS)]
        for token in range(tokens):
            for lane in range(TOP_K):
                buckets[int(ids[token, lane])].append((token, float(weights[token, lane])))
        for expert, hits in enumerate(buckets):
            if hits:
                self._expert(layer, expert, hits)
        mlp_state = self._state(visit, 3 * HIDDEN * 4 + 6 * KV_DIM * 4)
        self._conv_add(self.moe_out, layer.mlp_conv, mlp_state, dest, tokens)

    def _expert(self, layer: _Layer, expert: int, hits: list[tuple[int, float]]) -> None:
        n = len(hits)
        index = np.asarray([token for token, _weight in hits], dtype=np.int32)
        scale = np.asarray([weight for _token, weight in hits], dtype=np.float32)
        self._h2d(self.gather_idx, index)
        self._h2d(self.gather_w, scale)
        self._launch(
            "gather",
            self.engine.lib.engine_gather(self.moe_norm, self.gather_idx, self.expert_act, n, HIDDEN),
        )
        data, scales = self._resident(layer, "w13", expert, layer.w13)
        self._packed(layer.w13, expert, data, scales, self.expert_act, self.expert_out, n)
        self._launch("swiglu", self.engine.lib.engine_swiglu(self.expert_out, self.gated, n, INTERMEDIATE))
        data, scales = self._resident(layer, "w2", expert, layer.w2)
        self._packed(layer.w2, expert, data, scales, self.gated, self.expert_out, n)
        self._launch(
            "scatter",
            self.engine.lib.engine_scatter(
                self.moe_out, self.expert_out, self.gather_idx, self.gather_w, n, HIDDEN
            ),
        )

    def _moe_one(self, layer: _Layer, visit: int, dest: int) -> None:
        """One token. The eight experts share two batched multiplies."""
        self._linear(self.moe_norm, layer.router, self.router_logits, 1, EXPERTS, HIDDEN, EXPERTS)
        self._launch(
            "route",
            self.engine.lib.engine_route(
                self.router_logits, layer.router_bias, self.route_ids, self.route_w, 1
            ),
        )
        ids = np.empty(TOP_K, dtype=np.uint32)
        weights = np.empty(TOP_K, dtype=np.float32)
        self._d2h(self.route_ids, ids)
        self._d2h(self.route_w, weights)
        self._zero_f(self.moe_out, HIDDEN)
        for lane, expert in enumerate(int(item) for item in ids):
            data, scales = self._resident(layer, "w13", expert, layer.w13)
            self._packed(
                layer.w13, expert, data, scales, self.moe_norm, self.expert_out + lane * FUSED * 4, 1
            )
        self._launch("swiglu", self.engine.lib.engine_swiglu(self.expert_out, self.gated, TOP_K, INTERMEDIATE))
        for lane, expert in enumerate(int(item) for item in ids):
            data, scales = self._resident(layer, "w2", expert, layer.w2)
            self._packed(
                layer.w2,
                expert,
                data,
                scales,
                self.gated + lane * INTERMEDIATE * 4,
                self.expert_out + lane * HIDDEN * 4,
                1,
            )
        self._h2d(self.gather_idx, np.zeros(TOP_K, dtype=np.int32))
        self._h2d(self.gather_w, weights)
        self._launch(
            "scatter",
            self.engine.lib.engine_scatter(
                self.moe_out, self.expert_out, self.gather_idx, self.gather_w, TOP_K, HIDDEN
            ),
        )
        mlp_state = self._state(visit, 3 * HIDDEN * 4 + 6 * KV_DIM * 4)
        self._conv_add(self.moe_out, layer.mlp_conv, mlp_state, dest, 1)

    def _open_output(self) -> np.lib.npyio.NpzFile:
        path = self.root / "output-int8.npz"
        if not path.is_file():
            message = "output int8 planes are missing; run the quantize step"
            raise FileNotFoundError(message)
        return np.load(path)

    def _packed(
        self,
        pack: _Experts,
        expert: int,
        data: int,
        scales: int,
        act: int,
        dest: int,
        tokens: int,
    ) -> None:
        if pack.nvfp4:
            self.engine.gemm_nvfp4(
                data, scales, float(pack.global_scale[expert]), act, dest, tokens, pack.rows, pack.cols
            )
            return
        self.engine.gemm_mxfp8(data, scales, act, dest, tokens, pack.rows, pack.cols)

    def _proj_i8(
        self, source: int, weight: int, scale: int, dest: int, tokens: int, rows: int, inner: int
    ) -> None:
        self.engine.quant_f32(source, self.codes, self.ascales, tokens, inner)
        self.engine.gemv_i8(weight, scale, self.codes, self.ascales, dest, tokens, rows, inner)

    def _build_slots(self) -> None:
        """Reserve expert slots once. A later miss copies into one and does not allocate."""
        demand: dict[tuple[int, int], int] = {}
        for layer in self.layers:
            for pack in (layer.w13, layer.w2):
                shape = (pack.data_stride, pack.scale_stride)
                demand[shape] = demand.get(shape, 0) + TOP_K
        self._live = {shape: OrderedDict() for shape in demand}
        self._free = {shape: [] for shape in demand}
        budget = self._cache_budget
        while demand and budget > 0:
            shape = min(demand, key=lambda item: (len(self._free[item]) / demand[item], item))
            nbytes = shape[0] + shape[1]
            if nbytes > budget:
                fit = [item for item in demand if item[0] + item[1] <= budget]
                if not fit:
                    break
                shape = min(fit, key=lambda item: (len(self._free[item]) / demand[item], item))
                nbytes = shape[0] + shape[1]
            try:
                slot = (self._alloc(shape[0]), self._alloc(shape[1]))
            except MemoryError:
                break
            self._free[shape].append(slot)
            budget -= nbytes
        self._slot_count = sum(len(slots) for slots in self._free.values())

    def _resident(self, layer: _Layer, kind: str, expert: int, pack: _Experts) -> tuple[int, int]:
        shape = (pack.data_stride, pack.scale_stride)
        key = (layer.index, kind, int(expert))
        live = self._live.get(shape)
        if live is None:
            self._misses += 1
            self._stage_scratch(pack, expert)
            return self.packed, self.scale_buf
        found = live.get(key)
        if found is not None:
            self._hits += 1
            live.move_to_end(key)
            return found
        self._misses += 1
        free = self._free[shape]
        if free:
            slot = free.pop()
        elif live:
            _old, slot = live.popitem(last=False)
        else:
            self._stage_scratch(pack, expert)
            return self.packed, self.scale_buf
        self._stage_slot(pack, expert, slot)
        live[key] = slot
        return slot

    def _stage_slot(self, pack: _Experts, expert: int, slot: tuple[int, int]) -> None:
        data, scales = self._expert_host(pack, expert)
        self._h2d(slot[0], data)
        self._h2d(slot[1], scales)

    def _stage_scratch(self, pack: _Experts, expert: int) -> None:
        data, scales = self._expert_host(pack, expert)
        self._h2d(self.packed, data)
        self._h2d(self.scale_buf, scales)

    def _expert_host(self, pack: _Experts, expert: int) -> tuple[np.ndarray, np.ndarray]:
        atlas = self._atlas
        if atlas is not None and pack.host_data >= 0:
            data_at = pack.host_data + expert * pack.data_stride
            scale_at = pack.host_scale + expert * pack.scale_stride
            return (
                atlas[data_at : data_at + pack.data_stride],
                atlas[scale_at : scale_at + pack.scale_stride],
            )
        tensors = self.tensors
        if tensors is None:
            message = "checkpoint is closed"
            raise RuntimeError(message)
        data = np.frombuffer(
            tensors.read_at(pack.data_off + expert * pack.data_stride, pack.data_stride),
            dtype=np.uint8,
        ).copy()
        scales = np.frombuffer(
            tensors.read_at(pack.scale_off + expert * pack.scale_stride, pack.scale_stride),
            dtype=np.uint8,
        ).copy()
        return data, scales

    def _block(
        self,
        layers: range,
        completed: list[int],
        prev: tuple[int, int] | None,
        pos0: int,
        tokens: int,
        dest: int,
        visit0: int,
    ) -> None:
        self._zero_f(dest, tokens * HIDDEN)
        sources = [*completed, dest]
        ys = self.rows * HIDDEN
        for offset, layer_id in enumerate(layers):
            layer = self.layers[layer_id]
            visit = visit0 + offset
            messaged = prev is not None and layer.core
            messages = self._messages(layer_id, prev, tokens) if messaged and prev is not None else None
            nq = layer.nq
            gamma_ys = HIDDEN if layer.full else 0
            distinct = layer.full or nq == 3 or messaged
            if nq == 0:
                self._rmsnorm(completed[0], layer.norms, self.qkv, tokens)
            elif messaged and messages is not None:
                self._mix(layer.attn_query, sources, self.stream3, tokens, nq)
                self._control(
                    layer, 0, 3, self.stream3, ys if nq == 3 else 0, messages, self.merged3, tokens
                )
                self._rmsnorm(
                    self.merged3,
                    layer.norms,
                    self.qkv,
                    tokens,
                    bands=3,
                    src_ys=ys,
                    dst_ys=ys,
                    gamma_ys=gamma_ys,
                )
            else:
                copies = 3 if layer.full and nq == 1 else 1
                self._mix(
                    layer.attn_query,
                    sources,
                    self.qkv,
                    tokens,
                    nq,
                    gamma=layer.norms,
                    copies=copies,
                    gamma_ys=gamma_ys,
                )
            self._attention(layer, visit, distinct, pos0, tokens, dest)
            if messaged and messages is not None:
                self._mix(layer.mlp_query, sources, self.mlp_mix, tokens)
                self._control(layer, 3, 1, self.mlp_mix, 0, messages, self.mlp_ctl, tokens)
                self._rmsnorm(self.mlp_ctl, layer.mlp_norm, self.moe_norm, tokens)
            else:
                self._mix(
                    layer.mlp_query, sources, self.moe_norm, tokens, gamma=layer.mlp_norm, copies=1
                )
            self._moe(layer, visit, tokens, dest)

    def _run(self, token_ids: Sequence[int], pos0: int) -> None:
        tokens = len(token_ids)
        if tokens < 1:
            return
        host = self.embed_host
        if host is None:
            message = "the embedding is not loaded"
            raise RuntimeError(message)
        ids = np.asarray(token_ids, dtype=np.int64)
        gathered = host[ids].astype(np.float32)
        self._h2d(self.scratch, gathered)
        self._rmsnorm(self.scratch, self.embed_norm, self.embed, tokens)
        self._block(range(0, 6), [self.embed], None, pos0, tokens, self.prelude, 0)
        prev: tuple[int, int] | None = None
        for pass_id in range(3):
            core_a, core_b = self.pairs[pass_id % 2]
            self._block(
                range(6, 12),
                [self.embed, self.prelude],
                prev,
                pos0,
                tokens,
                core_a,
                6 + pass_id * 12,
            )
            self._block(
                range(12, 18),
                [self.embed, self.prelude, core_a],
                prev,
                pos0,
                tokens,
                core_b,
                12 + pass_id * 12,
            )
            prev = (core_a, core_b)
        if prev is None:
            message = "the core loop did not run"
            raise RuntimeError(message)
        self._block(
            range(18, 24),
            [self.embed, self.prelude, prev[0], prev[1]],
            None,
            pos0,
            tokens,
            self.coda,
            42,
        )
        self._mix(
            self.output_query,
            [self.embed, self.prelude, prev[0], prev[1], self.coda],
            self.final,
            tokens,
            gamma=self.final_norm,
            copies=1,
        )

    def _head(self, index: int) -> None:
        row = self.final + index * HIDDEN * 4
        self._proj_i8(row, self.unembed, self.unembed_scale, self.logits, 1, HEAD_ROWS, HIDDEN)
        self._launch(
            "softcap",
            self.engine.lib.engine_softcap(self.logits, HEAD_ROWS, UNPADDED_VOCAB, LOGIT_SOFTCAP),
        )

    def _logits(self) -> np.ndarray:
        out = np.empty(HEAD_ROWS, dtype=np.float32)
        self._d2h(self.logits, out)
        return out

    def _sample(
        self,
        logits: np.ndarray,
        temperature: float,
        top_p: float,
        top_k: int,
        presence: float,
        frequency: float,
        seen: Sequence[int],
        forbid: set[int] | None,
    ) -> int:
        scores = np.array(logits[:UNPADDED_VOCAB], dtype=np.float64, copy=True)
        if forbid:
            for item in forbid:
                if 0 <= item < scores.size:
                    scores[item] = -np.inf
        if presence:
            for item in set(seen):
                if 0 <= item < scores.size:
                    scores[item] -= presence
        if frequency:
            for item, count in Counter(seen).items():
                if 0 <= item < scores.size:
                    scores[item] -= frequency * count
        if temperature <= 0.0:
            return int(np.argmax(scores))
        scores /= temperature
        if top_k > 0 and top_k < scores.size:
            keep = np.argpartition(scores, -top_k)[-top_k:]
            masked = np.full(scores.shape, -np.inf)
            masked[keep] = scores[keep]
            scores = masked
        peak = np.max(scores)
        if not np.isfinite(peak):
            return int(np.argmax(logits[:UNPADDED_VOCAB]))
        prob = np.exp(scores - peak)
        total = float(prob.sum())
        if total <= 0.0:
            return int(np.argmax(logits[:UNPADDED_VOCAB]))
        prob /= total
        if 0.0 < top_p < 1.0:
            order = np.argsort(prob)[::-1]
            cumulative = np.cumsum(prob[order])
            drop = cumulative > top_p
            drop[1:] = drop[:-1]
            drop[0] = False
            prob[order[drop]] = 0.0
            total = float(prob.sum())
            if total <= 0.0:
                return int(order[0])
            prob /= total
        return int(self._rng.choice(scores.size, p=prob))

    # ------------------------------------------------------------------
    # Generate

    def _stopped(self) -> bool:
        stop = self._stop
        return bool(callable(stop) and stop())

    def _user_marker(self) -> int:
        found = self._user_marker_id
        if isinstance(found, int):
            return found
        from inkling_2_mini.portable.chat import load_tokenizer

        encoded = load_tokenizer(self.root).encode("<|message_user|>").ids
        if len(encoded) != 1:
            message = "the user message marker is not one token"
            raise RuntimeError(message)
        self._user_marker_id = int(encoded[0])
        return self._user_marker_id

    def _note(self, topic: str, **fields: Any) -> None:
        note = getattr(self.console, "note", None)
        if callable(note):
            note(topic, **fields)
            return
        self._status(format_note(topic, **fields))

    def _status(self, line: str) -> None:
        console = self.console
        if console is None:
            print(line, flush=True)
            return
        console.log(line)

    def _begin_phase(self, phase: str, total: int, *, live: bool = False) -> Any:
        console = self.console
        if console is None:
            return None
        if live:
            if not getattr(console, "live_decode", False):
                return None
            total = 0
        elif total <= 0:
            return None
        detail = f"req #{self._request_id}" if self._request_id else ""
        return console.begin(
            phase, total=total, unit="tok", detail=detail, request=self._request_id or None
        )

    def _end_phase(self, progress: Any, summary: str) -> None:
        if progress is None:
            if summary:
                self._status(summary)
            return
        console = self.console
        if console is None:
            return
        console.end(progress, summary)

    def _store_prefix(self) -> None:
        prefix = self.prefix
        if prefix is None:
            return
        try:
            path = prefix.flush()
        except OSError as exc:
            self._note("prefix_store_failed", error=exc)
            return
        if path is not None:
            self._note("prefix_store", tokens=len(prefix.tokens))

    def _store_user_boundary(self, prompt: list[int], filled: int) -> None:
        if filled <= 0 or filled >= len(prompt) or prompt[filled - 1] != self._user_marker():
            return
        self._filled = filled
        self._ids = list(prompt[:filled])
        if self.prefix is not None:
            self.prefix.note(self._ids)
        self._store_prefix()

    def _prefill(self, prompt: list[int], fresh: list[int], pos: int) -> None:
        offset = 0
        marker = self._user_marker()
        while offset < len(fresh):
            applied = pos + offset
            room = len(fresh) - offset
            count = extend_past_template(
                prompt,
                applied,
                piece_length(prompt, applied, room, self.rows, marker),
                room,
                self.rows,
                marker,
            )
            if count < 1:
                break
            piece = fresh[offset : offset + count]
            self._run(piece, applied)
            self._head(count - 1)
            offset += count
            self._note_prefill(offset)
            self._store_user_boundary(prompt, applied + count)
            if self._stopped():
                raise RequestClosed()

    def _note_prefill(self, done: int) -> None:
        progress = getattr(self, "_prefill_progress", None)
        if progress is None:
            return
        capped = min(int(progress.total), int(done))
        publish_count(self.console, progress, capped)

    def _emit(self, token: int, produced: list[int], on_token: Any, decode_row: Any) -> None:
        produced.append(token)
        if on_token is not None:
            on_token(token)
        publish_count(self.console, decode_row, len(produced))

    def _decode(
        self,
        steps: int,
        temperature: float,
        top_p: float,
        top_k: int,
        presence: float,
        frequency: float,
        forbid: set[int] | None,
        stop: set[int],
        fill: bool,
        on_token: Any,
        decode_row: Any,
        prompt: list[int],
    ) -> list[int]:
        produced: list[int] = []
        seen = list(prompt)
        logits = self._logits()
        for step in range(steps):
            if self._stopped():
                raise RequestClosed()
            token = self._sample(
                logits, temperature, top_p, top_k, presence, frequency, seen, forbid
            )
            if not fill and token in stop:
                break
            self._emit(token, produced, on_token, decode_row)
            seen.append(token)
            if step + 1 >= steps:
                break
            self._run([token], self._filled)
            self._ids.append(token)
            self._filled += 1
            self._head(0)
            logits = self._logits()
        return produced

    def _settle(self, prompt: int, produced: list[int]) -> None:
        want = prompt + len(produced)
        if self._filled == want - 1 and produced and want <= self.context:
            self._run([produced[-1]], self._filled)
            self._ids.append(int(produced[-1]))
            self._filled = want

    def generate(
        self,
        prompt: list[int],
        limit: int,
        stop: set[int],
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        presence: float = 0.0,
        frequency: float = 0.0,
        mtp: bool = False,
        mtp_depth: int | None = None,
        forced: list[int] | None = None,
        stop_after_forced: bool = False,
        tool_close: list[int] | None = None,
        fill: bool = False,
        on_token: Any = None,
        forbid: set[int] | None = None,
    ) -> list[int]:
        del mtp_depth, forced, stop_after_forced, tool_close
        if mtp:
            message = "this runtime does not draft"
            raise RuntimeError(message)
        if self._vision_plan:
            message = "CUDA vision is not linked"
            raise RuntimeError(message)
        if self._stopped():
            raise RequestClosed()
        if not callable(on_token):
            on_token = None
        tokens = [int(item) for item in prompt]
        if len(tokens) >= self.context:
            tokens = tokens[-(self.context - 1) :]
        self._note("prompt", tokens=len(tokens))
        if self.prefix is None:
            message = "the prefix store is not open"
            raise RuntimeError(message)
        aim_session(self.prefix, budget=self._prefix_budget, scratch=self._prefix_scratch)
        pos = self.prefix.align(tokens)
        if self.prefix.loaded:
            self._note("prefix_load", tokens=pos)
        self._note("cache", hit=pos)
        self._cached_tokens = pos
        fresh = tokens[pos:]
        self._hit_limit = False
        self._output_ids = []
        self._hits = 0
        self._misses = 0
        prefill_row = None
        decode_row = None
        try:
            started = time.perf_counter()
            prefill_row = self._begin_phase("prefill", len(fresh))
            self._prefill_progress = prefill_row
            try:
                self._prefill(tokens, fresh, pos)
            except RequestClosed:
                self.prefix.tokens = []
                self.prefix.dirty = False
                self.reset()
                raise
            self._ids = list(tokens)
            self._filled = len(tokens)
            self._prefill_seconds = time.perf_counter() - started
            self._note_prefill(len(fresh))
            self._prefill_progress = None
            self._end_phase(prefill_row, format_rate("prefill", len(fresh), self._prefill_seconds))
            prefill_row = None
            self.prefix.note(tokens)
            self._store_prefix()
            limit = max(int(limit), 0)
            room = self.context - self._filled
            steps = min(limit, room)
            decode_row = self._begin_phase("decode", max(steps, 1), live=True)
            decode_started = time.perf_counter()
            try:
                produced = self._decode(
                    steps,
                    temperature,
                    top_p,
                    top_k,
                    presence,
                    frequency,
                    forbid,
                    stop,
                    fill,
                    on_token,
                    decode_row,
                    tokens,
                )
            except RequestClosed:
                self.prefix.note(self._ids[: self._filled])
                self._store_prefix()
                raise
            self._hit_limit = steps > 0 and len(produced) >= steps
            self._decode_seconds = time.perf_counter() - decode_started
            self._settle(len(tokens), produced)
            self.prefix.note(self._ids[: self._filled])
            self._store_prefix()
            self._end_phase(decode_row, format_rate("decode", len(produced), self._decode_seconds))
            self._status(f"expert cache hits {self._hits} misses {self._misses}")
            decode_row = None
            self._output_ids = produced
            return produced
        finally:
            self._end_phase(prefill_row, "")
            self._end_phase(decode_row, "")
            self._prefill_progress = None
