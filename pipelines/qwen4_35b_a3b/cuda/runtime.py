"""CUDA forward for one Qwen4 sequence."""

from __future__ import annotations

import ctypes
import struct
from collections import OrderedDict

from qwen4_35b_a3b.cuda.engine import check, library
from qwen4_35b_a3b.cuda.layout import (
    CONTEXT_CAP,
    CONTEXT_STEP,
    EOS,
    EXPERT_INTER,
    GATE_UP_ROWS,
    HIDDEN,
    INDEX_BUDGET,
    INDEX_DIM,
    INDEX_HEADS,
    INDEX_RATIO,
    INT4_IMAGE,
    KV_PLANES,
    KV_RECORD,
    LAYERS,
    ROPE_THETA,
    STREAM,
    TOP_K,
    VOCAB,
    kv_bytes,
)
from qwen4_35b_a3b.cuda.record import Record
from qwen4_35b_a3b.portable.sampling import draw_seed

_DOWN_ROWS = 2048
_CHUNK = 128
_CACHE_RESERVE = 1536 * 1024 * 1024


def ngram_rows(table: dict, token: int, previous: int, older: int) -> list[int]:
    if previous == EOS:
        older = EOS
    multipliers = [int(item) for item in table["layer_multipliers"]]
    offsets = [int(item) for item in table["ngram_heads_offsets"]]
    vocabs = [int(item) for item in table["ngram_heads_vocab_sizes"]]
    mixed2 = (int(token) * multipliers[0]) ^ (int(previous) * multipliers[1])
    mixed3 = mixed2 ^ (int(older) * multipliers[2])
    rows = [offsets[head] + mixed2 % vocabs[head] for head in range(8)]
    rows.extend(offsets[head] + mixed3 % vocabs[head] for head in range(8, 16))
    return rows


class _ExpertCache:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self.lib = engine.lib
        self.slots: list = []
        self.live: OrderedDict[tuple[int, int], int] = OrderedDict()
        free = int(self.lib.q4_mem_free())
        room = free - _CACHE_RESERVE if free > _CACHE_RESERVE else free // 4
        want = max(16, room // INT4_IMAGE)
        for _ in range(want):
            pointer = self.lib.q4_alloc(INT4_IMAGE)
            if not pointer:
                break
            self.slots.append(pointer)
        if not self.slots:
            message = "expert cache allocation failed"
            raise MemoryError(message)

    def close(self) -> None:
        for pointer in self.slots:
            self.lib.q4_free(pointer)
        self.slots.clear()
        self.live.clear()

    def slot(self, layer: int, expert: int):
        key = (int(layer), int(expert))
        found = self.live.get(key)
        if found is not None:
            self.live.move_to_end(key)
            return self.slots[found]
        if len(self.live) < len(self.slots):
            index = len(self.live)
        else:
            _old, index = self.live.popitem(last=False)
        flat = int(layer) * 256 + int(expert)
        offset = int(self.engine.record.offsets[flat])
        source = ctypes.c_void_p(int(self.engine.record.experts) + offset)
        check(self.lib.q4_h2d(self.slots[index], source, INT4_IMAGE), "stage expert")
        self.live[key] = index
        return self.slots[index]


class Engine:
    def __init__(self, record: Record, kv_cache: str | None = None) -> None:
        del kv_cache
        self.record = record
        self.lib = library()
        self.kv_cache = "int8"
        self.kv_record = KV_RECORD
        self.owner = record.owner
        self.hash = record.hash
        self.ctx = CONTEXT_STEP
        self.kv_len = 0
        self.tokens: list[int] = []
        self.past = [EOS, EOS]
        self.vision_rows: dict[int, bytes] = {}
        self.mtp_depth = 0
        self.drafts: list[int] = []
        self.queued_token = None
        self.resume_at = None
        self._allocs: list = []
        self.hidden = self._buf(HIDDEN * 4)
        self.streams = self._buf(STREAM * 4)
        self.normed = self._buf(STREAM * 4)
        self.mixed = self._buf(HIDDEN * 4)
        self.wide = self._buf(STREAM * 4)
        self.small = self._buf(256 * 4)
        self.gate = self._buf(STREAM * 4)
        self.qkv = self._buf(STREAM * 4)
        self.query = self._buf(4096 * 4)
        self.key = self._buf(512 * 4)
        self.value = self._buf(512 * 4)
        self.attn = self._buf(4096 * 4)
        self.z = self._buf(4096 * 4)
        self.proj_a = self._buf(32 * 4)
        self.proj_b = self._buf(32 * 4)
        self.gdn_out = self._buf(4096 * 4)
        self.update = self._buf(HIDDEN * 4)
        self.scales = self._buf(4 * 4)
        self.inject = self._buf(4 * 4)
        self.logits = self._buf(VOCAB * 4)
        self.route = self._buf(256 * 4)
        self.ids = self._buf(16 * 4)
        self.weights = self._buf(8 * 4)
        self.expert_in = self._buf(HIDDEN * 4)
        self.expert_up = self._buf(GATE_UP_ROWS * 4)
        self.expert_mid = self._buf(EXPERT_INTER * 4)
        self.expert_out = self._buf(HIDDEN * 4)
        self.shared_gate = self._buf(EXPERT_INTER * 4)
        self.shared_up = self._buf(EXPERT_INTER * 4)
        self.shared_mid = self._buf(EXPERT_INTER * 4)
        self.picked = self._buf(4)
        self.token_id = self._buf(4)
        self.counts = self._buf(VOCAB * 4)
        self.repeat = self._buf(VOCAB * 4)
        self.ngram_raw = self._buf(16 * record.ngram_stride)
        self.ngram = self._buf(HIDDEN * 4)
        self.ple_key = self._buf(STREAM * 4)
        self.ple_query = self._buf(STREAM * 4)
        self.ple_value = self._buf(HIDDEN * 4)
        self.gdn = self._buf(30 * 32 * 128 * 128 * 4)
        self.conv = self._buf(30 * 3 * STREAM * 4)
        self.ple_hist = self._buf(9 * STREAM * 4)
        self.kv = self._buf(kv_bytes(self.ctx))
        self.index_k = self._buf(10 * self.ctx * INDEX_DIM * 4)
        self.index_q = self._buf(INDEX_HEADS * INDEX_DIM * 4)
        self.index_pool = self._buf((self.ctx // INDEX_RATIO) * INDEX_DIM * 4)
        self.index_scores = self._buf((self.ctx // INDEX_RATIO) * 4)
        self.index_pick = self._buf((INDEX_BUDGET // INDEX_RATIO) * 4)
        self.attend_pos = self._buf((INDEX_BUDGET + INDEX_RATIO) * 4)
        self.stage = self.lib.q4_alloc(INT4_IMAGE)
        if not self.stage:
            message = "expert stage allocation failed"
            raise MemoryError(message)
        self._allocs.append(self.stage)
        self.cache = _ExpertCache(self)
        self._chunk = None
        self._pool_slot = -1
        self._pool_blocks = -1

    def close(self) -> None:
        self.cache.close()
        for pointer in self._allocs:
            self.lib.q4_free(pointer)
        self._allocs.clear()

    def prefill(self, ids: list[int], vision: dict[int, bytes] | None = None, progress=None, *, start: int = 0) -> None:
        self.vision_rows = vision or {}
        if start <= 0:
            self.kv_len = 0
            self.tokens = []
            self.past = [EOS, EOS]
            self._pool_slot = -1
            self._pool_blocks = -1
            self._zero(self.gdn, 30 * 32 * 128 * 128 * 4)
            self._zero(self.conv, 30 * 3 * STREAM * 4)
            self._zero(self.ple_hist, 9 * STREAM * 4)
            start = 0
        self.ensure(start + len(ids))
        cursor = 0
        last = len(ids) - 1
        while cursor < len(ids):
            take = min(_CHUNK, len(ids) - cursor)
            self._prefill_chunk(
                ids[cursor : cursor + take],
                start + cursor,
                head=cursor + take - 1 == last,
                progress=progress,
                done0=cursor,
            )
            cursor += take
            if progress is not None:
                progress(cursor)
        check(self.lib.q4_sync(), "prefill")

    def ensure(self, length: int) -> None:
        need = int(length)
        if need <= self.ctx:
            return
        if need > CONTEXT_CAP:
            message = f"prompt length {need} is past the {CONTEXT_CAP} context window"
            raise RuntimeError(message)
        target = ((need + CONTEXT_STEP - 1) // CONTEXT_STEP) * CONTEXT_STEP
        target = min(target, CONTEXT_CAP)
        fresh = self._buf(kv_bytes(target))
        if self.kv_len:
            self._copy_kv(self.kv, fresh, self.ctx, target, self.kv_len)
        self.lib.q4_free(self.kv)
        self._allocs.remove(self.kv)
        self.kv = fresh
        index = self._buf(10 * target * INDEX_DIM * 4)
        if self.kv_len:
            for slot in range(10):
                blob = self._download(
                    self._at(self.index_k, slot * self.ctx * INDEX_DIM * 4),
                    self.kv_len * INDEX_DIM * 4,
                )
                self._upload_bytes(self._at(index, slot * target * INDEX_DIM * 4), blob)
        self.lib.q4_free(self.index_k)
        self._allocs.remove(self.index_k)
        self.index_k = index
        self._grow_index_scratch(target)
        self.ctx = target
        self._pool_slot = -1
        self._pool_blocks = -1

    def _grow_index_scratch(self, target: int) -> None:
        blocks = max(target // INDEX_RATIO, 1)
        for name, nbytes in (
            ("index_pool", blocks * INDEX_DIM * 4),
            ("index_scores", blocks * 4),
        ):
            fresh = self._buf(nbytes)
            old = getattr(self, name)
            self.lib.q4_free(old)
            self._allocs.remove(old)
            setattr(self, name, fresh)

    def apply(self, token: int) -> None:
        self._run_token(int(token), self.kv_len)
        check(self.lib.q4_sync(), "apply")

    def decode(self, token: int, sampler: dict, follow: bool = False) -> int:
        del follow
        self._count(int(token))
        self.apply(int(token))
        return self._draw(sampler)

    def first(self, sampler: dict, follow: bool = False) -> int:
        del follow
        return self._draw(sampler)

    def begin_staged(self) -> None:
        return

    def finish_turn(self) -> None:
        self.queued_token = None
        self.resume_at = None

    def mark_repeat(self, ids: list[int]) -> None:
        mask = bytearray(VOCAB * 4)
        for token in ids:
            token = int(token)
            if 0 <= token < VOCAB:
                struct.pack_into("<i", mask, token * 4, 1)
        check(self.lib.q4_h2d(self.repeat, (ctypes.c_char * len(mask)).from_buffer(mask), len(mask)), "repeat mask")

    def weight(self, name: str):
        return self.record.weight(name)

    def _run_token(self, token: int, position: int, *, head: bool = True) -> None:
        self.ensure(position + 1)
        self.tokens.append(int(token))
        row = self.vision_rows.get(position)
        if row is not None:
            check(self.lib.q4_h2d(self.ngram_raw, _host(row), len(row)), "vision row")
            check(self.lib.q4_ngram(self.ngram_raw, self.hidden, 1), "vision restore")
        else:
            ident = struct.pack("<i", int(token))
            check(self.lib.q4_h2d(self.token_id, _host(ident), 4), "token")
            table, offset, shape, _dtype = self.record.weight("model.language_model.embed_tokens.weight")
            check(
                self.lib.q4_embed(self._at(table, offset), self.token_id, self.hidden, int(shape[1]), 1),
                "embed",
            )
        check(self.lib.q4_expand(self.hidden, self.streams, 1), "expand")
        previous = int(self.past[-1])
        older = int(self.past[-2])
        for layer in range(LAYERS):
            self._layer(layer, token, previous, older, position)
        if head:
            self._head()
        self.past = [previous, int(token)]
        self.kv_len = position + 1

    def _layer(self, layer: int, token: int, previous: int, older: int, position: int) -> None:
        prefix = f"model.language_model.layers.{layer}."
        if layer == 1:
            self._ple(token, previous, older)
        self._read(prefix + "attn_hyper_connection.")
        if layer % 4 == 3:
            self._attention(prefix, layer // 4, position)
        else:
            self._deltanet(prefix, layer - layer // 4)
        self._write(prefix + "attn_hyper_connection.")
        self._read(prefix + "mlp_hyper_connection.")
        self._moe(prefix, layer)
        self._write(prefix + "mlp_hyper_connection.")

    def _read(self, prefix: str) -> None:
        gain, gain_at, _shape, _dtype = self.record.weight(prefix + "hc_norm.weight")
        check(self.lib.q4_rmsnorm4(self.streams, self._at(gain, gain_at), self.normed, 1), "hc norm")
        self._linear(self.normed, prefix + "input_mix_weight_down.weight", self.small)
        check(self.lib.q4_silu_div(self.small, self.small, 256, 4.0), "silu div")
        self._linear(self.small, prefix + "input_mix_weight_up.weight", self.gate)
        check(self.lib.q4_sigmoid(self.gate, self.gate, STREAM), "sigmoid")
        check(self.lib.q4_mean_gated(self.normed, self.gate, self.mixed, 1), "mean gated")

    def _write(self, prefix: str) -> None:
        gain, gain_at, _shape, _dtype = self.record.weight(prefix + "hc_norm.weight")
        check(self.lib.q4_rmsnorm4(self.streams, self._at(gain, gain_at), self.normed, 1), "hc norm")
        self._linear(self.normed, prefix + "block_inject_weight.weight", self.inject)
        check(self.lib.q4_inject(self.inject, self.scales, 1), "inject")
        check(self.lib.q4_residual(self.streams, self.update, self.scales, 1), "residual")

    def _deltanet(self, prefix: str, slot: int) -> None:
        self._linear(self.mixed, prefix + "linear_attn.in_proj_qkv.weight", self.qkv)
        self._linear(self.mixed, prefix + "linear_attn.in_proj_z.weight", self.z)
        self._linear(self.mixed, prefix + "linear_attn.in_proj_a.weight", self.proj_a)
        self._linear(self.mixed, prefix + "linear_attn.in_proj_b.weight", self.proj_b)
        weight, offset, _shape, _dtype = self.record.weight(prefix + "linear_attn.conv1d.weight")
        check(
            self.lib.q4_conv(self.qkv, self._at(self.conv, slot * 3 * STREAM * 4), self._at(weight, offset), STREAM),
            "gdn conv",
        )
        log_a, log_at, _shape, _dtype = self.record.weight(prefix + "linear_attn.A_log")
        bias, bias_at, _shape, _dtype = self.record.weight(prefix + "linear_attn.dt_bias")
        check(
            self.lib.q4_gdn(
                self.gdn,
                self.qkv,
                self.proj_a,
                self.proj_b,
                self._at(log_a, log_at),
                self._at(bias, bias_at),
                self.gdn_out,
                slot,
            ),
            "gdn",
        )
        gain, gain_at, _shape, _dtype = self.record.weight(prefix + "linear_attn.norm.weight")
        check(self.lib.q4_rmsnorm(self.gdn_out, self._at(gain, gain_at), self.attn, 128, 32, 0), "gdn norm")
        check(self.lib.q4_sigmoid(self.z, self.z, 4096), "z gate")
        check(self.lib.q4_mul(self.attn, self.z, 4096), "gdn gate")
        self._linear(self.attn, prefix + "linear_attn.out_proj.weight", self.update)

    def _attention(self, prefix: str, slot: int, position: int) -> None:
        self._linear(self.mixed, prefix + "self_attn.q_proj.weight", self.qkv)
        check(self.lib.q4_split_q(self.qkv, self.query, self.gate), "split q")
        gain, gain_at, _shape, _dtype = self.record.weight(prefix + "self_attn.q_norm.weight")
        check(self.lib.q4_rmsnorm(self.query, self._at(gain, gain_at), self.query, 256, 16, 1), "q norm")
        check(self.lib.q4_rope(self.query, 16, 256, position, ROPE_THETA), "q rope")
        self._linear(self.mixed, prefix + "self_attn.k_proj.weight", self.key)
        gain, gain_at, _shape, _dtype = self.record.weight(prefix + "self_attn.k_norm.weight")
        check(self.lib.q4_rmsnorm(self.key, self._at(gain, gain_at), self.key, 256, 2, 1), "k norm")
        check(self.lib.q4_rope(self.key, 2, 256, position, ROPE_THETA), "k rope")
        self._linear(self.mixed, prefix + "self_attn.v_proj.weight", self.value)
        check(self.lib.q4_store_kv(self.key, self.kv, slot, 0, position, self.ctx), "store k")
        check(self.lib.q4_store_kv(self.value, self.kv, slot, 1, position, self.ctx), "store v")
        selected = self._index(prefix, slot, position)
        if selected is None:
            check(self.lib.q4_attend(self.query, self.kv, self.attn, position + 1, slot, self.ctx), "attend")
        else:
            check(
                self.lib.q4_attend_sparse(
                    self.query, self.kv, self.attend_pos, self.attn, selected, slot, self.ctx
                ),
                "sparse attend",
            )
        check(self.lib.q4_sigmoid(self.gate, self.gate, 4096), "attn gate")
        check(self.lib.q4_mul(self.attn, self.gate, 4096), "attn mul")
        self._linear(self.attn, prefix + "self_attn.o_proj.weight", self.update)

    def _index(self, prefix: str, slot: int, position: int) -> int | None:
        name = prefix + "self_attn.indexer.index_qk_proj.weight"
        if name not in self.record.tensors:
            return None
        self._linear(self.mixed, name, self.wide)
        check(self.lib.q4_copy(self.wide, self.index_q, INDEX_HEADS * INDEX_DIM), "index q")
        gain, gain_at, _shape, _dtype = self.record.weight(prefix + "self_attn.indexer.q_layernorm.weight")
        check(
            self.lib.q4_rmsnorm(self.index_q, self._at(gain, gain_at), self.index_q, INDEX_DIM, INDEX_HEADS, 1),
            "index q norm",
        )
        check(self.lib.q4_index_rope(self.index_q, INDEX_HEADS, position, ROPE_THETA), "index q rope")
        dest = slot * self.ctx * INDEX_DIM * 4 + position * INDEX_DIM * 4
        check(
            self.lib.q4_copy(self._at(self.wide, INDEX_HEADS * INDEX_DIM * 4), self._at(self.index_k, dest), INDEX_DIM),
            "index k",
        )
        tokens = position + 1
        blocks = tokens // INDEX_RATIO
        keep = INDEX_BUDGET // INDEX_RATIO
        if blocks <= keep:
            return None
        raw = self._at(self.index_k, slot * self.ctx * INDEX_DIM * 4)
        kgain, kgain_at, _shape, _dtype = self.record.weight(prefix + "self_attn.indexer.k_layernorm.weight")
        if self._pool_slot != slot or self._pool_blocks != blocks:
            check(self.lib.q4_index_pool(raw, self.index_pool, self._at(kgain, kgain_at), blocks, INDEX_RATIO), "index pool")
            check(self.lib.q4_index_rope_blocks(self.index_pool, blocks, INDEX_RATIO, ROPE_THETA), "index k rope")
            self._pool_slot = slot
            self._pool_blocks = blocks
        check(self.lib.q4_index_score(self.index_q, self.index_pool, self.index_scores, blocks, INDEX_HEADS), "index score")
        check(self.lib.q4_index_topk(self.index_scores, self.index_pick, blocks, keep), "index topk")
        check(
            self.lib.q4_index_expand(self.index_pick, self.attend_pos, keep, INDEX_RATIO, tokens),
            "index expand",
        )
        return keep * INDEX_RATIO + (tokens - blocks * INDEX_RATIO)

    def _moe(self, prefix: str, layer: int) -> None:
        self._linear(self.mixed, prefix + "mlp.gate.weight", self.route)
        check(self.lib.q4_router(self.route, self.ids, self.weights, 1), "router")
        ids = struct.unpack("<8i", self._download(self.ids, 8 * 4))
        scales = struct.unpack("<8f", self._download(self.weights, 8 * 4))
        check(self.lib.q4_zero(self.update, HIDDEN * 4), "zero moe")
        for slot in range(TOP_K):
            expert = int(ids[slot])
            self._expert(layer, expert, float(scales[slot]))
        self._linear(self.mixed, prefix + "mlp.shared_expert.gate_proj.weight", self.shared_gate)
        self._linear(self.mixed, prefix + "mlp.shared_expert.up_proj.weight", self.shared_up)
        check(self.lib.q4_silu(self.shared_gate, EXPERT_INTER), "shared silu")
        check(self.lib.q4_mul(self.shared_gate, self.shared_up, EXPERT_INTER), "shared mul")
        self._linear(self.shared_gate, prefix + "mlp.shared_expert.down_proj.weight", self.expert_out)
        weight, offset, _shape, _dtype = self.record.weight(prefix + "mlp.shared_expert_gate.weight")
        check(
            self.lib.q4_shared(self.mixed, self._at(weight, offset), self.expert_out, self.update),
            "shared scale",
        )

    def _expert(self, layer: int, expert: int, scale: float) -> None:
        held = self.cache.slot(layer, expert)
        gate_codes = held
        gate_scales = self._at(held, GATE_UP_ROWS * (HIDDEN // 2))
        down_at = GATE_UP_ROWS * (HIDDEN // 2) + GATE_UP_ROWS * 4
        down_codes = self._at(held, down_at)
        down_scales = self._at(held, down_at + _DOWN_ROWS * (EXPERT_INTER // 2))
        check(self.lib.q4_gemv_i4(self.mixed, gate_codes, gate_scales, self.expert_up, GATE_UP_ROWS, HIDDEN), "expert up")
        check(self.lib.q4_swiglu(self.expert_up, self.expert_mid, EXPERT_INTER), "swiglu")
        check(
            self.lib.q4_gemv_i4(self.expert_mid, down_codes, down_scales, self.expert_out, _DOWN_ROWS, EXPERT_INTER),
            "expert down",
        )
        check(self.lib.q4_axpy(self.update, self.expert_out, scale, HIDDEN), "expert add")

    def _ple(self, token: int, previous: int, older: int) -> None:
        rows = ngram_rows(self.hash, token, previous, older)
        raw = bytes(self.record.gather_rows(rows))
        check(self.lib.q4_h2d(self.ngram_raw, _host(raw), len(raw)), "ngram upload")
        check(self.lib.q4_ngram(self.ngram_raw, self.ngram, 1), "ngram restore")
        prefix = "model.language_model.layers.1.ple."
        self._linear(self.ngram, prefix + "value_proj.weight", self.ple_value)
        self._linear(self.ngram, prefix + "key_proj.weight", self.ple_key)
        gain, gain_at, _shape, _dtype = self.record.weight(prefix + "norm_key.weight")
        check(self.lib.q4_rmsnorm4(self.ple_key, self._at(gain, gain_at), self.ple_key, 1), "ple key")
        gain, gain_at, _shape, _dtype = self.record.weight(prefix + "norm_query.weight")
        check(self.lib.q4_rmsnorm4(self.streams, self._at(gain, gain_at), self.ple_query, 1), "ple query")
        check(self.lib.q4_ple_gate(self.ple_value, self.ple_key, self.ple_query, self.wide), "ple gate")
        check(self.lib.q4_add(self.streams, self.wide, STREAM), "ple add")
        gain, gain_at, _shape, _dtype = self.record.weight(prefix + "norm_conv.weight")
        check(self.lib.q4_rmsnorm4(self.wide, self._at(gain, gain_at), self.normed, 1), "ple conv norm")
        weight, offset, _shape, _dtype = self.record.weight(prefix + "conv1d.weight")
        check(self.lib.q4_ple_conv(self.normed, self.ple_hist, self._at(weight, offset), self.wide, 1), "ple conv")
        check(self.lib.q4_add(self.streams, self.wide, STREAM), "ple conv add")

    def _ensure_chunk(self) -> dict:
        if self._chunk is not None:
            return self._chunk
        tokens = _CHUNK
        held = {
            "hidden": self._buf(tokens * HIDDEN * 4),
            "streams": self._buf(tokens * STREAM * 4),
            "normed": self._buf(tokens * STREAM * 4),
            "mixed": self._buf(tokens * HIDDEN * 4),
            "wide": self._buf(tokens * STREAM * 4),
            "small": self._buf(tokens * 256 * 4),
            "gate": self._buf(tokens * STREAM * 4),
            "qkv": self._buf(tokens * STREAM * 4),
            "query": self._buf(tokens * 4096 * 4),
            "key": self._buf(tokens * 512 * 4),
            "value": self._buf(tokens * 512 * 4),
            "attn": self._buf(tokens * 4096 * 4),
            "z": self._buf(tokens * 4096 * 4),
            "proj_a": self._buf(tokens * 32 * 4),
            "proj_b": self._buf(tokens * 32 * 4),
            "update": self._buf(tokens * HIDDEN * 4),
            "scales": self._buf(tokens * 4 * 4),
            "inject": self._buf(tokens * 4 * 4),
            "route": self._buf(tokens * 256 * 4),
            "ids": self._buf(tokens * 8 * 4),
            "weights": self._buf(tokens * 8 * 4),
            "gather": self._buf(tokens * HIDDEN * 4),
            "up": self._buf(tokens * GATE_UP_ROWS * 4),
            "mid": self._buf(tokens * EXPERT_INTER * 4),
            "down": self._buf(tokens * HIDDEN * 4),
            "shared_gate": self._buf(tokens * EXPERT_INTER * 4),
            "shared_up": self._buf(tokens * EXPERT_INTER * 4),
            "index": self._buf(tokens * 4),
            "scale": self._buf(tokens * 4),
        }
        self._chunk = held
        return held

    def _prefill_chunk(self, ids: list[int], start: int, *, head: bool, progress=None, done0: int = 0) -> None:
        held = self._ensure_chunk()
        tokens = len(ids)
        previous = int(self.past[-1])
        older = int(self.past[-2])
        for index, token in enumerate(ids):
            position = start + index
            self.ensure(position + 1)
            self.tokens.append(int(token))
            dest = self._at(held["hidden"], index * HIDDEN * 4)
            row = self.vision_rows.get(position)
            if row is not None:
                check(self.lib.q4_h2d(self.ngram_raw, _host(row), len(row)), "vision row")
                check(self.lib.q4_ngram(self.ngram_raw, dest, 1), "vision restore")
            else:
                ident = struct.pack("<i", int(token))
                check(self.lib.q4_h2d(self.token_id, _host(ident), 4), "token")
                table, offset, shape, _dtype = self.record.weight("model.language_model.embed_tokens.weight")
                check(
                    self.lib.q4_embed(self._at(table, offset), self.token_id, dest, int(shape[1]), 1),
                    "embed",
                )
        check(self.lib.q4_expand(held["hidden"], held["streams"], tokens), "expand")
        past = []
        prev, old = previous, older
        for token in ids:
            past.append((prev, old))
            old, prev = prev, int(token)
        for layer in range(LAYERS):
            prefix = f"model.language_model.layers.{layer}."
            if layer == 1:
                for index, token in enumerate(ids):
                    self._copy_row(held["streams"], self.streams, index, STREAM)
                    prev_i, old_i = past[index]
                    self._ple(int(token), prev_i, old_i)
                    self._copy_row(self.streams, held["streams"], index, STREAM, reverse=True)
            self._read_chunk(held, prefix + "attn_hyper_connection.", tokens)
            if layer % 4 == 3:
                self._attention_chunk(held, prefix, layer // 4, start, tokens)
            else:
                self._deltanet_chunk(held, prefix, layer - layer // 4, tokens)
            self._write_chunk(held, prefix + "attn_hyper_connection.", tokens)
            self._read_chunk(held, prefix + "mlp_hyper_connection.", tokens)
            self._moe_chunk(held, prefix, layer, tokens)
            self._write_chunk(held, prefix + "mlp_hyper_connection.", tokens)
            if progress is not None:
                progress(done0 + max(1, tokens * (layer + 1) // LAYERS))
        if head:
            self._copy_row(held["streams"], self.streams, tokens - 1, STREAM)
            self._head()
        self.past = [int(ids[-2]) if len(ids) > 1 else previous, int(ids[-1])]
        if len(ids) == 1:
            self.past = [previous, int(ids[0])]
        self.kv_len = start + tokens

    def _copy_row(self, src, dst, index: int, width: int, *, reverse: bool = False) -> None:
        source = self._at(src, index * width * 4)
        dest = dst if not reverse else self._at(dst, index * width * 4)
        if reverse:
            source = src
        check(self.lib.q4_copy(source, dest, width), "copy row")

    def _read_chunk(self, held: dict, prefix: str, tokens: int) -> None:
        gain, gain_at, _shape, _dtype = self.record.weight(prefix + "hc_norm.weight")
        check(self.lib.q4_rmsnorm4(held["streams"], self._at(gain, gain_at), held["normed"], tokens), "hc norm")
        self._gemm(held["normed"], prefix + "input_mix_weight_down.weight", held["small"], tokens)
        check(self.lib.q4_silu_div(held["small"], held["small"], tokens * 256, 4.0), "silu div")
        self._gemm(held["small"], prefix + "input_mix_weight_up.weight", held["gate"], tokens)
        check(self.lib.q4_sigmoid(held["gate"], held["gate"], tokens * STREAM), "sigmoid")
        check(self.lib.q4_mean_gated(held["normed"], held["gate"], held["mixed"], tokens), "mean gated")

    def _write_chunk(self, held: dict, prefix: str, tokens: int) -> None:
        gain, gain_at, _shape, _dtype = self.record.weight(prefix + "hc_norm.weight")
        check(self.lib.q4_rmsnorm4(held["streams"], self._at(gain, gain_at), held["normed"], tokens), "hc norm")
        self._gemm(held["normed"], prefix + "block_inject_weight.weight", held["inject"], tokens)
        check(self.lib.q4_inject(held["inject"], held["scales"], tokens), "inject")
        check(self.lib.q4_residual(held["streams"], held["update"], held["scales"], tokens), "residual")

    def _deltanet_chunk(self, held: dict, prefix: str, slot: int, tokens: int) -> None:
        self._gemm(held["mixed"], prefix + "linear_attn.in_proj_qkv.weight", held["qkv"], tokens)
        self._gemm(held["mixed"], prefix + "linear_attn.in_proj_z.weight", held["z"], tokens)
        self._gemm(held["mixed"], prefix + "linear_attn.in_proj_a.weight", held["proj_a"], tokens)
        self._gemm(held["mixed"], prefix + "linear_attn.in_proj_b.weight", held["proj_b"], tokens)
        weight, offset, _shape, _dtype = self.record.weight(prefix + "linear_attn.conv1d.weight")
        log_a, log_at, _shape, _dtype = self.record.weight(prefix + "linear_attn.A_log")
        bias, bias_at, _shape, _dtype = self.record.weight(prefix + "linear_attn.dt_bias")
        gain, gain_at, _shape, _dtype = self.record.weight(prefix + "linear_attn.norm.weight")
        for index in range(tokens):
            check(
                self.lib.q4_conv(
                    self._at(held["qkv"], index * STREAM * 4),
                    self._at(self.conv, slot * 3 * STREAM * 4),
                    self._at(weight, offset),
                    STREAM,
                ),
                "gdn conv",
            )
            check(
                self.lib.q4_gdn(
                    self.gdn,
                    self._at(held["qkv"], index * STREAM * 4),
                    self._at(held["proj_a"], index * 32 * 4),
                    self._at(held["proj_b"], index * 32 * 4),
                    self._at(log_a, log_at),
                    self._at(bias, bias_at),
                    self._at(held["attn"], index * 4096 * 4),
                    slot,
                ),
                "gdn",
            )
            check(
                self.lib.q4_rmsnorm(self._at(held["attn"], index * 4096 * 4), self._at(gain, gain_at), self._at(held["attn"], index * 4096 * 4), 128, 32, 0),
                "gdn norm",
            )
            check(self.lib.q4_sigmoid(self._at(held["z"], index * 4096 * 4), self._at(held["z"], index * 4096 * 4), 4096), "z gate")
            check(self.lib.q4_mul(self._at(held["attn"], index * 4096 * 4), self._at(held["z"], index * 4096 * 4), 4096), "gdn gate")
        self._gemm(held["attn"], prefix + "linear_attn.out_proj.weight", held["update"], tokens)

    def _attention_chunk(self, held: dict, prefix: str, slot: int, start: int, tokens: int) -> None:
        self._gemm(held["mixed"], prefix + "self_attn.q_proj.weight", held["qkv"], tokens)
        gain, gain_at, _shape, _dtype = self.record.weight(prefix + "self_attn.q_norm.weight")
        kgain, kgain_at, _shape, _dtype = self.record.weight(prefix + "self_attn.k_norm.weight")
        self._gemm(held["mixed"], prefix + "self_attn.k_proj.weight", held["key"], tokens)
        self._gemm(held["mixed"], prefix + "self_attn.v_proj.weight", held["value"], tokens)
        for index in range(tokens):
            position = start + index
            check(
                self.lib.q4_split_q(
                    self._at(held["qkv"], index * STREAM * 4),
                    self._at(held["query"], index * 4096 * 4),
                    self._at(held["gate"], index * 4096 * 4),
                ),
                "split q",
            )
            check(
                self.lib.q4_rmsnorm(self._at(held["query"], index * 4096 * 4), self._at(gain, gain_at), self._at(held["query"], index * 4096 * 4), 256, 16, 1),
                "q norm",
            )
            check(self.lib.q4_rope(self._at(held["query"], index * 4096 * 4), 16, 256, position, ROPE_THETA), "q rope")
            check(
                self.lib.q4_rmsnorm(self._at(held["key"], index * 512 * 4), self._at(kgain, kgain_at), self._at(held["key"], index * 512 * 4), 256, 2, 1),
                "k norm",
            )
            check(self.lib.q4_rope(self._at(held["key"], index * 512 * 4), 2, 256, position, ROPE_THETA), "k rope")
            check(self.lib.q4_store_kv(self._at(held["key"], index * 512 * 4), self.kv, slot, 0, position, self.ctx), "store k")
            check(self.lib.q4_store_kv(self._at(held["value"], index * 512 * 4), self.kv, slot, 1, position, self.ctx), "store v")
            selected = self._index_chunk(held, prefix, slot, position, index)
            if selected is None:
                check(
                    self.lib.q4_attend(
                        self._at(held["query"], index * 4096 * 4),
                        self.kv,
                        self._at(held["attn"], index * 4096 * 4),
                        position + 1,
                        slot,
                        self.ctx,
                    ),
                    "attend",
                )
            else:
                check(
                    self.lib.q4_attend_sparse(
                        self._at(held["query"], index * 4096 * 4),
                        self.kv,
                        self.attend_pos,
                        self._at(held["attn"], index * 4096 * 4),
                        selected,
                        slot,
                        self.ctx,
                    ),
                    "sparse attend",
                )
            check(self.lib.q4_sigmoid(self._at(held["gate"], index * 4096 * 4), self._at(held["gate"], index * 4096 * 4), 4096), "attn gate")
            check(self.lib.q4_mul(self._at(held["attn"], index * 4096 * 4), self._at(held["gate"], index * 4096 * 4), 4096), "attn mul")
        self._gemm(held["attn"], prefix + "self_attn.o_proj.weight", held["update"], tokens)

    def _index_chunk(self, held: dict, prefix: str, slot: int, position: int, index: int) -> int | None:
        name = prefix + "self_attn.indexer.index_qk_proj.weight"
        if name not in self.record.tensors:
            return None
        self._copy_row(held["mixed"], self.mixed, index, HIDDEN)
        return self._index(prefix, slot, position)

    def _moe_chunk(self, held: dict, prefix: str, layer: int, tokens: int) -> None:
        self._gemm(held["mixed"], prefix + "mlp.gate.weight", held["route"], tokens)
        check(self.lib.q4_router(held["route"], held["ids"], held["weights"], tokens), "router")
        ids = struct.unpack(f"<{tokens * 8}i", self._download(held["ids"], tokens * 8 * 4))
        scales = struct.unpack(f"<{tokens * 8}f", self._download(held["weights"], tokens * 8 * 4))
        check(self.lib.q4_zero(held["update"], tokens * HIDDEN * 4), "zero moe")
        groups: dict[int, list[tuple[int, float]]] = {}
        for token in range(tokens):
            for slot in range(TOP_K):
                expert = int(ids[token * 8 + slot])
                groups.setdefault(expert, []).append((token, float(scales[token * 8 + slot])))
        for expert, members in groups.items():
            count = len(members)
            index = b"".join(struct.pack("<i", token) for token, _scale in members)
            scale = b"".join(struct.pack("<f", weight) for _token, weight in members)
            check(self.lib.q4_h2d(held["index"], _host(index), len(index)), "gather index")
            check(self.lib.q4_h2d(held["scale"], _host(scale), len(scale)), "gather scale")
            check(self.lib.q4_gather(held["mixed"], held["index"], held["gather"], count, HIDDEN), "gather")
            image = self.cache.slot(layer, expert)
            gate_codes = image
            gate_scales = self._at(image, GATE_UP_ROWS * (HIDDEN // 2))
            down_at = GATE_UP_ROWS * (HIDDEN // 2) + GATE_UP_ROWS * 4
            down_codes = self._at(image, down_at)
            down_scales = self._at(image, down_at + _DOWN_ROWS * (EXPERT_INTER // 2))
            check(
                self.lib.q4_gemm_i4(held["gather"], gate_codes, gate_scales, held["up"], count, GATE_UP_ROWS, HIDDEN),
                "expert up",
            )
            check(self.lib.q4_swiglu_rows(held["up"], held["mid"], count, EXPERT_INTER), "swiglu")
            check(
                self.lib.q4_gemm_i4(held["mid"], down_codes, down_scales, held["down"], count, _DOWN_ROWS, EXPERT_INTER),
                "expert down",
            )
            check(
                self.lib.q4_scatter_axpy(held["update"], held["down"], held["index"], held["scale"], count, HIDDEN),
                "expert add",
            )
        self._gemm(held["mixed"], prefix + "mlp.shared_expert.gate_proj.weight", held["shared_gate"], tokens)
        self._gemm(held["mixed"], prefix + "mlp.shared_expert.up_proj.weight", held["shared_up"], tokens)
        check(self.lib.q4_silu(held["shared_gate"], tokens * EXPERT_INTER), "shared silu")
        check(self.lib.q4_mul(held["shared_gate"], held["shared_up"], tokens * EXPERT_INTER), "shared mul")
        self._gemm(held["shared_gate"], prefix + "mlp.shared_expert.down_proj.weight", held["down"], tokens)
        weight, offset, _shape, _dtype = self.record.weight(prefix + "mlp.shared_expert_gate.weight")
        check(
            self.lib.q4_shared_rows(held["mixed"], self._at(weight, offset), held["down"], held["update"], tokens),
            "shared scale",
        )

    def _gemm(self, source, name: str, dest, tokens: int) -> None:
        handle, offset, shape, dtype = self.record.weight(name)
        rows, inner = int(shape[0]), int(shape[1])
        if dtype == "int8":
            codes = self._at(handle, offset)
            scales = self._at(handle, offset + rows * inner)
            check(self.lib.q4_gemm_i8(source, codes, scales, dest, tokens, rows, inner), name)
            return
        check(self.lib.q4_gemm_f16(source, self._at(handle, offset), dest, tokens, rows, inner), name)

    def _head(self) -> None:
        self._read("model.language_model.hyper_connection_mixer.")
        self._linear(self.mixed, "lm_head.weight", self.logits)

    def _draw(self, sampler: dict) -> int:
        repetition = float(sampler.get("repetition_penalty") or 1.0)
        if repetition > 0.0 and repetition != 1.0:
            check(self.lib.q4_repeat(self.logits, self.repeat, repetition, VOCAB), "repeat")
        presence = float(sampler.get("presence") or sampler.get("presence_penalty") or 0.0)
        if presence:
            check(self.lib.q4_presence(self.logits, self.counts, presence, VOCAB), "presence")
        for token in sampler.get("suppress") or ():
            check(self.lib.q4_ban(self.logits, int(token)), "ban")
        temperature = float(sampler.get("temperature") or 0.0)
        if temperature <= 0.0:
            check(self.lib.q4_argmax(self.logits, self.picked, VOCAB), "argmax")
        else:
            raw_k = sampler.get("top_k")
            top_k = 32 if raw_k is None else int(raw_k)
            raw_p = sampler.get("top_p")
            top_p = 1.0 if raw_p is None else float(raw_p)
            min_p = float(sampler.get("min_p") or 0.0)
            seed = draw_seed(None, self.kv_len)
            check(
                self.lib.q4_sample(self.logits, self.picked, VOCAB, top_k, temperature, top_p, seed, min_p),
                "sample",
            )
        check(self.lib.q4_sync(), "draw")
        return struct.unpack("<i", self._download(self.picked, 4))[0]

    def _count(self, token: int) -> None:
        check(self.lib.q4_count_inc(self.counts, int(token), VOCAB), "count")

    def _linear(self, source, name: str, dest) -> None:
        handle, offset, shape, dtype = self.record.weight(name)
        rows, inner = int(shape[0]), int(shape[1])
        if dtype == "int8":
            codes = self._at(handle, offset)
            scales = self._at(handle, offset + rows * inner)
            check(self.lib.q4_gemv_i8(source, codes, scales, dest, rows, inner), name)
            return
        check(self.lib.q4_gemv_f16(source, self._at(handle, offset), dest, rows, inner), name)

    def _buf(self, nbytes: int):
        pointer = self.lib.q4_alloc(nbytes)
        if not pointer:
            message = f"device allocation of {nbytes} failed"
            raise MemoryError(message)
        self._allocs.append(pointer)
        return pointer

    def _zero(self, pointer, nbytes: int) -> None:
        check(self.lib.q4_zero(pointer, nbytes), "zero")

    def _at(self, pointer, offset: int):
        return ctypes.c_void_p(int(pointer) + int(offset))

    def _download(self, pointer, nbytes: int) -> bytes:
        host = (ctypes.c_char * nbytes)()
        check(self.lib.q4_d2h(host, pointer, nbytes), "download")
        return bytes(host)

    def _upload_bytes(self, pointer, blob: bytes | bytearray | memoryview) -> None:
        raw = bytes(blob)
        check(self.lib.q4_h2d(pointer, _host(raw), len(raw)), "upload")

    def _copy_kv(self, src, dest, old: int, new: int, count: int) -> None:
        for plane in range(KV_PLANES * 2):
            for pos in range(count):
                blob = self._download(self._at(src, (plane * old + pos) * KV_RECORD), KV_RECORD)
                check(
                    self.lib.q4_h2d(self._at(dest, (plane * new + pos) * KV_RECORD), _host(blob), KV_RECORD),
                    "kv copy",
                )


def _host(blob: bytes | bytearray | memoryview):
    raw = bytes(blob)
    return (ctypes.c_char * len(raw)).from_buffer_copy(raw)


def open_engine(record: Record, kv_cache: str | None = None) -> Engine:
    return Engine(record, kv_cache)
