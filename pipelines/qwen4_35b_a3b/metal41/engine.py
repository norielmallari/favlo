"""Metal forward. Prefill is a chunk of matmul2d. Decode stays a GEMV.

The vocabulary projection is that GEMV.
"""

from __future__ import annotations

import array
import ctypes
import os

import Metal
import numpy as np
import objc

from favlo.memory import bind
from favlo.memory import memory as weights
from qwen4_35b_a3b.metal41.device import Library
from qwen4_35b_a3b.metal41.firing import RouteScratch
from qwen4_35b_a3b.portable.context import (
    CONTEXT_STEP,
    context_target,
    kv_bytes,
    ngram_cache_budget,
)
from qwen4_35b_a3b.portable.kv import cache_bytes, kv_mode, record_bytes
from qwen4_35b_a3b.portable.layout import RowCache, read_rows
from qwen4_35b_a3b.portable.record import Record
from qwen4_35b_a3b.portable.sampling import draw_seed

_HIDDEN = 2048
_GROUP_ACT = 8 * 32 * 512 * 2
_GROUP_OUT = 8 * 32 * 2048 * 4
_HEAD = 256
_VOCAB = 248320
_EXPERTS = 256
_LAYERS = 40
_EOS = 248044


def _size(width: int, height: int = 1):
    return Metal.MTLSizeMake(width, height, 1)


class Engine:
    def __init__(self, record: Record, kv_cache: str | None = None) -> None:
        self.record = record
        self.kv_cache = kv_mode(kv_cache)
        self.kv_record = record_bytes(self.kv_cache)
        self.owner = record.owner
        self.lib = Library()
        self.tensors = {
            item["name"]: item
            for group in ("resident", "vision", "mtp")
            for item in record.manifest[group]["tensors"]
        }
        root = record.root / "experts"
        self.widths = np.fromfile(root / "widths.bin", dtype=np.uint8)
        self.pure_fp4 = bool(self.widths.size) and bool(np.all(self.widths == 4))
        self.offsets = np.fromfile(root / "offsets.bin", dtype=np.uint64)
        self.table = None
        self._widths_at = int(self.offsets.nbytes)
        self.held: list = []
        self.half = self._buf(8192 * 2)
        self.token_id = self._buf(4)
        self.wide = self._buf(8192 * 2)
        self.extra = self._buf(8192 * 2)
        self.streams = self._buf(4 * _HIDDEN * 2)
        self.qkv = self._buf(8192 * 2)
        self.query = self._buf(4096 * 2)
        self.keyr = self._buf(4096 * 2)
        self.gate = self._buf(4096 * 2)
        self.proj_a = self._buf(64)
        self.proj_b = self._buf(64)
        self.alpha = self._buf(32 * 4)
        self.beta = self._buf(32 * 4)
        self.scales4 = self._buf(16)
        self.kpart = self._buf(256 * 32 * 4)
        self.pack = self._buf(512)
        self.table = self._buf(self._widths_at + int(self.widths.nbytes))
        weights.store(self.table, 0, np.ascontiguousarray(self.offsets).tobytes())
        weights.store(self.table, self._widths_at, np.ascontiguousarray(self.widths).tobytes())
        self.pad = self._buf(64 * 8192 * 2)
        self.floats = self._buf(64 * _VOCAB * 4)
        self.gdn = self._buf(30 * 32 * 128 * 128 * 4, zero=True)
        self.conv = self._buf(30 * 3 * 8192 * 2, zero=True)
        self.ple_hist = self._buf(9 * 8192 * 2, zero=True)
        self.ngram_stride = int(record.ngram_stride)
        self.ngram_raw = self._buf(16 * self.ngram_stride)
        room = weights.room()
        self.ngram_cache = RowCache(ngram_cache_budget(room, CONTEXT_STEP), stride=self.ngram_stride)
        self.ctx = CONTEXT_STEP
        self.kv = self._buf(cache_bytes(self.kv_cache, self.ctx), zero=True)
        self.mtp_kv = self._buf(self._mtp_bytes(self.ctx), zero=True)
        self.mtp_state = self._buf(8192 * 2)
        self.mtp_embed = self._buf(_HIDDEN * 2)
        self.mtp_pos = 0
        self.mtp_depth = 0
        self.drafts: list[int] = []
        self._draft_count = 0
        self.draft_ids = self._buf(16 * 4)
        self.kv_len = 0
        self.tokens: list[int] = []
        self.past = [_EOS, _EOS]
        self.rows: dict[int, int] = {}
        self.counts = self._buf(_VOCAB * 4, zero=True)
        self.repeat = self._buf(_VOCAB * 4, zero=True)
        self.picked = self._buf(4)
        self.sample_v = self._buf(256 * 4)
        self.sample_i = self._buf(256 * 4)
        self.command = None
        self.encoder = None
        self.pipe_fence = None
        self.pipe_hold: list = []
        self.live: list = []
        self.piped = False
        self.layer0_hold: list = []
        self.finish_hold: list = []
        self.resume_at: int | None = None
        self.queued_token: int | None = None
        self._ngram_job = None
        self.sample_at = 0
        self.hash = record.manifest.get("hash") or {}
        self.vision_rows: dict[int, bytes] = {}
        self.routes = RouteScratch(_LAYERS, _EXPERTS)
        self._route_hist_planes = (
            self._buf(2 * _LAYERS * _EXPERTS * 4, zero=True),
            self._buf(2 * _LAYERS * _EXPERTS * 4, zero=True),
        )
        self._route_token_planes = (self._buf(8, zero=True), self._buf(8, zero=True))
        self._route_plane = 0
        self._route_hist = self._route_hist_planes[0]
        self._route_tokens = self._route_token_planes[0]

    def _buf(self, nbytes: int, *, zero: bool = False):
        return weights.allocate(max(nbytes, 16), owner=self.owner, storage="shared", zero=zero)

    def _fp8(self, name: str) -> bool:
        return self.tensors[name].get("dtype") == "fp8"

    def _fp4(self, name: str) -> bool:
        return self.tensors[name].get("dtype") == "fp4"

    def weight(self, name: str):
        item = self.tensors[name]
        handle = self.record.resident
        if name.startswith("model.visual.") or name.startswith("visual."):
            handle = self.record.vision()
        elif name.startswith("mtp."):
            handle = self.record.mtp()
        return handle, int(item["offset"]), [int(part) for part in item["shape"]]

    def prefill(
        self,
        ids: list[int],
        vision: dict[int, bytes] | None = None,
        progress=None,
        *,
        start: int = 0,
    ) -> None:
        self._abandon_pipe()
        self.vision_rows = vision or {}
        if start <= 0:
            self.kv_len = 0
            self.tokens = []
            self.past = [_EOS, _EOS]
            weights.zero(self.gdn, 0, weights.nbytes(self.gdn))
            weights.zero(self.conv, 0, weights.nbytes(self.conv))
            weights.zero(self.ple_hist, 0, weights.nbytes(self.ple_hist))
            start = 0
        self.mtp_pos = 0
        weights.zero(self.mtp_kv, 0, weights.nbytes(self.mtp_kv))
        self.ensure(start + len(ids))
        from qwen4_35b_a3b.metal41.chunk import prefill_ids

        prefill_ids(self, ids, progress, start)

    def ensure(self, length: int) -> None:
        """Widen the half cache until ``length`` positions fit."""
        need = int(length)
        if need <= self.ctx:
            return
        target = context_target(need, self.ctx)
        new_bytes = cache_bytes(self.kv_cache, target)
        fitted = weights.resident_bytes(new_bytes)
        if fitted > weights.room() or fitted > weights.resident_room():
            message = f"prompt length {need} does not fit the memory budget"
            raise RuntimeError(message)
        self._settle_kv()
        fresh = self._buf(new_bytes, zero=True)
        count = min(self.kv_len, self.ctx)
        if count:
            self._copy_planes(self.kv, fresh, 40, self.ctx, target, count)
        weights.release(self.kv)
        self.kv = fresh
        previous = self.ctx
        self.ctx = target
        self._grow_mtp(previous, target)

    def _settle_kv(self) -> None:
        """Retire a committed command that still reads the key cache."""
        from qwen4_35b_a3b.metal41.chunk import _drain

        _drain(self)
        self._release(self.pipe_hold)
        self._release(self.live)

    def _release(self, items: list) -> None:
        """Wait every buffer, then retire it. A fence stays until that wait returns."""
        pending = list(items)
        items.clear()
        for item in pending:
            item[0].waitUntilCompleted()
        for item in pending:
            command = item[0]
            held = item[1] if len(item) > 1 else None
            status = int(command.status())
            error = command.error()
            weights.retire(command)
            if isinstance(held, list):
                held.clear()
            if status != 4:
                message = f"command status {status} {error}"
                raise RuntimeError(message)

    def decode(self, token: int, sampler: dict, follow: bool = False) -> int:
        self._count(token)
        if self.resume_at is not None:
            if int(token) != int(self.queued_token):
                if self.command is None:
                    message = "staged token was already applied"
                    raise RuntimeError(message)
                self._drop_uncommitted()
            else:
                return self._resume(sampler, follow)
        if not self.piped:
            self._forward(token, sampler, follow)
            return int(self.queued_token)
        self._begin()
        self.encoder.waitForFence_(self.pipe_fence)
        self.held.append(self.pipe_fence)
        self._encode_sample(sampler)
        return self._queue_next()

    def first(self, sampler: dict, follow: bool = False) -> int:
        """Sample the first token. It stays out of the cache until ``decode``."""
        self._abandon_pipe()
        self._begin()
        self.sample_at = self.kv_len
        self._encode_sample(sampler)
        if int(self.mtp_depth or 0) > 0:
            self._draft_after_sample(self.kv_len)
            self._finish()
            self._take_drafts()
            self._release(self.live)
            return self._picked()
        self._stage_next(self.kv_len)
        self._take_drafts()
        if follow and self.resume_at is not None:
            self.tokens.append(int(self.queued_token))
            self._start_ngram()
        self.finish_hold = self.live
        self.live = []
        return int(self.queued_token)

    def begin_staged(self) -> None:
        """Commit the next token's first layer. The host gap overlaps that layer."""
        if self.command is None or self.resume_at is None:
            return
        self._release(self.layer0_hold)
        weights.handoff(self.encoder, self.command)
        self.encoder.endEncoding()
        command = self.command
        held = self.held
        self.command = None
        self.encoder = None
        self.held = []
        command.commit()
        self.layer0_hold.append((command, held))

    def finish_turn(self) -> None:
        """Drop an uncommitted draw and retire the buffers the turn left in flight."""
        self._drop_uncommitted()
        self._join_ngram()
        self._release(self.layer0_hold)
        self._release(self.finish_hold)
        self._release(self.live)
        self.queued_token = None

    def _drop_uncommitted(self) -> None:
        if self.resume_at is None or self.command is None:
            self.resume_at = None
            return
        self.encoder.endEncoding()
        weights.retire(self.command)
        self.command = None
        self.encoder = None
        self.held = []
        self.resume_at = None

    def _join_ngram(self) -> None:
        job = self._ngram_job
        if job is None:
            return
        job[0].join()
        self._ngram_job = None

    def _abandon_pipe(self) -> None:
        self.pipe_fence = None
        self.piped = False
        self._drop_uncommitted()
        self._join_ngram()
        self._release(self.pipe_hold)
        self._release(self.layer0_hold)
        self._release(self.finish_hold)
        self._release(self.live)
        self.queued_token = None

    def _begin(self) -> None:
        self.command, self.encoder = self.lib.encode()

    def _handoff(self) -> None:
        """One encoder keeps the layer. Tracked buffers order the reads."""
        return

    def _finish(self) -> None:
        self.encoder.endEncoding()
        command = self.command
        self.command = None
        self.encoder = None
        command.commit()
        command.waitUntilCompleted()
        status = int(command.status())
        error = command.error()
        weights.retire(command)
        self.held.clear()
        if status != 4:
            message = f"command status {status} {error}"
            raise RuntimeError(message)

    def _kick(self) -> None:
        """Commit this layer. The next layer's first bind waits on the shared fence."""
        weights.handoff(self.encoder, self.command)
        self.encoder.endEncoding()
        self.command.commit()
        self.live.append((self.command, self.held))
        self.held = []
        self.command, self.encoder = self.lib.encode()

    def _forward(self, token: int, sampler: dict, follow: bool) -> None:
        with objc.autorelease_pool():
            self._forward_token(token, sampler, follow)

    def _forward_token(self, token: int, sampler: dict, follow: bool) -> None:
        self._run_token(token)
        self._encode_sample(sampler)
        if int(self.mtp_depth or 0) > 0:
            self._draft_after_sample(self.kv_len + 1)
            self._finish()
            self._take_drafts()
            self._release(self.live)
            self.past = [self.past[-1], int(token)]
            self.kv_len += 1
            self.resume_at = None
            self.queued_token = self._picked()
            return
        self._stage_next(self.kv_len + 1)
        self._take_drafts()
        self._finish_book(int(token), follow)

    def _resume(self, sampler: dict, follow: bool) -> int:
        current = int(self.queued_token)
        self.begin_staged()
        self._release(self.finish_hold)
        if self._ngram_job is None:
            if not self.tokens or self.tokens[-1] != current:
                self.tokens.append(current)
            self._start_ngram()
        self._begin()
        self.sample_at = self.kv_len
        for layer in range(int(self.resume_at), _LAYERS):
            self._layer(layer)
        self._head()
        self._encode_sample(sampler)
        self._stage_next(self.kv_len + 1)
        self._take_drafts()
        self._finish_book(current, follow)
        return int(self.queued_token)

    def _stage_next(self, pos: int) -> None:
        """Encode the next token's first layer from the device id, and leave it uncommitted.

        The host commits that layer only when it will apply the id, and it does
        so before detokenizing, so the gap overlaps the GPU. A draw the host may
        reject stays uncommitted and out of the cache.
        """
        if pos + 1 > self.ctx:
            self.ensure(pos + 1)
        self._copy_u32(self.picked, self.token_id, 1)
        weights.handoff(self.encoder, self.command)
        self.encoder.endEncoding()
        sample = self.command
        held = self.held
        self.command = None
        self.encoder = None
        self.held = []
        sample.commit()
        self.live.append((sample, held))
        if self.vision_rows.get(pos) is not None:
            sample.waitUntilCompleted()
            self._raise_unless_done(sample)
            self.queued_token = self._picked()
            self.resume_at = None
            return
        self._begin()
        saved = self.kv_len
        self.kv_len = pos
        self._embed_from(self.token_id)
        self._threads("copy_f16", (self.half, self.streams), _HIDDEN)
        for branch in range(1, 4):
            self._threads(
                "copy_f16",
                ((self.half, 0), (self.streams, branch * _HIDDEN * 2)),
                _HIDDEN,
            )
        self._layer(0, commit=False)
        self.kv_len = saved
        self.resume_at = 1
        sample.waitUntilCompleted()
        self._raise_unless_done(sample)
        self.queued_token = self._picked()

    def _finish_book(self, token: int, follow: bool) -> None:
        self.past = [self.past[-1], int(token)]
        self.kv_len += 1
        if self.finish_hold:
            self._release(self.finish_hold)
        self.finish_hold = self.live
        self.live = []
        if follow and self.resume_at is not None:
            self.tokens.append(int(self.queued_token))
            self._start_ngram()

    def _raise_unless_done(self, command) -> None:
        status = int(command.status())
        if status != 4:
            message = f"command status {status} {command.error()}"
            raise RuntimeError(message)

    def _queue_next(self) -> int:
        """Commit the sample, queue the next token's first layer, then finish it."""
        self.ensure(self.kv_len + 1)
        self.live = []
        weights.handoff(self.encoder, self.command)
        self.encoder.endEncoding()
        sample = self.command
        sample.commit()
        self.pipe_hold.append((sample, self.held))
        self.held = []
        self._begin()
        self.sample_at = self.kv_len
        self._load_embed()
        self._layer(0)
        sample.waitUntilCompleted()
        picked = self._picked()
        self.tokens.append(picked)
        for layer in range(1, _LAYERS):
            self._layer(layer)
        self._head()
        weights.handoff(self.encoder, self.command)
        self.encoder.endEncoding()
        self.command.commit()
        self.pipe_hold.append((self.command, self.held))
        self.command = None
        self.encoder = None
        self.held = []
        self._release(self.live)
        self._release(self.pipe_hold)
        self.pipe_fence = None
        self.piped = False
        self.past = [self.past[-1], picked]
        self.kv_len += 1
        return picked

    def _load_embed(self) -> None:
        row = self.vision_rows.get(self.kv_len)
        if row is not None:
            weights.store(self.half, 0, row)
        else:
            self._embed_device()
        self._threads("copy_f16", (self.half, self.streams), _HIDDEN)
        for branch in range(1, 4):
            self._threads(
                "copy_f16",
                ((self.half, 0), (self.streams, branch * _HIDDEN * 2)),
                _HIDDEN,
            )

    def _embed_device(self) -> None:
        self._embed_from(self.picked)

    def _run_token(self, token: int) -> None:
        self.ensure(self.kv_len + 1)
        self.tokens.append(int(token))
        self.sample_at = self.kv_len
        self._start_ngram()
        self._begin()
        row = self.vision_rows.get(self.kv_len)
        if row is not None:
            weights.store(self.half, 0, row)
        else:
            self._embed(token)
        self._threads("copy_f16", (self.half, self.streams), _HIDDEN)
        for branch in range(1, 4):
            self._threads(
                "copy_f16",
                ((self.half, 0), (self.streams, branch * _HIDDEN * 2)),
                _HIDDEN,
            )
        for layer in range(_LAYERS):
            self._layer(layer)
        self._head()

    def _embed(self, token: int) -> None:
        weights.store(self.token_id, 0, int(token).to_bytes(4, "little", signed=True))
        self._embed_from(self.token_id)

    def _embed_from(self, ids) -> None:
        table, offset, shape = self.weight("model.language_model.embed_tokens.weight")
        encoder = self.encoder
        encoder.setComputePipelineState_(self.lib.pipelines["embed_f16"])
        bind(encoder, 0, table, offset)
        if isinstance(ids, tuple):
            bind(encoder, 1, ids[0], int(ids[1]))
        else:
            bind(encoder, 1, ids)
        bind(encoder, 2, self.half)
        self.lib._uints(encoder, 3, (int(shape[1]), 1), self.held)
        encoder.dispatchThreads_threadsPerThreadgroup_(_size(_HIDDEN), _size(256))

    def _copy_planes(self, src, dest, planes: int, old: int, new: int, count: int) -> None:
        """Copy ``count`` live tokens. fp8 keeps the code plane and the scale plane apart."""
        if self.kv_cache == "fp8_e4m3":
            from qwen4_35b_a3b.portable.kv import code_bytes, scale_bytes

            codes = code_bytes(count)
            scales = scale_bytes(count)
            for plane in range(planes):
                src_base = plane * old * self.kv_record
                dst_base = plane * new * self.kv_record
                weights.copy(src, src_base, dest, dst_base, codes)
                weights.copy(src, src_base + code_bytes(old), dest, dst_base + code_bytes(new), scales)
            return
        width = count * self.kv_record
        for plane in range(planes):
            weights.copy(src, plane * old * self.kv_record, dest, plane * new * self.kv_record, width)

    def _mtp_bytes(self, ctx: int) -> int:
        """One QSA slot: two kinds, two heads."""
        return 4 * int(ctx) * self.kv_record

    def _grow_mtp(self, previous: int, target: int) -> None:
        fresh = self._buf(self._mtp_bytes(target), zero=True)
        count = min(self.mtp_pos, previous)
        if count:
            self._copy_planes(self.mtp_kv, fresh, 4, previous, target, count)
        weights.release(self.mtp_kv)
        self.mtp_kv = fresh

    def _draft_after_sample(self, pos: int) -> None:
        """Draft on the open sample buffer. The host reads the ids after the wait."""
        depth = min(int(self.mtp_depth or 0), 16)
        self._draft_count = 0
        if depth < 1 or self.encoder is None:
            return
        self._copy_u32(self.picked, self.token_id, 1)
        self._copy(self.streams, self.mtp_state, 8192)
        self._kick()
        for step in range(depth):
            self._mtp_project(self.token_id if step == 0 else self.picked)
            self._mtp_layer(int(pos) + step)
            self._copy(self.streams, self.mtp_state, 8192)
            self._head("mtp.hyper_connection_mixer.")
            self._encode_sample({"temperature": 0.0})
            self._copy_u32(self.picked, (self.draft_ids, step * 4), 1)
            if step + 1 < depth:
                self._kick()
        self._copy_u32(self.token_id, self.picked, 1)
        self._draft_count = depth

    def _take_drafts(self) -> None:
        count = int(self._draft_count)
        self._draft_count = 0
        if count < 1:
            self.drafts = []
            return
        raw = weights.load(self.draft_ids, 0, count * 4)
        self.drafts = [int.from_bytes(raw[index * 4 : index * 4 + 4], "little") for index in range(count)]

    def _copy_u32(self, src, dest, count: int) -> None:
        encoder = self.encoder
        encoder.setComputePipelineState_(self.lib.pipelines["copy_u32"])
        if isinstance(src, tuple):
            bind(encoder, 0, src[0], int(src[1]))
        else:
            bind(encoder, 0, src)
        if isinstance(dest, tuple):
            bind(encoder, 1, dest[0], int(dest[1]))
        else:
            bind(encoder, 1, dest)
        encoder.dispatchThreads_threadsPerThreadgroup_(_size(count), _size(count))

    def _mtp_project(self, ids) -> None:
        """Each stream is ``fc_hidden`` of that slice plus the token embedding."""
        self._embed_from(ids)
        self._copy(self.half, self.mtp_embed, _HIDDEN)
        gain, gain_at, _shape = self.weight("mtp.pre_fc_norm_embedding.weight")
        self._norm(self.mtp_embed, 0, gain, gain_at, _HIDDEN)
        self._linear_from(self.half, "mtp.fc_embedding.weight")
        self._copy(self.wide, self.mtp_embed, _HIDDEN)
        gain, gain_at, _shape = self.weight("mtp.pre_fc_norm_hidden.weight")
        self._norm(self.mtp_state, 0, gain, gain_at, 8192)
        for stream in range(4):
            self._linear_from((self.half, stream * _HIDDEN * 2), "mtp.fc_hidden.weight")
            at = stream * _HIDDEN * 2
            self._copy(self.wide, (self.streams, at), _HIDDEN)
            self._add_at((self.streams, at), self.mtp_embed)

    def _mtp_layer(self, pos: int) -> None:
        prefix = "mtp.layers.0."
        mixed = self._read(prefix + "attn_hyper_connection.")
        saved = (self.kv, self.kv_len)
        self.kv = self.mtp_kv
        self.kv_len = int(pos)
        mixed = self._attention(prefix, 0, mixed)
        self.kv, self.kv_len = saved
        self._write(prefix + "attn_hyper_connection.", mixed)
        mixed = self._read(prefix + "mlp_hyper_connection.")
        mixed = self._moe(prefix, _LAYERS, mixed)
        self._write(prefix + "mlp_hyper_connection.", mixed)
        self.mtp_pos = int(pos) + 1

    def _add_at(self, dest, src) -> None:
        encoder = self.encoder
        encoder.setComputePipelineState_(self.lib.pipelines["add_f16"])
        if isinstance(dest, tuple):
            bind(encoder, 0, dest[0], int(dest[1]))
        else:
            bind(encoder, 0, dest)
        bind(encoder, 1, src)
        factor = ctypes.c_float(1.0)
        self.held.append(factor)
        encoder.setBytes_length_atIndex_(factor, 4, 2)
        encoder.dispatchThreads_threadsPerThreadgroup_(_size(_HIDDEN), _size(256))

    def _layer(self, layer: int, *, commit: bool = True) -> None:
        if os.environ.get("QWEN4_TRACE"):
            print("layer", layer, flush=True)
        prefix = f"model.language_model.layers.{layer}."
        if layer == 1:
            self._ngram()
        mixed = self._read(prefix + "attn_hyper_connection.")
        if layer % 4 == 3:
            mixed = self._attention(prefix, layer // 4, mixed)
        else:
            mixed = self._deltanet(prefix, layer - layer // 4, mixed)
        self._write(prefix + "attn_hyper_connection.", mixed)
        mixed = self._read(prefix + "mlp_hyper_connection.")
        mixed = self._moe(prefix, layer, mixed)
        self._write(prefix + "mlp_hyper_connection.", mixed)
        if commit:
            self._kick()

    def _linear(self, source, name: str):
        handle, offset, shape = self.weight(name)
        cols, inner = int(shape[0]), int(shape[1])
        self.lib.matmul(
            self.encoder,
            "matmul_f16",
            source,
            (handle, offset),
            self.floats,
            1,
            cols,
            inner,
            out_stride=cols,
            held=self.held,
        )
        self.encoder.setComputePipelineState_(self.lib.pipelines["cast_f32_f16"])
        bind(self.encoder, 0, self.floats)
        bind(self.encoder, 1, self.wide)
        self.encoder.dispatchThreads_threadsPerThreadgroup_(_size(cols), _size(256))
        return cols

    def _read(self, prefix: str):
        gain, gain_at, _shape = self.weight(prefix + "hc_norm.weight")
        self._norm4(self.streams, gain, gain_at, self.extra)
        down = self._span_linear((self.extra, 0), prefix + "input_mix_weight_down.weight")
        self._silu_div(down)
        up = self._span_linear(self.half, prefix + "input_mix_weight_up.weight")
        self._threads("sigmoid_f16", (self.wide, self.half), up)
        self._mean(up)
        return self.wide

    def _write(self, prefix: str, update) -> None:
        source = update if isinstance(update, tuple) else (update, 0)
        self._copy(source, self.keyr, _HIDDEN)
        gain, gain_at, _shape = self.weight(prefix + "hc_norm.weight")
        self._norm4(self.streams, gain, gain_at, self.extra)
        self._linear_from(self.extra, prefix + "block_inject_weight.weight")
        encoder = self.encoder
        encoder.setComputePipelineState_(self.lib.pipelines["inject_scales"])
        bind(encoder, 0, self.wide)
        bind(encoder, 1, self.scales4)
        denom = ctypes.c_float(4.0)
        self.held.append(denom)
        encoder.setBytes_length_atIndex_(denom, 4, 2)
        encoder.dispatchThreads_threadsPerThreadgroup_(_size(4), _size(4))
        self._handoff()
        encoder = self.encoder
        encoder.setComputePipelineState_(self.lib.pipelines["residual_write"])
        bind(encoder, 0, self.streams)
        bind(encoder, 1, self.keyr)
        bind(encoder, 2, self.scales4)
        width = ctypes.c_uint32(_HIDDEN)
        self.held.append(width)
        encoder.setBytes_length_atIndex_(width, 4, 3)
        encoder.dispatchThreads_threadsPerThreadgroup_(_size(4 * _HIDDEN), _size(256))

    def _gemv_batch(self, source, prefix: str, names, dests) -> bool:
        handle = None
        packed: list[int] = []
        tiles = 0
        for suffix, dest, cols_need, kind_need in names:
            full = prefix + suffix
            item_handle, offset, shape = self.weight(full)
            if handle is None:
                handle = item_handle
            elif item_handle != handle:
                return False
            cols, inner = int(shape[0]), int(shape[1])
            if inner != 2048 or cols != cols_need or cols % 32:
                return False
            kind = 0 if self._fp8(full) else 1 if self._fp4(full) else -1
            if kind < 0 or (kind_need is not None and kind != kind_need):
                return False
            stride = inner if kind == 0 else inner // 2
            packed.extend((offset, offset + cols * stride, cols, inner, stride, kind, dest, cols // 4))
            tiles += cols // 4
        words = (ctypes.c_uint32 * len(packed))(*packed)
        count = ctypes.c_uint32(len(names))
        self.held.extend((words, count))
        encoder = self.encoder
        encoder.setComputePipelineState_(self.lib.pipelines["gemv_gdn_in"])
        if isinstance(source, tuple):
            bind(encoder, 0, source[0], int(source[1]))
        else:
            bind(encoder, 0, source)
        bind(encoder, 1, handle)
        for index, dest in enumerate(dests):
            bind(encoder, 2 + index, dest)
        encoder.setBytes_length_atIndex_(words, ctypes.sizeof(words), 6)
        encoder.setBytes_length_atIndex_(count, 4, 7)
        encoder.dispatchThreadgroups_threadsPerThreadgroup_(_size(tiles), _size(32))
        return True

    def _gdn_inputs(self, source, prefix: str) -> bool:
        names = (
            ("linear_attn.in_proj_qkv.weight", 0, 8192, 0),
            ("linear_attn.in_proj_z.weight", 1, 4096, 0),
            ("linear_attn.in_proj_a.weight", 2, 32, 0),
            ("linear_attn.in_proj_b.weight", 3, 32, 0),
        )
        return self._gemv_batch(
            source, prefix, names, (self.qkv, self.gate, self.proj_a, self.proj_b)
        )

    def _deltanet(self, prefix: str, slot: int, hidden):
        origin = hidden if isinstance(hidden, tuple) else (hidden, 0)
        if not self._gdn_inputs(origin, prefix):
            self._copy(origin, (self.extra, 0), _HIDDEN)
            self._linear_from((self.extra, 0), prefix + "linear_attn.in_proj_qkv.weight")
            self._copy(self.wide, self.qkv, 8192)
            self._linear_from((self.extra, 0), prefix + "linear_attn.in_proj_z.weight")
            self._copy(self.wide, self.gate, 4096)
            self._linear_from((self.extra, 0), prefix + "linear_attn.in_proj_a.weight")
            self._copy(self.wide, self.proj_a, 32)
            self._linear_from((self.extra, 0), prefix + "linear_attn.in_proj_b.weight")
            self._copy(self.wide, self.proj_b, 32)
        self._conv_silu(prefix + "linear_attn.conv1d.weight", slot, 8192)
        self._gdn_fused(prefix, slot)
        gain, gain_at, _shape = self.weight(prefix + "linear_attn.norm.weight")
        self._norm_mul(self.half, gain, gain_at, 32, 128)
        self._threads("sigmoid_mul", (self.half, self.gate), 4096)
        self._linear_from(self.half, prefix + "linear_attn.out_proj.weight")
        return (self.wide, 0)

    def _attention(self, prefix: str, slot: int, hidden):
        origin = hidden if isinstance(hidden, tuple) else (hidden, 0)
        qkv_names = (
            ("self_attn.q_proj.weight", 0, 8192, 0),
            ("self_attn.k_proj.weight", 1, 512, 0),
            ("self_attn.v_proj.weight", 2, 512, 0),
        )
        batched = self._gemv_batch(
            origin, prefix, qkv_names, (self.qkv, self.keyr, self.half, self.wide)
        )
        if not batched:
            self._copy(origin, (self.extra, 0), _HIDDEN)
            self._linear_from((self.extra, 0), prefix + "self_attn.q_proj.weight")
            self._copy(self.wide, self.qkv, 8192)
        self._split_q()
        gain, gain_at, _shape = self.weight(prefix + "self_attn.q_norm.weight")
        self._norm_heads(self.query, gain, gain_at, 16, 256)
        self._rope(self.query, 16, 256)
        if not batched:
            self._linear_from((self.extra, 0), prefix + "self_attn.k_proj.weight")
            self._copy(self.wide, self.keyr, 512)
        gain, gain_at, _shape = self.weight(prefix + "self_attn.k_norm.weight")
        self._norm_heads(self.keyr, gain, gain_at, 2, 256)
        self._rope(self.keyr, 2, 256)
        self._store_kv(self.keyr, slot, 0)
        if not batched:
            self._linear_from((self.extra, 0), prefix + "self_attn.v_proj.weight")
            self._store_kv(self.wide, slot, 1)
        else:
            self._store_kv(self.half, slot, 1)
        self._gqa(slot)
        self._threads("sigmoid_mul", (self.half, self.gate), 4096)
        self._linear_from(self.half, prefix + "self_attn.o_proj.weight")
        return (self.wide, 0)

    def _moe(self, prefix: str, layer: int, hidden):
        origin = hidden if isinstance(hidden, tuple) else (hidden, 0)
        self._copy(origin, self.keyr, _HIDDEN)
        self._span_linear(self.keyr, prefix + "mlp.gate.weight")
        self._handoff()
        self._router8()
        self._count_routes(self.pack, layer, 1, prefill=False, stride=8)
        self._handoff()
        self._threads("zero_f16", (self.extra,), _HIDDEN)
        self._copy(self.keyr, self.pad, _HIDDEN)
        if self.pure_fp4:
            self._fp4_pure(layer, 0, 1024, _HIDDEN, 0)
            self._swiglu_experts(8, 0, 0)
            self._capture_decode_grams(layer)
            self._fp4_pure(layer, 1, _HIDDEN, 512, 32 * 512)
        else:
            self._mixed(layer, 0, 1024, _HIDDEN, 0)
            self._swiglu_experts(8, 0, 0)
            self._capture_decode_grams(layer)
            self._mixed(layer, 1, _HIDDEN, 512, 32 * 512)
        self._accumulate(8, None, 32, 0)
        self._shared_gpu(prefix, self.keyr)
        return (self.extra, 0)

    def _capture_decode_grams(self, layer: int) -> None:
        """Copy this token's hidden row and SwiGLU mid for the sampled layer."""
        grams = getattr(self, "serve_grams", None)
        if grams is None or int(getattr(grams, "layer", -1)) != int(layer) or int(layer) >= _LAYERS:
            return
        if self.encoder is None or self.command is None:
            return
        weights.handoff(self.encoder, self.command)
        self.encoder.endEncoding()
        command = self.command
        held = self.held
        self.command = None
        self.encoder = None
        self.held = []
        command.commit()
        self.live.append((command, held))
        self._release(self.live)
        ids = np.frombuffer(weights.load(self.pack, 0, 32), dtype=np.uint32).copy()
        hidden = np.frombuffer(weights.load(self.keyr, 0, _HIDDEN * 2), dtype=np.float16).astype(np.float32)
        mid = np.frombuffer(weights.load(self.pad, 0, 8 * 32 * 512 * 2), dtype=np.float16).reshape(8, 32 * 512)[:, :512]
        grams.decode(ids, hidden, mid.astype(np.float32))
        self._begin()

    def _router8(self) -> None:
        encoder = self.encoder
        encoder.setComputePipelineState_(self.lib.pipelines["router8_f16"])
        bind(encoder, 0, self.wide)
        bind(encoder, 1, self.pack, 0)
        bind(encoder, 2, self.pack, 32)
        encoder.dispatchThreadgroups_threadsPerThreadgroup_(_size(1), _size(256))

    def _mixed(self, layer: int, mode: int, cols: int, inner: int, act_stride: int) -> None:
        encoder = self.encoder
        encoder.setComputePipelineState_(self.lib.pipelines["gemv_mixed_x4"])
        bind(encoder, 0, self.pad)
        bind(encoder, 1, self.record.experts)
        bind(encoder, 2, self.table)
        bind(encoder, 3, self.table, self._widths_at)
        bind(encoder, 4, self.pack)
        bind(encoder, 5, self.floats)
        self.lib._uints(encoder, 6, (cols, inner, layer, mode, act_stride), self.held)
        encoder.dispatchThreadgroups_threadsPerThreadgroup_(_size(cols // 32, 8), _size(256))

    def _fp4_pure(self, layer: int, mode: int, cols: int, inner: int, act_stride: int) -> None:
        encoder = self.encoder
        encoder.setComputePipelineState_(self.lib.pipelines["gemv_fp4_pure"])
        bind(encoder, 0, self.pad)
        bind(encoder, 1, self.record.experts)
        bind(encoder, 2, self.table)
        bind(encoder, 3, self.pack)
        bind(encoder, 4, self.floats)
        self.lib._uints(encoder, 5, (cols, inner, layer, mode, act_stride), self.held)
        encoder.dispatchThreadgroups_threadsPerThreadgroup_(_size(cols // 32, 8), _size(256))

    def _routed_group(self, group: list[tuple[int, float]], bits: int, region: int) -> None:
        kind = "matmul_fp8_experts" if bits == 8 else "matmul_fp4_experts"
        gate_data = 2_097_152 if bits == 8 else 1_048_576
        down_data = 1_048_576 if bits == 8 else 524_288
        gate_scale = 65_536
        slots = [slot for slot, _scale in group]
        scales = array.array("f", (scale for _slot, scale in group))
        act = region * _GROUP_ACT
        out = region * _GROUP_OUT
        pack = region * 192
        self._gemm_experts(slots, kind, 0, gate_data, 1024, _HIDDEN, 0, pack, act, out)
        self._swiglu_experts(len(slots), act, out)
        self._gemm_experts(
            slots,
            kind,
            gate_data + gate_scale,
            down_data,
            _HIDDEN,
            512,
            32 * 512,
            pack + 64,
            act,
            out,
        )
        self._accumulate(len(slots), scales, pack + 128, out)

    def _gemm_experts(
        self, slots, kind, codes_at, scale_bytes, cols, inner, act_stride, pack_at, act, out
    ) -> None:
        offsets = array.array("Q", (int(self.offsets[slot]) + codes_at for slot in slots))
        weights.store(self.pack, pack_at, offsets.tobytes())
        encoder = self.encoder
        gemv = "gemv_fp8_x4_experts" if "fp8" in kind else "gemv_fp4_x4_experts"
        encoder.setComputePipelineState_(self.lib.pipelines[gemv])
        bind(encoder, 0, self.pad, act)
        bind(encoder, 1, self.record.experts)
        bind(encoder, 2, self.pack, pack_at)
        bind(encoder, 3, self.floats, out)
        self.lib._uints(encoder, 4, (cols, inner, scale_bytes, act_stride), self.held)
        encoder.dispatchThreadgroups_threadsPerThreadgroup_(
            _size(cols // 4, len(slots)),
            _size(32),
        )

    def _swiglu_experts(self, count: int, act: int, out: int) -> None:
        encoder = self.encoder
        encoder.setComputePipelineState_(self.lib.pipelines["swiglu_experts"])
        bind(encoder, 0, self.floats, out)
        bind(encoder, 1, self.pad, act)
        self.lib._uints(encoder, 2, (512, count), self.held)
        encoder.dispatchThreads_threadsPerThreadgroup_(_size(count * 512), _size(256))

    def _accumulate(self, count: int, scales: array.array | None, pack_at: int, out: int) -> None:
        if scales is not None:
            weights.store(self.pack, pack_at, scales.tobytes())
        encoder = self.encoder
        encoder.setComputePipelineState_(self.lib.pipelines["accumulate_experts"])
        bind(encoder, 0, self.extra)
        bind(encoder, 1, self.floats, out)
        bind(encoder, 2, self.pack, pack_at)
        self.lib._uints(encoder, 3, (_HIDDEN, count), self.held)
        encoder.dispatchThreads_threadsPerThreadgroup_(_size(_HIDDEN), _size(256))

    def _routed(self, hidden, slot: int) -> None:
        bits = int(self.widths[slot])
        base = int(self.offsets[slot])
        kind = "matmul_fp8" if bits == 8 else "matmul_fp4"
        gate_data = 2_097_152 if bits == 8 else 1_048_576
        down_data = 1_048_576 if bits == 8 else 524_288
        gate_scale = 65_536
        experts = self.record.experts
        self._copy(hidden, self.pad, _HIDDEN)
        self.lib.matmul(
            self.encoder,
            kind,
            self.pad,
            (experts, base),
            self.floats,
            1,
            1024,
            _HIDDEN,
            scale=(experts, base + gate_data),
            out_stride=1024,
            held=self.held,
        )
        self._cast(1024, self.wide)
        mid = ctypes.c_uint32(512)
        self.held.append(mid)
        encoder = self.encoder
        encoder.setComputePipelineState_(self.lib.pipelines["swiglu"])
        bind(encoder, 0, self.wide)
        bind(encoder, 1, self.half)
        encoder.setBytes_length_atIndex_(mid, 4, 2)
        encoder.dispatchThreads_threadsPerThreadgroup_(_size(512), _size(256))
        down_at = base + gate_data + gate_scale
        self._copy(self.half, self.pad, 512)
        self.lib.matmul(
            self.encoder,
            kind,
            self.pad,
            (experts, down_at),
            self.floats,
            1,
            _HIDDEN,
            512,
            scale=(experts, down_at + down_data),
            out_stride=_HIDDEN,
            held=self.held,
        )
        self._cast(_HIDDEN, self.half)

    def _shared_gpu(self, prefix: str, hidden) -> None:
        shared_in = (
            ("mlp.shared_expert.gate_proj.weight", 0, 512, 0),
            ("mlp.shared_expert.up_proj.weight", 1, 512, 0),
        )
        if not self._gemv_batch(hidden, prefix, shared_in, (self.gate, self.wide, self.wide, self.wide)):
            self._span_linear(hidden, prefix + "mlp.shared_expert.gate_proj.weight")
            self._threads("copy_f16", (self.wide, self.gate), 512)
            self._span_linear(hidden, prefix + "mlp.shared_expert.up_proj.weight")
        self._threads("silu_f16", (self.gate, self.half), 512)
        self._threads("mul_f16", (self.half, self.wide), 512)
        self._span_linear(self.half, prefix + "mlp.shared_expert.down_proj.weight")
        self._copy(self.wide, self.query, _HIDDEN)
        handle, offset, _shape = self.weight(prefix + "mlp.shared_expert_gate.weight")
        self._handoff()
        encoder = self.encoder
        encoder.setComputePipelineState_(self.lib.pipelines["shared_scale"])
        bind(encoder, 0, hidden)
        bind(encoder, 1, handle, offset)
        bind(encoder, 2, self.query)
        bind(encoder, 3, self.extra)
        encoder.dispatchThreadgroups_threadsPerThreadgroup_(_size(1), _size(32))

    def _start_ngram(self) -> None:
        """Read this token's n-gram rows while the host encodes the first layers."""
        import threading

        from qwen4_35b_a3b.metal41.chunk import ngram_rows

        token = self.tokens[-1]
        previous = int(self.past[-1])
        older = int(self.past[-2])
        rows = ngram_rows(self.hash, token, previous, older)
        raw = bytearray(16 * self.ngram_stride)
        worker = threading.Thread(
            target=read_rows,
            args=(self.record.ngram_fd, rows, memoryview(raw), self.ngram_cache),
            kwargs={"workers": 1, "stride": self.ngram_stride},
            daemon=True,
        )
        worker.start()
        self._ngram_job = (worker, raw)

    def _ngram(self) -> None:
        worker, raw = self._ngram_job
        self._ngram_job = None
        worker.join()
        weights.store(self.ngram_raw, 0, raw)
        prefix = "model.language_model.layers.1.ple."
        self._ngram_restore(self.ngram_raw, self.query, 1)
        self._linear_from(self.query, prefix + "value_proj.weight")
        self._copy(self.wide, self.keyr, _HIDDEN)
        self._linear_from(self.query, prefix + "key_proj.weight")
        self._copy(self.wide, self.qkv, 8192)
        self._streams_norm(self.qkv, prefix + "norm_key.weight", self.extra, 1)
        self._streams_norm(self.streams, prefix + "norm_query.weight", self.pad, 1)
        self._ple_gate(self.keyr, self.extra, self.pad, self.qkv, 1, _HIDDEN)
        self._add_count(self.streams, self.qkv, 8192, 1.0)
        self._streams_norm(self.qkv, prefix + "norm_conv.weight", self.extra, 1)
        self._ple_conv_span(self.extra, prefix + "conv1d.weight", self.half, 1)
        self._add_count(self.streams, self.half, 8192, 1.0)

    def _ngram_restore(self, raw, dst, count: int) -> None:
        encoder = self.encoder
        name = "ngram_half" if self.record.ngram_kind == "half" else "ngram_restore"
        encoder.setComputePipelineState_(self.lib.pipelines[name])
        bind(encoder, 0, raw)
        bind(encoder, 1, dst)
        span = ctypes.c_uint32(count)
        self.held.append(span)
        encoder.setBytes_length_atIndex_(span, 4, 2)
        encoder.dispatchThreads_threadsPerThreadgroup_(_size(count * _HIDDEN), _size(256))

    def _streams_norm(self, source, name: str, dest, count: int) -> None:
        gain, gain_at, _shape = self.weight(name)
        encoder = self.encoder
        encoder.setComputePipelineState_(self.lib.pipelines["rmsnorm_streams"])
        bind(encoder, 0, source)
        bind(encoder, 1, gain, gain_at)
        bind(encoder, 2, dest)
        span = ctypes.c_uint32(count)
        self.held.append(span)
        encoder.setBytes_length_atIndex_(span, 4, 3)
        encoder.dispatchThreadgroups_threadsPerThreadgroup_(_size(count), _size(256))

    def _ple_gate(self, value, key, query, dst, count: int, stride: int) -> None:
        encoder = self.encoder
        encoder.setComputePipelineState_(self.lib.pipelines["ple_gate"])
        bind(encoder, 0, value)
        bind(encoder, 1, key)
        bind(encoder, 2, query)
        bind(encoder, 3, dst)
        rows = ctypes.c_uint32(count)
        wide = ctypes.c_uint32(stride)
        self.held.extend((rows, wide))
        encoder.setBytes_length_atIndex_(rows, 4, 4)
        encoder.setBytes_length_atIndex_(wide, 4, 5)
        encoder.dispatchThreadgroups_threadsPerThreadgroup_(_size(count), _size(256))

    def _ple_conv_span(self, current, name: str, out, count: int) -> None:
        handle, offset, _shape = self.weight(name)
        encoder = self.encoder
        encoder.setComputePipelineState_(self.lib.pipelines["ple_conv_span"])
        bind(encoder, 0, current)
        bind(encoder, 1, self.ple_hist)
        bind(encoder, 2, handle, offset)
        bind(encoder, 3, out)
        span = ctypes.c_uint32(count)
        self.held.append(span)
        encoder.setBytes_length_atIndex_(span, 4, 4)
        encoder.dispatchThreads_threadsPerThreadgroup_(_size(8192), _size(256))

    def _head(self, mixer: str = "model.language_model.hyper_connection_mixer.") -> None:
        self._read(mixer)
        head, offset, shape = self.weight("lm_head.weight")
        cols, inner = int(shape[0]), int(shape[1])
        encoder = self.encoder
        bind(encoder, 0, self.wide)
        if self._fp8("lm_head.weight"):
            encoder.setComputePipelineState_(self.lib.pipelines["gemv_fp8_f32"])
            bind(encoder, 1, head, offset)
            bind(encoder, 2, head, offset + cols * inner)
            bind(encoder, 3, self.floats)
            self.lib._uints(encoder, 4, (inner,), self.held)
            encoder.dispatchThreadgroups_threadsPerThreadgroup_(_size(cols // 4), _size(32))
            return
        encoder.setComputePipelineState_(self.lib.pipelines["gemv_f32"])
        bind(encoder, 1, head, offset)
        bind(encoder, 2, self.floats)
        self.lib._uints(encoder, 3, (inner,), self.held)
        encoder.dispatchThreadgroups_threadsPerThreadgroup_(_size(cols), _size(32))

    def _span_linear(self, source, name: str) -> int:
        return self._linear_from(source, name)

    def _linear_from(self, source, name: str) -> int:
        handle, offset, shape = self.weight(name)
        cols, inner = int(shape[0]), int(shape[1])
        if self._fp4(name):
            message = f"{name} is fp4"
            raise RuntimeError(message)
        if self._fp8(name) and cols % 4 == 0 and inner % 4 == 0 and inner <= 512:
            encoder = self.encoder
            encoder.setComputePipelineState_(self.lib.pipelines["gemv_fp8_short"])
            if isinstance(source, tuple):
                bind(encoder, 0, source[0], int(source[1]))
            else:
                bind(encoder, 0, source)
            bind(encoder, 1, handle, offset)
            bind(encoder, 2, handle, offset + cols * inner)
            bind(encoder, 3, self.wide)
            self.lib._uints(encoder, 4, (inner,), self.held)
            encoder.dispatchThreadgroups_threadsPerThreadgroup_(_size(cols // 4), _size(32))
            return cols
        if self._fp8(name) and cols % 4 == 0:
            parts = 0
            if inner >= 8192 and inner % 32 == 0 and 4 < cols <= 32:
                parts = 32
            elif inner >= 8192 and inner % 16 == 0 and cols <= 256:
                parts = 8
            if parts:
                self._gemv_split(source, handle, offset, cols, inner, parts)
                return cols
            encoder = self.encoder
            encoder.setComputePipelineState_(self.lib.pipelines["gemv_fp8_half"])
            if isinstance(source, tuple):
                bind(encoder, 0, source[0], int(source[1]))
            else:
                bind(encoder, 0, source)
            bind(encoder, 1, handle, offset)
            bind(encoder, 2, handle, offset + cols * inner)
            bind(encoder, 3, self.wide)
            self.lib._uints(encoder, 4, (inner, cols), self.held)
            encoder.dispatchThreadgroups_threadsPerThreadgroup_(
                _size((cols + 31) // 32), _size(256)
            )
            return cols
        if cols <= 8192 and inner % 4 == 0:
            encoder = self.encoder
            encoder.setComputePipelineState_(self.lib.pipelines["gemv_f16"])
            if isinstance(source, tuple):
                bind(encoder, 0, source[0], int(source[1]))
            else:
                bind(encoder, 0, source)
            bind(encoder, 1, handle, offset)
            bind(encoder, 2, self.wide)
            self.lib._uints(encoder, 3, (inner,), self.held)
            encoder.dispatchThreadgroups_threadsPerThreadgroup_(_size(cols), _size(32))
            return cols
        self._copy(source, self.pad, inner)
        self.lib.matmul(
            self.encoder,
            "matmul_f16",
            self.pad,
            (handle, offset),
            self.floats,
            1,
            cols,
            inner,
            out_stride=cols,
            held=self.held,
        )
        self._cast(cols, self.wide)
        return cols

    def _gemv_split(self, source, handle, offset: int, cols: int, inner: int, parts: int) -> None:
        plan = (ctypes.c_uint32 * 2)(inner, parts)
        count = ctypes.c_uint32(parts)
        self.held.extend((plan, count))
        encoder = self.encoder
        encoder.setComputePipelineState_(self.lib.pipelines["gemv_fp8_part"])
        if isinstance(source, tuple):
            bind(encoder, 0, source[0], int(source[1]))
        else:
            bind(encoder, 0, source)
        bind(encoder, 1, handle, offset)
        bind(encoder, 2, handle, offset + cols * inner)
        bind(encoder, 3, self.kpart)
        encoder.setBytes_length_atIndex_(plan, 8, 4)
        encoder.dispatchThreadgroups_threadsPerThreadgroup_(_size(cols // 4, parts), _size(32))
        self._handoff()
        encoder = self.encoder
        encoder.setComputePipelineState_(self.lib.pipelines["gemv_fp8_reduce"])
        bind(encoder, 0, self.kpart)
        bind(encoder, 1, self.wide)
        encoder.setBytes_length_atIndex_(count, 4, 2)
        encoder.dispatchThreads_threadsPerThreadgroup_(_size(cols), _size(min(cols, 256)))

    def _cast(self, count: int, dest) -> None:
        self.encoder.setComputePipelineState_(self.lib.pipelines["cast_f32_f16"])
        bind(self.encoder, 0, self.floats)
        if isinstance(dest, tuple):
            bind(self.encoder, 1, dest[0], dest[1])
        else:
            bind(self.encoder, 1, dest)
        self.encoder.dispatchThreads_threadsPerThreadgroup_(_size(count), _size(256))

    def _norm4(self, source, gain, gain_at: int, dest) -> None:
        encoder = self.encoder
        encoder.setComputePipelineState_(self.lib.pipelines["rmsnorm4"])
        bind(encoder, 0, source)
        bind(encoder, 1, gain, gain_at)
        bind(encoder, 2, dest)
        span = ctypes.c_uint32(_HIDDEN)
        eps = ctypes.c_float(1e-6)
        self.held.extend((span, eps))
        encoder.setBytes_length_atIndex_(span, 4, 3)
        encoder.setBytes_length_atIndex_(eps, 4, 4)
        encoder.dispatchThreadgroups_threadsPerThreadgroup_(_size(4), _size(256))

    def _norm(self, source, source_at: int, gain, gain_at: int, width: int = _HIDDEN) -> None:
        encoder = self.encoder
        encoder.setComputePipelineState_(self.lib.pipelines["rmsnorm_f16"])
        bind(encoder, 0, source, source_at)
        bind(encoder, 1, gain, gain_at)
        bind(encoder, 2, self.half)
        span = ctypes.c_uint32(width)
        eps = ctypes.c_float(1e-6)
        self.held.extend((span, eps))
        encoder.setBytes_length_atIndex_(span, 4, 3)
        encoder.setBytes_length_atIndex_(eps, 4, 4)
        encoder.dispatchThreadgroups_threadsPerThreadgroup_(_size(1), _size(256))

    def _count_routes(
        self, ids, layer: int, tokens: int, *, prefill: bool, stride: int
    ) -> None:
        """Add this layer's router ids into the active histogram."""
        hist = getattr(self, "_route_hist", None)
        if hist is None or self.encoder is None or tokens < 1 or int(layer) >= _LAYERS:
            return
        slot = 0 if prefill else 1
        hist_at = (slot * _LAYERS + int(layer)) * _EXPERTS * 4
        encoder = self.encoder
        encoder.setComputePipelineState_(self.lib.pipelines["count_routes"])
        if isinstance(ids, tuple):
            bind(encoder, 0, ids[0], int(ids[1]))
        else:
            bind(encoder, 0, ids)
        bind(encoder, 1, hist, hist_at)
        bind(encoder, 2, self._route_tokens, slot * 4)
        self.lib._uints(
            encoder,
            3,
            (int(tokens), int(stride), 8, 1 if int(layer) == 0 else 0),
            self.held,
        )
        width = max(int(tokens) * 8, 1)
        encoder.dispatchThreadgroups_threadsPerThreadgroup_(
            _size((width + 255) // 256),
            _size(256),
        )

    def _bind_route_plane(self, plane: int) -> None:
        planes = getattr(self, "_route_hist_planes", None)
        tokens = getattr(self, "_route_token_planes", None)
        if planes is None or tokens is None:
            return
        index = 0 if int(plane) % 2 == 0 else 1
        self._route_plane = index
        self._route_hist = planes[index]
        self._route_tokens = tokens[index]

    def _clear_route_hist(self, plane: int | None = None) -> None:
        planes = getattr(self, "_route_hist_planes", None)
        tokens = getattr(self, "_route_token_planes", None)
        if planes is None or tokens is None:
            return
        index = self._route_plane if plane is None else (0 if int(plane) % 2 == 0 else 1)
        weights.zero(planes[index], 0, 2 * _LAYERS * _EXPERTS * 4)
        weights.zero(tokens[index], 0, 8)

    def _pull_route_hist(self, plane: int | None = None) -> None:
        """Copy one histogram plane into the request scratch."""
        routes = getattr(self, "routes", None)
        planes = getattr(self, "_route_hist_planes", None)
        tokens = getattr(self, "_route_token_planes", None)
        if routes is None or planes is None or tokens is None:
            return
        index = self._route_plane if plane is None else (0 if int(plane) % 2 == 0 else 1)
        counts = np.frombuffer(
            weights.load(planes[index], 0, 2 * _LAYERS * _EXPERTS * 4),
            dtype=np.uint32,
        )
        words = np.frombuffer(weights.load(tokens[index], 0, 8), dtype=np.uint32)
        routes.prefill = counts[: _LAYERS * _EXPERTS].reshape(_LAYERS, _EXPERTS).copy()
        routes.decode = counts[_LAYERS * _EXPERTS :].reshape(_LAYERS, _EXPERTS).copy()
        routes.prefill_tokens = int(words[0])
        routes.decode_tokens = int(words[1])

    def _threads(self, name: str, buffers, count: int) -> None:
        encoder = self.encoder
        encoder.setComputePipelineState_(self.lib.pipelines[name])
        for index, item in enumerate(buffers):
            if isinstance(item, tuple):
                bind(encoder, index, item[0], int(item[1]))
            else:
                bind(encoder, index, item)
        encoder.dispatchThreads_threadsPerThreadgroup_(_size(count), _size(256))

    def _add(self, dest, src, scale: float) -> None:
        encoder = self.encoder
        encoder.setComputePipelineState_(self.lib.pipelines["add_f16"])
        bind(encoder, 0, dest)
        if isinstance(src, tuple):
            bind(encoder, 1, src[0], src[1])
        else:
            bind(encoder, 1, src)
        factor = ctypes.c_float(scale)
        self.held.append(factor)
        encoder.setBytes_length_atIndex_(factor, 4, 2)
        encoder.dispatchThreads_threadsPerThreadgroup_(_size(_HIDDEN), _size(256))

    def _conv_silu(self, name: str, slot: int, width: int) -> None:
        handle, offset, _shape = self.weight(name)
        encoder = self.encoder
        encoder.setComputePipelineState_(self.lib.pipelines["conv_silu"])
        bind(encoder, 0, self.qkv)
        bind(encoder, 1, self.conv, slot * 3 * width * 2)
        bind(encoder, 2, handle, offset)
        span = ctypes.c_uint32(width)
        self.held.append(span)
        encoder.setBytes_length_atIndex_(span, 4, 3)
        encoder.dispatchThreads_threadsPerThreadgroup_(_size(width), _size(256))

    def _conv(self, name: str, slot: int, width: int) -> None:
        handle, offset, _shape = self.weight(name)
        history = slot * 3 * width * 2
        encoder = self.encoder
        encoder.setComputePipelineState_(self.lib.pipelines["conv4"])
        bind(encoder, 0, self.qkv)
        bind(encoder, 1, self.conv, history)
        bind(encoder, 2, handle, offset)
        bind(encoder, 3, self.extra)
        span = ctypes.c_uint32(width)
        self.held.append(span)
        encoder.setBytes_length_atIndex_(span, 4, 4)
        encoder.dispatchThreads_threadsPerThreadgroup_(_size(width), _size(256))

    def _gdn_fused(self, prefix: str, slot: int) -> None:
        log_a, log_at, _shape = self.weight(prefix + "linear_attn.A_log")
        bias, bias_at, _shape = self.weight(prefix + "linear_attn.dt_bias")
        encoder = self.encoder
        encoder.setComputePipelineState_(self.lib.pipelines["gdn_fused"])
        bind(encoder, 0, self.gdn)
        bind(encoder, 1, self.qkv)
        bind(encoder, 2, self.proj_a)
        bind(encoder, 3, self.proj_b)
        bind(encoder, 4, log_a, log_at)
        bind(encoder, 5, bias, bias_at)
        bind(encoder, 6, self.half)
        self.lib._uints(encoder, 7, (slot,), self.held)
        encoder.dispatchThreadgroups_threadsPerThreadgroup_(_size(128, 32), _size(32))

    def _gdn_heads(self, slot: int) -> None:
        encoder = self.encoder
        encoder.setComputePipelineState_(self.lib.pipelines["gdn_token"])
        bind(encoder, 0, self.gdn)
        bind(encoder, 1, self.query)
        bind(encoder, 2, self.keyr)
        bind(encoder, 3, self.qkv, 4096 * 2)
        bind(encoder, 4, self.alpha)
        bind(encoder, 5, self.beta)
        bind(encoder, 6, self.half)
        self.lib._uints(encoder, 7, (slot,), self.held)
        encoder.dispatchThreadgroups_threadsPerThreadgroup_(_size(128, 32), _size(32))

    def _store_kv(self, source, slot: int, kind: int) -> None:
        origin = source if isinstance(source, tuple) else (source, 0)
        if self.kv_cache == "fp8_e4m3":
            from qwen4_35b_a3b.metal41.chunk import _groups

            _groups(
                self,
                "store_kv_fp8",
                (origin, self.kv),
                (slot, kind, self.kv_len, 1, self.ctx),
                16,
                32,
            )
            return
        for head in range(2):
            dest = (((slot * 2 + kind) * 2 + head) * self.ctx + self.kv_len) * _HEAD * 2
            self._copy((origin[0], origin[1] + head * _HEAD * 2), (self.kv, dest), _HEAD)

    def _gqa(self, slot: int) -> None:
        tokens = self.kv_len + 1
        span = 256
        splits = (tokens + span - 1) // span
        encoder = self.encoder
        name = "attend_split_fp8" if self.kv_cache == "fp8_e4m3" else "attend_split"
        encoder.setComputePipelineState_(self.lib.pipelines[name])
        bind(encoder, 0, self.query)
        bind(encoder, 1, self.kv)
        bind(encoder, 2, self.floats)
        self.lib._uints(encoder, 3, (tokens, slot, self.ctx, span), self.held)
        encoder.dispatchThreadgroups_threadsPerThreadgroup_(_size(splits, 2), _size(256))
        encoder.setComputePipelineState_(self.lib.pipelines["attend_combine"])
        bind(encoder, 0, self.floats)
        bind(encoder, 1, self.half)
        self.lib._uints(encoder, 2, (splits,), self.held)
        encoder.dispatchThreadgroups_threadsPerThreadgroup_(_size(16), _size(32))

    def _copy(self, src, dest, count: int) -> None:
        if count % 4 == 0:
            encoder = self.encoder
            encoder.setComputePipelineState_(self.lib.pipelines["copy_f16x4"])
            for index, item in enumerate((src, dest)):
                if isinstance(item, tuple):
                    bind(encoder, index, item[0], int(item[1]))
                else:
                    bind(encoder, index, item)
            encoder.dispatchThreads_threadsPerThreadgroup_(_size(count // 4), _size(256))
            return
        self._threads("copy_f16", (src, dest), count)

    def _rope(self, data, heads: int, stride: int) -> None:
        encoder = self.encoder
        encoder.setComputePipelineState_(self.lib.pipelines["rope_neo"])
        bind(encoder, 0, data)
        values = (
            ctypes.c_uint32(stride),
            ctypes.c_uint32(64),
            ctypes.c_uint32(self.kv_len),
            ctypes.c_float(1e7),
        )
        self.held.extend(values)
        for index, value in enumerate(values):
            encoder.setBytes_length_atIndex_(value, 4, 1 + index)
        encoder.dispatchThreads_threadsPerThreadgroup_(_size(heads * 32), _size(64))

    def _mean(self, count: int) -> None:
        encoder = self.encoder
        encoder.setComputePipelineState_(self.lib.pipelines["mean_gated"])
        bind(encoder, 0, self.extra)
        bind(encoder, 1, self.half)
        bind(encoder, 2, self.wide)
        span = ctypes.c_uint32(_HIDDEN)
        self.held.append(span)
        encoder.setBytes_length_atIndex_(span, 4, 3)
        encoder.dispatchThreads_threadsPerThreadgroup_(_size(count), _size(256))

    def _silu_div(self, count: int) -> None:
        encoder = self.encoder
        encoder.setComputePipelineState_(self.lib.pipelines["silu_div"])
        bind(encoder, 0, self.wide)
        bind(encoder, 1, self.half)
        denom = ctypes.c_float(4.0)
        self.held.append(denom)
        encoder.setBytes_length_atIndex_(denom, 4, 2)
        encoder.dispatchThreads_threadsPerThreadgroup_(_size(count), _size(256))

    def _roll(self, current, slot: int, width: int) -> None:
        encoder = self.encoder
        encoder.setComputePipelineState_(self.lib.pipelines["conv_roll"])
        bind(encoder, 0, current)
        bind(encoder, 1, self.conv, slot * 3 * width * 2)
        span = ctypes.c_uint32(width)
        self.held.append(span)
        encoder.setBytes_length_atIndex_(span, 4, 2)
        encoder.dispatchThreads_threadsPerThreadgroup_(_size(width), _size(256))

    def _gates(self, prefix: str) -> None:
        log_a, log_at, _shape = self.weight(prefix + "linear_attn.A_log")
        bias, bias_at, _shape = self.weight(prefix + "linear_attn.dt_bias")
        encoder = self.encoder
        encoder.setComputePipelineState_(self.lib.pipelines["gdn_gates"])
        bind(encoder, 0, self.proj_a)
        bind(encoder, 1, self.proj_b)
        bind(encoder, 2, log_a, log_at)
        bind(encoder, 3, bias, bias_at)
        bind(encoder, 4, self.alpha)
        bind(encoder, 5, self.beta)
        encoder.dispatchThreads_threadsPerThreadgroup_(_size(32), _size(32))

    def _l2(self, data, heads: int, dim: int, extra: float) -> None:
        encoder = self.encoder
        encoder.setComputePipelineState_(self.lib.pipelines["l2_heads"])
        if isinstance(data, tuple):
            bind(encoder, 0, data[0], data[1])
        else:
            bind(encoder, 0, data)
        values = (ctypes.c_uint32(dim), ctypes.c_float(extra), ctypes.c_float(1e-6))
        self.held.extend(values)
        for index, value in enumerate(values):
            encoder.setBytes_length_atIndex_(value, 4, 1 + index)
        encoder.dispatchThreadgroups_threadsPerThreadgroup_(_size(heads), _size(128))

    def _repeat(self, src, dest, dim: int, copies: int, heads: int) -> None:
        encoder = self.encoder
        encoder.setComputePipelineState_(self.lib.pipelines["repeat_heads"])
        if isinstance(src, tuple):
            bind(encoder, 0, src[0], src[1])
        else:
            bind(encoder, 0, src)
        bind(encoder, 1, dest)
        values = (ctypes.c_uint32(dim), ctypes.c_uint32(copies))
        self.held.extend(values)
        encoder.setBytes_length_atIndex_(values[0], 4, 2)
        encoder.setBytes_length_atIndex_(values[1], 4, 3)
        encoder.dispatchThreads_threadsPerThreadgroup_(_size(heads * dim), _size(256))

    def _split_q(self) -> None:
        encoder = self.encoder
        encoder.setComputePipelineState_(self.lib.pipelines["split_q_gate"])
        bind(encoder, 0, self.qkv)
        bind(encoder, 1, self.query)
        bind(encoder, 2, self.gate)
        heads = ctypes.c_uint32(16)
        self.held.append(heads)
        encoder.setBytes_length_atIndex_(heads, 4, 3)
        encoder.dispatchThreads_threadsPerThreadgroup_(_size(16 * 256), _size(256))

    def _norm_heads(self, data, gain, gain_at: int, heads: int, dim: int) -> None:
        encoder = self.encoder
        encoder.setComputePipelineState_(self.lib.pipelines["rmsnorm_heads"])
        bind(encoder, 0, data)
        bind(encoder, 1, gain, gain_at)
        width = ctypes.c_uint32(dim)
        eps = ctypes.c_float(1e-6)
        self.held.extend((width, eps))
        encoder.setBytes_length_atIndex_(width, 4, 2)
        encoder.setBytes_length_atIndex_(eps, 4, 3)
        encoder.dispatchThreadgroups_threadsPerThreadgroup_(_size(heads), _size(256))

    def _norm_mul(self, data, gain, gain_at: int, heads: int, dim: int) -> None:
        encoder = self.encoder
        encoder.setComputePipelineState_(self.lib.pipelines["rmsnorm_mul"])
        bind(encoder, 0, data)
        bind(encoder, 1, gain, gain_at)
        bind(encoder, 2, data)
        width = ctypes.c_uint32(dim)
        eps = ctypes.c_float(1e-6)
        self.held.extend((width, eps))
        encoder.setBytes_length_atIndex_(width, 4, 3)
        encoder.setBytes_length_atIndex_(eps, 4, 4)
        encoder.dispatchThreadgroups_threadsPerThreadgroup_(_size(heads), _size(128))

    def _add_count(self, dest, src, count: int, scale: float) -> None:
        encoder = self.encoder
        encoder.setComputePipelineState_(self.lib.pipelines["add_scalar"])
        bind(encoder, 0, dest)
        if isinstance(src, tuple):
            bind(encoder, 1, src[0], src[1])
        else:
            bind(encoder, 1, src)
        factor = ctypes.c_float(scale)
        span = ctypes.c_uint32(count)
        self.held.extend((factor, span))
        encoder.setBytes_length_atIndex_(factor, 4, 2)
        encoder.setBytes_length_atIndex_(span, 4, 3)
        encoder.dispatchThreads_threadsPerThreadgroup_(_size(count), _size(256))

    def _encode_sample(self, sampler: dict) -> None:
        repetition = float(sampler.get("repetition_penalty") or 1.0)
        if repetition > 0.0 and repetition != 1.0:
            self._repetition(repetition)
        presence = float(sampler.get("presence") or 0.0)
        if presence:
            self._presence(presence)
        for token in sampler.get("suppress") or ():
            self._ban(int(token))
        temperature = float(sampler.get("temperature") or 0.0)
        if temperature <= 0.0:
            self._argmax()
            return
        raw_k = sampler.get("top_k")
        top_k = 32 if raw_k is None else int(raw_k)
        top_k = min(max(top_k, 1), 32)
        raw_p = sampler.get("top_p")
        top_p = 1.0 if raw_p is None else float(raw_p)
        min_p = float(sampler.get("min_p") or 0.0)
        seed = draw_seed(None, self.sample_at)
        self._nucleus(top_k, temperature, top_p, seed, min_p)

    def _ban(self, token: int) -> None:
        if not 0 <= token < _VOCAB:
            return
        encoder = self.encoder
        encoder.setComputePipelineState_(self.lib.pipelines["ban_logit"])
        bind(encoder, 0, self.floats)
        index = ctypes.c_uint32(token)
        self.held.append(index)
        encoder.setBytes_length_atIndex_(index, 4, 1)
        encoder.dispatchThreads_threadsPerThreadgroup_(_size(32), _size(32))

    def mark_repeat(self, ids: list[int]) -> None:
        """Mark each prompt token once. Later draws apply the repetition penalty to it."""
        mask = bytearray(_VOCAB * 4)
        for token in ids:
            token = int(token)
            if 0 <= token < _VOCAB:
                mask[token * 4] = 1
        weights.store(self.repeat, 0, bytes(mask))

    def _repetition(self, penalty: float) -> None:
        encoder = self.encoder
        encoder.setComputePipelineState_(self.lib.pipelines["repetition_f32"])
        bind(encoder, 0, self.floats)
        bind(encoder, 1, self.repeat)
        factor = ctypes.c_float(penalty)
        count = ctypes.c_uint32(_VOCAB)
        self.held.extend((factor, count))
        encoder.setBytes_length_atIndex_(factor, 4, 2)
        encoder.setBytes_length_atIndex_(count, 4, 3)
        encoder.dispatchThreads_threadsPerThreadgroup_(_size(_VOCAB), _size(256))

    def _presence(self, presence: float) -> None:
        encoder = self.encoder
        encoder.setComputePipelineState_(self.lib.pipelines["presence_f32"])
        bind(encoder, 0, self.floats)
        bind(encoder, 1, self.counts)
        penalty = ctypes.c_float(presence)
        count = ctypes.c_uint32(_VOCAB)
        self.held.extend((penalty, count))
        encoder.setBytes_length_atIndex_(penalty, 4, 2)
        encoder.setBytes_length_atIndex_(count, 4, 3)
        encoder.dispatchThreads_threadsPerThreadgroup_(_size(_VOCAB), _size(256))

    def _argmax(self) -> None:
        encoder = self.encoder
        encoder.setComputePipelineState_(self.lib.pipelines["argmax_partial"])
        bind(encoder, 0, self.floats)
        bind(encoder, 1, self.sample_v)
        bind(encoder, 2, self.sample_i)
        count = ctypes.c_uint32(_VOCAB)
        self.held.append(count)
        encoder.setBytes_length_atIndex_(count, 4, 3)
        encoder.dispatchThreadgroups_threadsPerThreadgroup_(_size(256), _size(256))
        encoder.setComputePipelineState_(self.lib.pipelines["argmax_final"])
        bind(encoder, 0, self.sample_v)
        bind(encoder, 1, self.sample_i)
        bind(encoder, 2, self.picked)
        groups = ctypes.c_uint32(256)
        self.held.append(groups)
        encoder.setBytes_length_atIndex_(groups, 4, 3)
        encoder.dispatchThreadgroups_threadsPerThreadgroup_(_size(1), _size(256))

    def _nucleus(self, top_k: int, temperature: float, top_p: float, seed: int, min_p: float) -> None:
        encoder = self.encoder
        encoder.setComputePipelineState_(self.lib.pipelines["sample_nucleus"])
        bind(encoder, 0, self.floats)
        bind(encoder, 1, self.picked)
        values = (
            ctypes.c_uint32(_VOCAB),
            ctypes.c_uint32(top_k),
            ctypes.c_float(temperature),
            ctypes.c_float(top_p),
            ctypes.c_uint32(seed),
            ctypes.c_float(min_p),
        )
        self.held.extend(values)
        for index, value in enumerate(values):
            encoder.setBytes_length_atIndex_(value, 4, 2 + index)
        encoder.dispatchThreadgroups_threadsPerThreadgroup_(_size(1), _size(256))

    def _picked(self) -> int:
        raw = weights.load(self.picked, 0, 4)
        return int.from_bytes(raw, "little")

    def _count(self, token: int) -> None:
        if not 0 <= token < _VOCAB:
            return
        at = token * 4
        value = int.from_bytes(weights.load(self.counts, at, 4), "little") + 1
        weights.store(self.counts, at, value.to_bytes(4, "little"))
        weights.store(self.repeat, at, (1).to_bytes(4, "little"))
