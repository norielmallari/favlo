"""Chunked prefill. Decode stays on the one-token GEMV path.

A chunk is 2048 tokens. Each layer's projections are one ``matmul2d``.
Every chunk scores its stored keys, when it has them, and its own causal
keys with ``matmul2d``. Gated DeltaNet keeps one state row in a simdgroup
and applies the chunk in order. The n-gram rows are read at their own offsets
and restored on device. Each token adds its routed experts in first-seen order.
"""

from __future__ import annotations

import array
import ctypes
import os
import struct
import threading
from pathlib import Path

import Metal
import objc

from favlo.memory import bind
from favlo.memory import memory as weights
from qwen4_35b_a3b.portable.layout import read_rows

CHUNK = 2048
_HIDDEN = 2048
_WIN = 2048
_QPACK = CHUNK * 8
# Each group writes a padded tile. Mixed packs pad to 32. A pure-fp4 pack pads to 64.
_STAGED = CHUNK * 8 + 63 * 256
_TILES = _STAGED // 32
_STREAM = 8192
_EOS = 248044


class _Work:
    def __init__(self, alloc, stride: int) -> None:
        rows = CHUNK
        self.ids = alloc(rows * 4)
        self.hidden = alloc(rows * _HIDDEN * 2)
        self.streams = alloc(rows * _STREAM * 2)
        self.norm = alloc(rows * _STREAM * 2)
        self.f32 = alloc(rows * _STREAM * 4)
        self.qkv = alloc(rows * _STREAM * 2)
        self.z = alloc(rows * 4096 * 2)
        self.a = alloc(rows * 32 * 2)
        self.b = alloc(rows * 32 * 2)
        self.y = alloc(rows * 4096 * 2)
        self.query = alloc(rows * 4096 * 2)
        self.agate = alloc(rows * 4096 * 2)
        self.mixgate = alloc(rows * _STREAM * 2)
        self.small = alloc(rows * 256 * 2)
        self.route = alloc(rows * 64)
        self.acc = alloc(rows * _HIDDEN * 2)
        self.logits = alloc(rows * 256 * 2)
        self.gate512 = alloc(rows * 512 * 2)
        self.up512 = alloc(rows * 512 * 2)
        # Gather is packed, plus one tile the last group may read. Outputs keep the tile padding.
        self.gather = alloc((rows * 8 + 64) * _HIDDEN * 2)
        self.expert = alloc(_STAGED * _HIDDEN * 4)
        self.mid = alloc(_STAGED * 512 * 2)
        self.index = alloc(_STAGED * 4)
        self.scale = alloc(_STAGED * 4)
        self.bins = alloc(769 * 4)
        self.tiles = alloc((1 + _TILES * 4) * 4)
        self.route_counts = alloc(256 * 4)
        self.alpha = alloc(rows * 32 * 4)
        self.beta = alloc(rows * 32 * 4)
        self.embed = alloc(rows * _HIDDEN * 2)
        self.ngram = alloc(rows * 16 * int(stride))
        # Prefix attention: packed queries, one key window, and the running softmax.
        self.qpack = alloc(_QPACK * 256 * 2)
        self.kwin = alloc(_WIN * 256 * 2)
        self.vt = alloc(256 * _WIN * 2)
        self.scores = alloc(_QPACK * _WIN * 4)
        self.probs = alloc(_QPACK * _WIN * 2)
        self.row_out = alloc(_QPACK * 256 * 4)
        self.row_max = alloc(_QPACK * 4)
        self.row_sum = alloc(_QPACK * 4)


def prefill_ids(engine, ids: list[int], progress, start: int = 0) -> None:
    """Run ``ids`` through every layer, continuing at ``start``.

    Logits are projected for the last token. ``start`` is a prefix already
    applied on the device.
    """
    if not ids:
        engine.kv_len = start
        return
    _workspace(engine)
    total = len(ids)
    cursor = 0
    while cursor < total:
        count = min(CHUNK, total - cursor)
        _chunk(
            engine,
            ids[cursor : cursor + count],
            start + cursor,
            start + total,
            progress,
            start,
        )
        cursor += count
    engine.kv_len = start + total


def _workspace(engine) -> None:
    if getattr(engine, "chunk", None) is not None:
        return
    engine.chunk = _Work(lambda nbytes: engine._buf(nbytes), engine.record.ngram_stride)


def _chunk(engine, ids: list[int], pos0: int, total: int, progress, origin: int = 0) -> None:
    with objc.autorelease_pool():
        _chunk_body(engine, ids, pos0, total, progress, origin)


def run_span(engine, ids: list[int], first: int, last: int, *, embed: bool) -> None:
    """Run layers ``[first, last)``.

    ``embed`` starts from the token table and clears the recurrent state.
    A restored calibration snapshot uses ``embed`` false so this layer sees
    the same input the capture pass measured.
    """
    if not ids:
        return
    _workspace(engine)
    if embed:
        engine.kv_len = 0
        engine.tokens = []
        engine.past = [_EOS, _EOS]
        weights.zero(engine.gdn, 0, weights.nbytes(engine.gdn))
        weights.zero(engine.conv, 0, weights.nbytes(engine.conv))
        weights.zero(engine.ple_hist, 0, weights.nbytes(engine.ple_hist))
        weights.zero(engine.kv, 0, weights.nbytes(engine.kv))
    elif first <= 1 < last:
        engine.tokens = []
        engine.past = [_EOS, _EOS]
    with objc.autorelease_pool():
        _chunk_body(engine, ids, 0, len(ids), None, 0, first, last, embed)


_STATE_MAGIC = b"q4st1"


def save_state(engine, path, count: int) -> None:
    """Write the layer input. Replay reads it after the experts change."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    parts = _state_parts(engine, count)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        handle.write(_STATE_MAGIC)
        handle.write(struct.pack("<II", int(count), len(parts)))
        for part in parts:
            handle.write(struct.pack("<Q", len(part)))
        for part in parts:
            handle.write(part)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def load_state(engine, path) -> int:
    """Restore a snapshot written by ``save_state``."""
    data = Path(path).read_bytes()
    if not data.startswith(_STATE_MAGIC):
        message = f"layer state {path} is not a qwen4 snapshot"
        raise RuntimeError(message)
    at = len(_STATE_MAGIC)
    count, nparts = struct.unpack_from("<II", data, at)
    at += 8
    if nparts != 6:
        message = f"layer state {path} has {nparts} parts"
        raise RuntimeError(message)
    lengths = struct.unpack_from("<6Q", data, at)
    at += 48
    parts: list[bytes] = []
    for length in lengths:
        part = data[at : at + length]
        if len(part) != length:
            message = f"layer state {path} is short"
            raise RuntimeError(message)
        parts.append(part)
        at += length
    if at != len(data):
        message = f"layer state {path} is short"
        raise RuntimeError(message)
    _workspace(engine)
    _install_state(engine, int(count), parts)
    return int(count)


def _state_parts(engine, count: int) -> list[bytes]:
    from qwen4_35b_a3b.portable.prefix import pack_planes

    work = engine.chunk
    ctx = int(engine.ctx)
    record = int(engine.kv_record)
    kv = pack_planes(weights.load(engine.kv, 0, weights.nbytes(engine.kv)), count, ctx, record)
    return [
        weights.load(work.hidden, 0, count * _HIDDEN * 2),
        weights.load(work.streams, 0, count * _STREAM * 2),
        weights.load(engine.gdn, 0, weights.nbytes(engine.gdn)),
        weights.load(engine.conv, 0, weights.nbytes(engine.conv)),
        weights.load(engine.ple_hist, 0, weights.nbytes(engine.ple_hist)),
        kv,
    ]


def _install_state(engine, count: int, parts: list[bytes]) -> None:
    from qwen4_35b_a3b.portable.kv import PLANES
    from qwen4_35b_a3b.portable.prefix import unpack_planes

    work = engine.chunk
    hidden, streams, gdn, conv, ple, kv = parts
    if len(hidden) != count * _HIDDEN * 2 or len(streams) != count * _STREAM * 2:
        message = "layer state row bytes do not match the sequence"
        raise RuntimeError(message)
    weights.store(work.hidden, 0, hidden)
    weights.store(work.streams, 0, streams)
    if len(gdn) != weights.nbytes(engine.gdn) or len(conv) != weights.nbytes(engine.conv):
        message = "layer state recurrent bytes do not match the engine"
        raise RuntimeError(message)
    if len(ple) != weights.nbytes(engine.ple_hist):
        message = "layer state n-gram bytes do not match the engine"
        raise RuntimeError(message)
    weights.store(engine.gdn, 0, gdn)
    weights.store(engine.conv, 0, conv)
    weights.store(engine.ple_hist, 0, ple)
    ctx = int(engine.ctx)
    record = int(engine.kv_record)
    if len(kv) != PLANES * count * record:
        message = "layer state key cache does not match the sequence"
        raise RuntimeError(message)
    weights.zero(engine.kv, 0, weights.nbytes(engine.kv))
    weights.store(engine.kv, 0, unpack_planes(kv, count, ctx, record))
    engine.kv_len = count


def _chunk_body(
    engine,
    ids: list[int],
    pos0: int,
    total: int,
    progress,
    origin: int = 0,
    first: int = 0,
    last: int = 40,
    embed: bool = True,
) -> None:
    count = len(ids)
    work = engine.chunk
    ngram = _ngram_start(engine, ids) if embed or first <= 1 < last else None
    if embed:
        _embed(engine, work, ids, pos0)
    captured = False
    joined = False
    for layer in range(first, last):
        if ngram is not None and layer == 1:
            _ngram_join(engine, work, ngram)
            joined = True
        _open(engine)
        prefix = f"model.language_model.layers.{layer}."
        if ngram is not None and layer == 1:
            _ngram_apply(engine, work, count)
        _mix(engine, work, prefix + "attn_hyper_connection.", count)
        if layer % 4 == 3:
            _attention(engine, work, prefix, layer // 4, count, pos0)
        else:
            _deltanet(engine, work, prefix, layer - layer // 4, count)
        _inject(engine, work, prefix + "attn_hyper_connection.", count)
        _mix(engine, work, prefix + "mlp_hyper_connection.", count)
        _route(engine, work, prefix, layer, count)
        engine._count_routes(work.route, layer, count, prefill=True, stride=16)
        _experts(engine, work, prefix, layer, count)
        _submit(engine)
        recorder = getattr(engine, "expert_grams", None)
        if recorder is not None and recorder.layer == layer:
            captured = True
            break
        if progress is not None:
            progress(pos0 - origin + count * (layer + 1) // 40)
    if embed and ngram is not None and not joined:
        _ngram_join(engine, work, ngram)
    if pos0 + count == total and not captured and last >= 40:
        _open(engine)
        engine._copy((work.streams, (count - 1) * _STREAM * 2), engine.streams, _STREAM)
        engine._head()
        _submit(engine)
    _drain(engine)
    if progress is not None:
        progress(pos0 - origin + count)


def ngram_rows(table: dict, token: int, previous: int, older: int) -> list[int]:
    """Sixteen n-gram row ids. An EOS previous token clears the older one."""
    if previous == _EOS:
        older = _EOS
    multipliers = [int(item) for item in table["layer_multipliers"]]
    offsets = [int(item) for item in table["ngram_heads_offsets"]]
    vocabs = [int(item) for item in table["ngram_heads_vocab_sizes"]]
    mixed2 = (int(token) * multipliers[0]) ^ (int(previous) * multipliers[1])
    mixed3 = mixed2 ^ (int(older) * multipliers[2])
    rows = [offsets[head] + mixed2 % vocabs[head] for head in range(8)]
    rows.extend(offsets[head] + mixed3 % vocabs[head] for head in range(8, 16))
    return rows


def _embed(engine, work: _Work, ids: list[int], pos0: int) -> None:
    weights.store(work.ids, 0, array.array("I", ids).tobytes())
    table, offset, shape = engine.weight("model.language_model.embed_tokens.weight")
    width = int(shape[1])
    _open(engine)
    _dispatch(
        engine,
        "embed_rows",
        ((table, offset), work.ids, work.hidden),
        (width, len(ids)),
        width,
        len(ids),
        1,
    )
    _dispatch(
        engine,
        "expand_streams",
        (work.hidden, work.streams),
        (len(ids),),
        _HIDDEN,
        len(ids),
        1,
    )
    _commit(engine)
    for index, token_at in enumerate(range(pos0, pos0 + len(ids))):
        row = engine.vision_rows.get(token_at)
        if row is None:
            continue
        weights.store(work.hidden, index * _HIDDEN * 2, row)
        for branch in range(4):
            at = (index * _STREAM + branch * _HIDDEN) * 2
            weights.store(work.streams, at, row)


def _ngram_start(engine, ids: list[int]):
    prior = int(engine.past[-1])
    aged = int(engine.past[-2])
    rows: list[int] = []
    for token in ids:
        rows.extend(ngram_rows(engine.hash, int(token), prior, aged))
        aged = prior
        prior = int(token)
    raw = bytearray(len(ids) * 16 * engine.record.ngram_stride)
    engine.tokens.extend(int(token) for token in ids)
    worker = threading.Thread(
        target=read_rows,
        args=(engine.record.ngram_fd, rows, memoryview(raw), engine.ngram_cache),
        kwargs={"stride": engine.record.ngram_stride},
    )
    worker.start()
    return worker, raw, aged, prior


def _ngram_join(engine, work: _Work, started) -> None:
    worker, raw, aged, prior = started
    worker.join()
    weights.store(work.ngram, 0, raw)
    engine.past = [aged, prior]


def _ngram_apply(engine, work: _Work, count: int) -> None:
    prefix = "model.language_model.layers.1.ple."
    engine._ngram_restore(work.ngram, work.embed, count)
    _dense(engine, work.embed, prefix + "value_proj.weight", count, work.z)
    _dense(engine, work.embed, prefix + "key_proj.weight", count, work.qkv)
    engine._streams_norm(work.qkv, prefix + "norm_key.weight", work.mixgate, count)
    engine._streams_norm(work.streams, prefix + "norm_query.weight", work.norm, count)
    engine._ple_gate(work.z, work.mixgate, work.norm, work.qkv, count, _HIDDEN)
    engine._add_count(work.streams, work.qkv, count * _STREAM, 1.0)
    engine._streams_norm(work.qkv, prefix + "norm_conv.weight", work.mixgate, count)
    engine._ple_conv_span(work.mixgate, prefix + "conv1d.weight", work.qkv, count)
    engine._add_count(work.streams, work.qkv, count * _STREAM, 1.0)


def _mix(engine, work: _Work, prefix: str, count: int) -> None:
    gain, gain_at, _shape = engine.weight(prefix + "hc_norm.weight")
    _groups(
        engine,
        "rmsnorm_streams",
        (work.streams, (gain, gain_at), work.norm),
        (count,),
        count,
        256,
    )
    _dense(engine, work.norm, prefix + "input_mix_weight_down.weight", count, work.small)
    _element(engine, "silu_div", (work.small, work.small), count * 256, 4.0)
    _dense(engine, work.small, prefix + "input_mix_weight_up.weight", count, work.mixgate)
    _element(engine, "sigmoid_f16", (work.mixgate, work.mixgate), count * _STREAM, None)
    _dispatch(
        engine,
        "mean_gated_rows",
        (work.norm, work.mixgate, work.hidden),
        (count,),
        count * _HIDDEN,
    )


def _deltanet(engine, work: _Work, prefix: str, slot: int, count: int) -> None:
    base = prefix + "linear_attn."
    _dense(engine, work.hidden, base + "in_proj_qkv.weight", count, work.qkv)
    _dense(engine, work.hidden, base + "in_proj_z.weight", count, work.z)
    _dense(engine, work.hidden, base + "in_proj_a.weight", count, work.a)
    _dense(engine, work.hidden, base + "in_proj_b.weight", count, work.b)
    weight, weight_at, _shape = engine.weight(base + "conv1d.weight")
    _dispatch(
        engine,
        "conv_span",
        (work.qkv, (engine.conv, slot * 3 * _STREAM * 2), (weight, weight_at)),
        (count, _STREAM),
        _STREAM,
    )
    _l2_rows(engine, work.qkv, 0, 16, count, 0.0883883476)
    _l2_rows(engine, work.qkv, 2048 * 2, 16, count, 1.0)
    log_a, log_at, _shape = engine.weight(base + "A_log")
    bias, bias_at, _shape = engine.weight(base + "dt_bias")
    _dispatch(
        engine,
        "gdn_gates_rows",
        (work.a, work.b, (log_a, log_at), (bias, bias_at), work.alpha, work.beta),
        (count,),
        count * 32,
        32,
    )
    _groups(
        engine,
        "gdn_span",
        (engine.gdn, work.qkv, work.alpha, work.beta, work.y),
        (slot, count),
        128,
        32,
        32,
    )
    gain, gain_at, _shape = engine.weight(base + "norm.weight")
    _norm_rows(engine, work.y, gain, gain_at, count * 32)
    engine._threads("sigmoid_mul", (work.y, work.z), count * 4096)
    _dense(engine, work.y, base + "out_proj.weight", count, work.acc)


def _l2_rows(engine, data, byte_at: int, heads: int, count: int, extra: float) -> None:
    encoder = engine.encoder
    encoder.setComputePipelineState_(engine.lib.pipelines["l2_rows"])
    bind(encoder, 0, data, byte_at)
    values = (
        ctypes.c_uint32(128),
        ctypes.c_float(extra),
        ctypes.c_float(1e-6),
        ctypes.c_uint32(_STREAM),
        ctypes.c_uint32(heads),
    )
    engine.held.extend(values)
    for index, value in enumerate(values):
        encoder.setBytes_length_atIndex_(value, 4, 1 + index)
    encoder.dispatchThreadgroups_threadsPerThreadgroup_(_size(count * heads), _size(128))


def _rms_rows(engine, data, gain, gain_at: int, heads: int) -> None:
    encoder = engine.encoder
    encoder.setComputePipelineState_(engine.lib.pipelines["rmsnorm_f16"])
    bind(encoder, 0, data)
    bind(encoder, 1, gain, gain_at)
    bind(encoder, 2, data)
    width = ctypes.c_uint32(256)
    eps = ctypes.c_float(1e-6)
    engine.held.extend((width, eps))
    encoder.setBytes_length_atIndex_(width, 4, 3)
    encoder.setBytes_length_atIndex_(eps, 4, 4)
    encoder.dispatchThreadgroups_threadsPerThreadgroup_(_size(heads), _size(256))


def _rope_rows(engine, data, pos0: int, count: int, heads: int) -> None:
    encoder = engine.encoder
    encoder.setComputePipelineState_(engine.lib.pipelines["rope_rows"])
    bind(encoder, 0, data)
    values = (ctypes.c_uint32(heads), ctypes.c_uint32(pos0), ctypes.c_uint32(count))
    engine.held.extend(values)
    for index, value in enumerate(values):
        encoder.setBytes_length_atIndex_(value, 4, 1 + index)
    encoder.dispatchThreads_threadsPerThreadgroup_(_size(count * heads * 32), _size(256))


def _store_rows(engine, src, slot: int, kind: int, pos0: int, count: int) -> None:
    if engine.kv_cache == "fp8_e4m3":
        _groups(
            engine,
            "store_kv_fp8",
            (src, engine.kv),
            (slot, kind, pos0, count, engine.ctx),
            count * 16,
            32,
        )
        return
    _dispatch(
        engine,
        "store_kv_rows",
        (src, engine.kv),
        (slot, kind, pos0, count, engine.ctx),
        count * 512,
    )


def _norm_rows(engine, data, gain, gain_at: int, heads: int) -> None:
    encoder = engine.encoder
    encoder.setComputePipelineState_(engine.lib.pipelines["rmsnorm_mul"])
    bind(encoder, 0, data)
    bind(encoder, 1, gain, gain_at)
    bind(encoder, 2, data)
    width = ctypes.c_uint32(128)
    eps = ctypes.c_float(1e-6)
    engine.held.extend((width, eps))
    encoder.setBytes_length_atIndex_(width, 4, 3)
    encoder.setBytes_length_atIndex_(eps, 4, 4)
    encoder.dispatchThreadgroups_threadsPerThreadgroup_(_size(heads), _size(128))


def _attention(engine, work: _Work, prefix: str, slot: int, count: int, pos0: int) -> None:
    base = prefix + "self_attn."
    _dense(engine, work.hidden, base + "q_proj.weight", count, work.qkv)
    _dense(engine, work.hidden, base + "k_proj.weight", count, work.z)
    _dense(engine, work.hidden, base + "v_proj.weight", count, work.y)
    _dispatch(
        engine,
        "split_rows",
        (work.qkv, work.query, work.agate),
        (count,),
        count * 4096,
    )
    q_gain, q_at, _shape = engine.weight(base + "q_norm.weight")
    k_gain, k_at, _shape = engine.weight(base + "k_norm.weight")
    _rms_rows(engine, work.query, q_gain, q_at, count * 16)
    _rope_rows(engine, work.query, pos0, count, 16)
    _rms_rows(engine, work.z, k_gain, k_at, count * 2)
    _rope_rows(engine, work.z, pos0, count, 2)
    _store_rows(engine, work.z, slot, 0, pos0, count)
    _store_rows(engine, work.y, slot, 1, pos0, count)
    _attend_prefix(engine, work, slot, count, pos0)
    engine._threads("sigmoid_mul", (work.y, work.agate), count * 4096)
    _dense(engine, work.y, base + "o_proj.weight", count, work.acc)


def _attend_prefix(engine, work: _Work, slot: int, count: int, pos0: int) -> None:
    rows = count * 8
    q_pad = _tile(rows)
    for kv in (0, 1):
        _dispatch(
            engine,
            "pack_queries",
            (work.query, work.qpack),
            (count, kv),
            rows * 256,
        )
        _zero_at(engine, work.qpack, rows * 256 * 2, (q_pad - rows) * 256, "zero_f16")
        _dispatch(
            engine,
            "attend_clear",
            (work.row_max, work.row_sum, work.row_out),
            (rows,),
            rows * 256,
        )
        start = 0
        while start < pos0:
            valid = min(_WIN, pos0 - start)
            _attend_window(engine, work, slot, kv, rows, start, valid, 0)
            start += valid
        _attend_window(engine, work, slot, kv, rows, pos0, count, 1)
        _dispatch(
            engine,
            "attend_store",
            (work.row_sum, work.row_out, work.y),
            (count, kv),
            rows * 256,
        )


def _attend_window(
    engine,
    work: _Work,
    slot: int,
    kv: int,
    rows: int,
    start: int,
    valid: int,
    causal: int,
) -> None:
    if engine.kv_cache == "fp8_e4m3":
        _attend_fp8(engine, work, slot, kv, rows, start, valid, causal)
        return
    padded = _tile(valid)
    _copy_plane(engine, work, slot, kv, start, valid, padded, 0)
    engine.lib.matmul(
        engine.encoder,
        "matmul_f16",
        work.qpack,
        work.kwin,
        work.scores,
        rows,
        valid,
        256,
        out_stride=padded,
        held=engine.held,
    )
    _dispatch(
        engine,
        "attend_window",
        (work.scores, work.probs, work.row_max, work.row_sum, work.row_out),
        (rows, valid, padded, padded, causal),
        rows,
    )
    q_pad = _tile(rows)
    _zero_at(engine, work.probs, rows * padded * 2, (q_pad - rows) * padded, "zero_f16")
    _copy_plane(engine, work, slot, kv, start, valid, padded, 2)
    _dispatch(engine, "transpose_half", (work.kwin, work.vt), (padded,), padded * 256)
    engine.lib.matmul(
        engine.encoder,
        "matmul_f16",
        work.probs,
        work.vt,
        work.scores,
        rows,
        256,
        padded,
        out_stride=256,
        held=engine.held,
    )
    _dispatch(engine, "attend_add", (work.row_out, work.scores), (rows,), rows * 256)


def _attend_fp8(
    engine,
    work: _Work,
    slot: int,
    kv: int,
    rows: int,
    start: int,
    valid: int,
    causal: int,
) -> None:
    """Score with the fp8 key plane.

    Probability rows are ``padded`` wide, the 128-wide matmul tile. The value
    mix has to use that same width. A 64-wide value tile reads each later
    query row from the middle of the previous row.
    """
    padded = _tile128(valid)
    ctx = int(engine.ctx)
    record = int(engine.kv_record)
    key = (slot * 4 + kv) * ctx * record
    # A window whose 128-wide tail still sits in the cache is already the
    # matmul's code and scale layout. Columns past ``valid`` are ignored.
    if start + padded <= ctx:
        codes = (engine.kv, key + start * 256)
        scales = (engine.kv, key + ctx * 256 + start * 8)
    else:
        _dispatch(
            engine,
            "copy_fp8_window",
            (
                (engine.kv, key + start * 256),
                (engine.kv, key + ctx * 256 + start * 8),
                work.kwin,
                (work.kwin, _WIN * 256),
            ),
            (valid, padded),
            padded * 256,
        )
        codes = work.kwin
        scales = (work.kwin, _WIN * 256)
    engine.lib.matmul(
        engine.encoder,
        "matmul_fp8",
        work.qpack,
        codes,
        work.scores,
        rows,
        padded,
        256,
        scale=scales,
        out_stride=padded,
        held=engine.held,
    )
    _dispatch(
        engine,
        "attend_window",
        (work.scores, work.probs, work.row_max, work.row_sum, work.row_out),
        (rows, valid, padded, padded, causal),
        rows,
    )
    value = (slot * 4 + 2 + kv) * ctx * record
    _dispatch(
        engine,
        "dequant_transposed",
        (
            (engine.kv, value + start * 256),
            (engine.kv, value + ctx * 256 + start * 8),
            work.vt,
        ),
        (valid, padded),
        padded * 256,
    )
    q_pad = _tile(rows)
    _zero_at(engine, work.probs, rows * padded * 2, (q_pad - rows) * padded, "zero_f16")
    engine.lib.matmul(
        engine.encoder,
        "matmul_f16",
        work.probs,
        work.vt,
        work.scores,
        rows,
        256,
        padded,
        out_stride=256,
        held=engine.held,
    )
    _dispatch(engine, "attend_add", (work.row_out, work.scores), (rows,), rows * 256)


def _copy_plane(
    engine,
    work: _Work,
    slot: int,
    kv: int,
    start: int,
    valid: int,
    padded: int,
    kind: int,
) -> None:
    offset = ((slot * 4 + kind + kv) * engine.ctx + start) * 256 * 2
    _dispatch(
        engine,
        "copy_rows",
        ((engine.kv, offset), work.kwin),
        (valid, padded),
        padded * 256,
    )


def _zero_at(engine, buf, byte_off: int, count: int, kind: str) -> None:
    if count <= 0:
        return
    _dispatch(engine, kind, ((buf, byte_off),), (), count)


def _tile(n: int) -> int:
    return ((n + 63) // 64) * 64


def _tile128(n: int) -> int:
    return ((n + 127) // 128) * 128


def _route(engine, work: _Work, prefix: str, layer: int, count: int) -> None:
    _dense(engine, work.hidden, prefix + "mlp.gate.weight", count, work.logits)
    _groups(engine, "router8_rows", (work.logits, work.route), (), count, 256)
    _bin_routes(engine, work, layer, count)


def _bin_routes(engine, work: _Work, layer: int, count: int) -> None:
    _dispatch(engine, "zero_u32", (work.route_counts,), (), 256)
    _groups(engine, "route_count", (work.route, work.route_counts), (count,), 256, 32)
    tile = 64
    _dispatch(
        engine,
        "route_bases",
        (work.route, work.route_counts, work.bins, (engine.table, engine._widths_at)),
        (count, tile, layer),
        1,
        threads=1,
    )
    _dispatch(
        engine,
        "route_tiles",
        (work.route_counts, work.bins, work.tiles, (engine.table, engine._widths_at)),
        (tile, layer),
        1,
        threads=1,
    )
    _groups(
        engine,
        "route_fill",
        (work.route, work.route_counts, work.bins, work.index, work.scale),
        (count,),
        256,
        32,
    )


def _sync_grams(engine, layer: int) -> None:
    """Finish the open command so a Gram read sees this layer."""
    recorder = getattr(engine, "expert_grams", None) or getattr(engine, "serve_grams", None)
    if recorder is None or getattr(recorder, "layer", None) != layer or engine.encoder is None:
        return
    _submit(engine)
    _drain(engine)
    _open(engine)


def _experts(engine, work: _Work, prefix: str, layer: int, count: int) -> None:
    recorder = getattr(engine, "expert_grams", None)
    _groups(
        engine,
        "gather_routed",
        (work.hidden, work.index, work.gather, work.bins, work.route_counts),
        (),
        256,
        256,
    )
    if engine.pure_fp4:
        _groups(
            engine,
            "routed_gate_fp4",
            (
                work.gather,
                engine.record.experts,
                engine.table,
                work.route_counts,
                work.tiles,
                work.expert,
            ),
            (layer,),
            16,
            128,
            _TILES,
        )
    else:
        _groups(
            engine,
            "routed_gate",
            (
                work.gather,
                engine.record.experts,
                engine.table,
                (engine.table, engine._widths_at),
                work.route_counts,
                work.tiles,
                work.expert,
            ),
            (layer,),
            16,
            128,
            _TILES,
        )
    _dispatch(
        engine,
        "swiglu_rows",
        (work.expert, work.mid),
        (_STAGED,),
        _STAGED * 512,
    )
    if recorder is not None and recorder.layer == layer:
        _sync_grams(engine, layer)
        recorder.capture(work, layer, count)
        return
    serve = getattr(engine, "serve_grams", None)
    if serve is not None and serve.layer == layer:
        _sync_grams(engine, layer)
        serve.capture(work, layer, count)
    if engine.pure_fp4:
        _groups(
            engine,
            "routed_down_fp4",
            (
                engine.record.experts,
                engine.table,
                work.route_counts,
                work.tiles,
                work.expert,
                work.mid,
            ),
            (layer,),
            32,
            128,
            _TILES,
        )
    else:
        _groups(
            engine,
            "routed_down",
            (
                engine.record.experts,
                engine.table,
                (engine.table, engine._widths_at),
                work.route_counts,
                work.tiles,
                work.expert,
                work.mid,
            ),
            (layer,),
            32,
            128,
            _TILES,
        )
    engine._threads("zero_f32", (work.f32,), count * _HIDDEN)
    _groups(
        engine,
        "routed_scatter",
        (
            work.expert,
            work.f32,
            work.route,
            work.index,
            work.scale,
            work.bins,
            work.route_counts,
        ),
        (count,),
        count,
        256,
    )
    engine._threads("cast_f32_f16", (work.f32, work.acc), count * _HIDDEN)
    _shared(engine, work, prefix + "mlp.", count)
    _inject(engine, work, prefix + "mlp_hyper_connection.", count)


def _shared(engine, work: _Work, prefix: str, count: int) -> None:
    _dense(engine, work.hidden, prefix + "shared_expert.gate_proj.weight", count, work.gate512)
    _dense(engine, work.hidden, prefix + "shared_expert.up_proj.weight", count, work.up512)
    _element(engine, "silu_f16", (work.gate512, work.mid), count * 512, None)
    _element(engine, "mul_f16", (work.mid, work.up512), count * 512, None)
    _dense(engine, work.mid, prefix + "shared_expert.down_proj.weight", count, work.y)
    handle, offset, _shape = engine.weight(prefix + "shared_expert_gate.weight")
    _groups(
        engine,
        "shared_scale_rows",
        (work.hidden, (handle, offset), work.y, work.acc),
        (),
        count,
        32,
    )


def _inject(engine, work: _Work, prefix: str, count: int) -> None:
    gain, gain_at, _shape = engine.weight(prefix + "hc_norm.weight")
    _groups(
        engine,
        "rmsnorm_streams",
        (work.streams, (gain, gain_at), work.norm),
        (count,),
        count,
        256,
    )
    _dense(engine, work.norm, prefix + "block_inject_weight.weight", count, work.small)
    _dispatch(
        engine,
        "inject_rows",
        (work.streams, work.small, work.acc),
        (count, 4),
        count * 4 * _HIDDEN,
    )


def _dense(engine, src, name: str, rows: int, dst) -> None:
    handle, offset, shape = engine.weight(name)
    cols, inner = int(shape[0]), int(shape[1])
    dtype = engine.tensors[name].get("dtype")
    if dtype == "fp4":
        kind = "matmul_fp4"
        scale = (handle, offset + cols * (inner // 2))
        stride = ((cols + 127) // 128) * 128
    elif dtype == "fp8":
        kind = "matmul_fp8"
        scale = (handle, offset + cols * inner)
        stride = ((cols + 127) // 128) * 128
    else:
        kind = "matmul_f16"
        scale = None
        stride = ((cols + 63) // 64) * 64
    engine.lib.matmul(
        engine.encoder,
        kind,
        src,
        (handle, offset),
        engine.chunk.f32,
        rows,
        cols,
        inner,
        scale=scale,
        out_stride=stride,
        held=engine.held,
    )
    _dispatch(
        engine,
        "cast_strided",
        (engine.chunk.f32, dst),
        (cols, stride, rows),
        rows * cols,
    )


def _element(engine, name: str, buffers, count: int, extra: float | None) -> None:
    encoder = engine.encoder
    encoder.setComputePipelineState_(engine.lib.pipelines[name])
    for index, item in enumerate(buffers):
        bind(encoder, index, item)
    if extra is not None:
        value = ctypes.c_float(extra)
        engine.held.append(value)
        encoder.setBytes_length_atIndex_(value, 4, len(buffers))
    encoder.dispatchThreads_threadsPerThreadgroup_(_size(count), _size(256))


def _dispatch(
    engine,
    name: str,
    buffers,
    uniforms,
    width: int,
    height: int = 1,
    threads: int = 256,
) -> None:
    _bind(engine, name, buffers, uniforms)
    engine.encoder.dispatchThreads_threadsPerThreadgroup_(_size(width, height), _size(threads))


def _groups(engine, name: str, buffers, uniforms, groups: int, threads: int, rows: int = 1) -> None:
    _bind(engine, name, buffers, uniforms)
    engine.encoder.dispatchThreadgroups_threadsPerThreadgroup_(_size(groups, rows), _size(threads))


def _bind(engine, name: str, buffers, uniforms) -> None:
    encoder = engine.encoder
    encoder.setComputePipelineState_(engine.lib.pipelines[name])
    for index, item in enumerate(buffers):
        if isinstance(item, tuple):
            bind(encoder, index, item[0], int(item[1]))
        else:
            bind(encoder, index, item)
    for offset, value in enumerate(uniforms):
        raw = ctypes.c_uint32(int(value))
        engine.held.append(raw)
        encoder.setBytes_length_atIndex_(raw, 4, len(buffers) + offset)


def _commit(engine) -> None:
    _submit(engine)
    _drain(engine)


def _open(engine) -> None:
    engine._begin()


def _submit(engine) -> None:
    weights.handoff(engine.encoder, engine.command)
    engine.encoder.endEncoding()
    engine.command.commit()
    inflight = getattr(engine, "inflight", None)
    if inflight is None:
        inflight = []
        engine.inflight = inflight
    inflight.append((engine.command, engine.held))
    engine.held = []
    engine.encoder = None
    engine.command = None


def _drain(engine) -> None:
    inflight = getattr(engine, "inflight", None)
    if not inflight:
        return
    pending = list(inflight)
    inflight.clear()
    for command, _held in pending:
        command.waitUntilCompleted()
    for command, held in pending:
        status = int(command.status())
        error = command.error()
        weights.retire(command)
        if isinstance(held, list):
            held.clear()
        if status != 4:
            message = f"prefill command status {status} {error}"
            raise RuntimeError(message)


def _size(width: int, height: int = 1):
    return Metal.MTLSizeMake(width, height, 1)
