"""Pack math and pread layout for qwen4_35b_a3b."""

from __future__ import annotations

import json
import os
import tempfile

import numpy as np
import pytest

from favlo.reply import MemoryReply
from qwen4_35b_a3b.portable.chat import named_effort
from qwen4_35b_a3b.portable.codec import (
    NGRAM_HALF_STRIDE,
    NGRAM_STRIDE,
    fp32_to_fp16_bytes,
    ngram_kind,
    quantize_rows,
    relative_rms,
    restore_rows,
)
from qwen4_35b_a3b.portable.context import (
    CONTEXT_CAP,
    CONTEXT_STEP,
    context_target,
    kv_bytes,
    ngram_cache_budget,
)
from qwen4_35b_a3b.portable.layout import RowCache, coalesce_rows, open_read, pread_into, pread_rows, read_rows
from qwen4_35b_a3b.portable.prefix import pack_planes, unpack_planes
from qwen4_35b_a3b.portable.progress import LoadRow, VisionRow, begin_decode, end_phase, note_decode
from qwen4_35b_a3b.portable.quantize import _dense_job, fp8_expert_count, promote_hits
from qwen4_35b_a3b.portable.sampling import VARIANTS
from qwen4_35b_a3b.portable.stream import Live, growth, suppress_trace, trace_open


def test_accepted_drafts_keep_the_matching_prefix() -> None:
    from qwen4_35b_a3b.portable.turn import accepted_tokens

    assert accepted_tokens([5, 9], [5, 6, 7]) == [5, 9]
    assert accepted_tokens([5, 6, 7, 8], [5, 6, 7]) == [5, 6, 7, 8]
    assert accepted_tokens([4], [5, 6]) == [4]
    assert accepted_tokens([], [5]) == []


def test_output_projections_pack() -> None:
    values = np.ones((4, 128), np.float32)
    rows = {
        "model.language_model.layers.3.self_attn.o_proj.weight": "f16",
        "model.language_model.layers.0.linear_attn.out_proj.weight": "fp8",
        "model.language_model.layers.0.linear_attn.in_proj_z.weight": "fp8",
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": "fp8",
    }
    for name, dtype in rows.items():
        _name, shape, payload, found = _dense_job((name, values))
        assert shape == [4, 128]
        assert found == dtype
        assert len(payload) > 0
    _name, shape, payload, found = _dense_job(
        ("model.language_model.layers.3.self_attn.o_proj.weight", values, True)
    )
    assert shape == [4, 128]
    assert found == "fp8"
    assert len(payload) > 0


def test_fp4_roundtrip_exact_magnitudes() -> None:
    row = np.zeros(32, np.float32)
    row[:8] = [0, 0.5, 1, 1.5, 2, 3, 4, 6]
    codes, scales = quantize_rows(row.reshape(1, 32), 4)
    restored = restore_rows(codes, scales, 1, 256, 4)
    assert relative_rms(row[:8], restored[0, :8]) < 1e-6


def test_fp8_one_and_endpoint() -> None:
    row = np.zeros(128, np.float32)
    row[0] = 1
    row[1] = 448
    row[2] = -1
    codes, scales = quantize_rows(row.reshape(1, 128), 8)
    restored = restore_rows(codes, scales, 1, 128, 8)
    assert restored[0, 0] == np.float32(1)
    assert restored[0, 1] == np.float32(448)
    assert restored[0, 2] == np.float32(-1)


def test_ngram_stride_matches_fp8_row() -> None:
    matrix = np.linspace(-2, 2, 4 * 128, dtype=np.float32).reshape(4, 128)
    codes, scales = quantize_rows(matrix, 8)
    assert codes.size + scales.size == 4 * NGRAM_STRIDE
    assert ngram_kind(NGRAM_STRIDE) == "fp8"


def test_ngram_half_row_is_fp16() -> None:
    matrix = np.linspace(-2, 2, 4 * 128, dtype=np.float32).reshape(4, 128)
    blob = fp32_to_fp16_bytes(matrix)
    assert len(blob) == 4 * NGRAM_HALF_STRIDE
    restored = np.frombuffer(blob, dtype=np.float16).astype(np.float32).reshape(4, 128)
    assert relative_rms(matrix, restored) < 1e-3
    assert ngram_kind(NGRAM_HALF_STRIDE) == "half"


def test_fp8_expert_share() -> None:
    assert fp8_expert_count(41 * 256, 20) == 2099
    assert fp8_expert_count(41 * 256, 50) == 5248


def test_pure_fp4_pack_defaults_to_fp8_kv() -> None:
    from qwen4_35b_a3b.portable.quantize import kv_for_pack

    assert kv_for_pack(0) == "fp8_e4m3"
    assert kv_for_pack(20) == "half"
    assert kv_for_pack(50) == "half"


def test_pread_reports_each_chunk(tmp_path) -> None:
    path = tmp_path / "blob.bin"
    path.write_bytes(b"abcdefghij")
    fd = open_read(path)
    seen: list[int] = []
    try:
        out = bytearray(10)
        pread_into(fd, memoryview(out), on_chunk=seen.append, chunk=4)
    finally:
        os.close(fd)
    assert bytes(out) == b"abcdefghij"
    assert seen == [4, 4, 2]


class _Row:
    def __init__(self) -> None:
        self.closed = False
        self.done = 0


class _Console:
    def __init__(self, *, bars: bool, live: bool) -> None:
        self.shows_bars = bars
        self.live_decode = live
        self.opened: tuple | None = None
        self.summary = ""
        self.logged = ""

    def begin(self, phase: str, **kwargs: object) -> _Row:
        self.opened = (phase, kwargs)
        return _Row()

    def count(self, progress: _Row, done: int) -> None:
        progress.done = done

    def end(self, progress: _Row, summary: str) -> None:
        progress.closed = True
        self.summary = summary

    def log(self, line: str) -> None:
        self.logged = line


def test_load_and_decode_rows_post_counts() -> None:
    quiet = _Console(bars=False, live=False)
    assert LoadRow(quiet, 100, "weights").progress is None
    assert begin_decode(quiet) is None
    end_phase(quiet, None, "decode 1.00 tok/s (1 tok in 1.00s)")
    assert quiet.logged.startswith("decode ")
    live = _Console(bars=True, live=True)
    loading = LoadRow(live, 8, "weights")
    loading.add(4)
    loading.add(4)
    assert loading.progress is not None and loading.progress.done == 8
    loading.close()
    assert live.summary.startswith("load ")
    row = begin_decode(live)
    note_decode(live, row, 3)
    assert live.opened is not None and live.opened[0] == "decode"
    assert live.opened[1]["total"] == 0
    assert row.done == 3
    end_phase(live, row, "decode 2.00 tok/s (2 tok in 1.00s)")
    assert row.closed
    quiet_vision = VisionRow(quiet, 29)
    assert quiet_vision.progress is None
    vision = VisionRow(live, 29)
    vision.add()
    vision.add()
    assert vision.progress is not None and vision.progress.done == 2
    assert live.opened is not None and live.opened[0] == "sample"
    assert live.opened[1]["detail"] == "vision"
    assert live.opened[1]["unit"] == "layers"
    vision.close()
    assert live.summary.startswith("sample ")


def test_firing_promote_keeps_the_lower_index() -> None:
    planes = [
        (0, "model.language_model.layers.0", "gate", "down"),
        (1, "mtp.layers.0", "gate", "down"),
    ]
    hits = np.zeros((40, 256), np.uint64)
    hits[0, 1] = 5
    hits[0, 3] = 5
    hits[0, 2] = 9
    chosen = promote_hits(planes, 2, hits)
    assert chosen == {(0, 2), (0, 1)}


def test_coalesce_and_pread_rows(tmp_path) -> None:
    stride = 8
    blob = bytes(range(20)) * stride
    path = tmp_path / "rows.bin"
    path.write_bytes(blob[: 20 * stride])
    fd = open_read(path)
    try:
        out = bytearray(3 * stride)
        pread_rows(fd, [4, 1, 2], memoryview(out), stride=stride)
    finally:
        os.close(fd)
    assert bytes(out[:stride]) == blob[stride : 2 * stride]
    assert bytes(out[stride : 2 * stride]) == blob[2 * stride : 3 * stride]
    assert bytes(out[2 * stride :]) == blob[4 * stride : 5 * stride]
    assert coalesce_rows([4, 1, 2, 2]) == [(1, 2), (4, 1)]


def test_pread_into_matches_file(tmp_path) -> None:
    payload = bytes(range(256)) * 100
    path = tmp_path / "scan.bin"
    path.write_bytes(payload)
    fd = open_read(path)
    try:
        found = bytearray(len(payload))
        pread_into(fd, memoryview(found), 0, chunk=1000)
    finally:
        os.close(fd)
    assert bytes(found) == payload


def test_stream_sends_text_then_tool_fragments() -> None:
    reply = MemoryReply("qwen4_35b_a3b")
    live = Live(
        reply,
        model="qwen4_35b_a3b",
        body={"stream": True},
        search=None,
        thinking=False,
        tools=True,
    )
    live.open()
    live.push("Count")
    text_at = next(
        index
        for index, event in enumerate(reply.events)
        if event["type"] == "response.output_text.delta"
    )
    live.push(
        "\n<tool_call>\n<function=locker>\n<parameter=code>\npebble-7\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    deltas = [
        event["delta"]
        for event in reply.events
        if event["type"] == "response.function_call_arguments.delta"
    ]
    assert deltas
    assert json.loads("".join(deltas)) == {"code": "pebble-7"}
    try:
        json.loads(deltas[0])
    except json.JSONDecodeError:
        opened = None
    else:
        opened = json.loads(deltas[0])
    assert not isinstance(opened, dict)
    call_at = next(
        index
        for index, event in enumerate(reply.events)
        if event["type"] == "response.function_call_arguments.delta"
    )
    assert text_at < call_at
    live.finish(
        prompt_tokens=4,
        completion_tokens=8,
        prefill_seconds=0.2,
        decode_seconds=0.1,
        sampled_tokens=8,
        capped=False,
    )
    done = reply.events[-1]
    assert done["type"] == "response.completed"
    assert reply.sent == [b"data: [DONE]\n\n"]


def test_effort_names_are_the_card_levels() -> None:
    assert named_effort("xhigh") == "xhigh"
    assert named_effort("high") == "high"
    assert named_effort("low") == "low"
    assert named_effort("off") == "off"
    assert named_effort("none") == "off"
    assert named_effort("minimal") == "low"
    assert named_effort("medium") == "high"
    assert named_effort("max") == "xhigh"
    assert named_effort("other") == "high"
    thinking = VARIANTS["thinking"]
    instruct = VARIANTS["instruct"]
    assert thinking["temperature"] == 1.0
    assert thinking["top_p"] == 0.95
    assert thinking["top_k"] == 20
    assert thinking["presence_penalty"] == 0.0
    assert instruct["temperature"] == 0.7
    assert instruct["top_p"] == 0.8
    assert instruct["top_k"] == 20
    assert instruct["presence_penalty"] == 1.5


def test_sampler_reads_the_registry_variant() -> None:
    from types import SimpleNamespace

    from qwen4_35b_a3b.portable.turn import _sampler

    stored = {
        "temperature": 0.85,
        "top_p": 0.95,
        "top_k": 20,
        "presence_penalty": 0.0,
        "min_p": 0.05,
        "repetition_penalty": 1.05,
    }
    selection = SimpleNamespace(
        sampling=None,
        variant=None,
        default_variant="draw",
        variants={"draw": stored},
    )
    drawn = _sampler(selection, {})
    assert drawn["temperature"] == 0.85
    assert drawn["min_p"] == 0.05
    assert drawn["repetition_penalty"] == 1.05
    bare = SimpleNamespace(sampling=None, variant=None, default_variant=None, variants=None)
    with pytest.raises(LookupError, match="sampling card"):
        _sampler(bare, {})
    cleared = _sampler(selection, {"temperature": 0.2, "min_p": 0.0, "repetition_penalty": 1.0})
    assert cleared["temperature"] == 0.2
    assert cleared["min_p"] == 0.0
    assert cleared["repetition_penalty"] == 1.0
    assert "seed" not in cleared
    assert "seed" not in _sampler(selection, {"seed": 7})
    assert "seed" not in _sampler(selection, {"seed": True})


def test_positive_temperature_draws_a_fresh_uniform() -> None:
    from qwen4_35b_a3b.portable.sampling import draw_seed

    assert draw_seed(7, 3) == (7 + 3) & 0xFFFFFFFF
    assert draw_seed(7, 4) != draw_seed(7, 3)
    assert draw_seed(0xFFFFFFFF, 1) == 1
    fresh = {draw_seed(None, 10) for _ in range(8)}
    assert len(fresh) > 1


def test_thinking_stays_open_until_reasoning_text() -> None:
    assert trace_open("")
    assert trace_open("\n")
    assert trace_open("</thi")
    assert not trace_open("read the file")
    assert suppress_trace("", 0)
    assert suppress_trace("read the file", 3)
    assert not suppress_trace("read the file", 8)


def test_stream_sends_reasoning_before_the_reply() -> None:
    reply = MemoryReply("qwen4_35b_a3b")
    live = Live(
        reply,
        model="qwen4_35b_a3b",
        body={"stream": True},
        search=None,
        thinking=True,
        tools=False,
    )
    live.open()
    live.push("<think>\n")
    live.push("plan ")
    live.push("the step")
    live.push("</think>\nCount")
    reasoning = [
        event["delta"]
        for event in reply.events
        if event["type"] == "response.reasoning_text.delta"
    ]
    text = [
        event["delta"] for event in reply.events if event["type"] == "response.output_text.delta"
    ]
    assert reasoning == ["plan ", "the step"]
    assert text == ["Count"]
    reason_at = next(
        index
        for index, event in enumerate(reply.events)
        if event["type"] == "response.reasoning_text.delta"
    )
    text_at = next(
        index
        for index, event in enumerate(reply.events)
        if event["type"] == "response.output_text.delta"
    )
    assert reason_at < text_at
    live.finish(
        prompt_tokens=1,
        completion_tokens=2,
        prefill_seconds=0.1,
        decode_seconds=0.1,
        sampled_tokens=2,
        capped=False,
    )
    done = next(
        event["item"]
        for event in reply.events
        if event["type"] == "response.output_item.done" and event["item"]["type"] == "reasoning"
    )
    assert done["summary"] == [{"type": "summary_text", "text": "plan the step"}]
    assert growth("plan", "plan the") == " the"
    assert growth("planX", "plan the") == " the"


def test_fp8_scales_keep_the_rotated_halves_apart() -> None:
    from qwen4_35b_a3b.portable.kv import (
        dequantize_head,
        pack_record,
        quantize_head,
        record_bytes,
    )

    row = np.zeros(256, dtype=np.float32)
    row[:32] = 1.0
    row[32:64] = 100.0
    codes, scales = quantize_head(row)
    assert int(scales[0]) < int(scales[1])
    restored = dequantize_head(codes, scales)
    assert abs(float(restored[0]) - 1.0) < 0.1
    assert abs(float(restored[40]) - 100.0) < 8.0
    assert int(restored[64]) == 0
    packed = pack_record(codes, scales)
    assert len(packed) == record_bytes("fp8") == 264
    assert packed[256:264] == bytes(int(item) for item in scales)


def test_prefix_planes_keep_the_filled_positions() -> None:
    count = 3
    ctx = 8
    raw = bytearray(40 * ctx * 512)
    for plane in range(40):
        start = plane * ctx * 512
        raw[start : start + count * 512] = bytes([plane + 1]) * (count * 512)
        raw[start + count * 512] = 9
    packed = pack_planes(bytes(raw), count, ctx)
    restored = unpack_planes(packed, count, ctx)
    for plane in range(40):
        start = plane * ctx * 512
        assert restored[start : start + count * 512] == bytes([plane + 1]) * (count * 512)
        assert restored[start + count * 512] == 0


def test_context_grows_by_a_step_until_the_window() -> None:
    assert context_target(24956, CONTEXT_STEP) == 28672
    assert context_target(CONTEXT_STEP, CONTEXT_STEP) == CONTEXT_STEP
    assert context_target(CONTEXT_CAP, CONTEXT_STEP) == CONTEXT_CAP
    with pytest.raises(RuntimeError, match="context window"):
        context_target(CONTEXT_CAP + 1, CONTEXT_STEP)
    with pytest.raises(RuntimeError, match="key cache"):
        pack_planes(bytes(40 * 8 * 512), 9, 8)


def test_ngram_cache_leaves_room_for_the_full_key_cache() -> None:
    assert ngram_cache_budget(0, CONTEXT_STEP) == 0
    room = kv_bytes(CONTEXT_CAP) + kv_bytes(CONTEXT_CAP - CONTEXT_STEP)
    room += 512 * 1024 * 1024 + 100
    assert ngram_cache_budget(room, CONTEXT_STEP) == 100


def test_cached_rows_are_not_read_again() -> None:
    stride = 16
    fd, path = tempfile.mkstemp()
    os.write(fd, b"".join(bytes([row]) * stride for row in range(8)))
    os.close(fd)
    cache = RowCache(8 * (stride + 256), stride=stride)
    fd = open_read(path)
    try:
        first = bytearray(3 * stride)
        read_rows(fd, [2, 0, 2], memoryview(first), cache, stride=stride)
        assert len(cache) == 2
        assert first[:stride] == bytes([2]) * stride
        assert first[stride : 2 * stride] == bytes([0]) * stride
        assert first[2 * stride :] == bytes([2]) * stride
        os.close(fd)
        fd = -1
        second = bytearray(stride)
        read_rows(fd, [0], memoryview(second), cache, stride=stride)
        assert second == bytes([0]) * stride
    finally:
        if fd >= 0:
            os.close(fd)
        os.unlink(path)


def test_tool_choice_none_keeps_the_tool_list_in_the_prompt() -> None:
    from qwen4_35b_a3b.portable.turn import _messages, _tools_enabled

    body = {
        "input": "Call read_file with path console.py.",
        "tool_choice": "none",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                },
            }
        ],
    }
    _messages_out, tools, _images, _videos = _messages(body)
    assert tools is not None
    assert tools[0]["function"]["name"] == "read_file"
    assert _tools_enabled(body) is False
    assert _messages_out[-1]["role"] == "user"


@pytest.mark.skipif(__import__("sys").platform != "darwin", reason="Metal firing log")
def test_finished_request_writes_the_firing_log(tmp_path, monkeypatch) -> None:
    from types import SimpleNamespace

    from harness.analyze_experts_firing import plane_totals, request_totals
    from qwen4_35b_a3b.metal41.firing import RouteScratch, finish_request, idle_heartbeat

    monkeypatch.setattr("qwen4_35b_a3b.metal41.firing.telemetry_dir", lambda folder: tmp_path)
    monkeypatch.setattr("qwen4_35b_a3b.metal41.firing.QUIET_SECONDS", 0)
    routes = RouteScratch()
    routes.prefill[1, 7] = 4
    routes.decode[1, 7] = 2
    routes.prefill_tokens = 3
    routes.decode_tokens = 5
    engine = SimpleNamespace(
        routes=routes,
        widths=np.array([8, 4], dtype=np.uint8),
        _route_plane=0,
        _pull_route_hist=lambda plane=None: None,
        _clear_route_hist=lambda plane=None: None,
        _bind_route_plane=lambda plane: None,
    )
    runtime = SimpleNamespace(
        engine=engine,
        record=SimpleNamespace(root=tmp_path / "pack"),
        _turn_done=True,
        _cached_tokens=9,
        _prefill_seconds=1.5,
        _decode_seconds=2.5,
        _firing_open=True,
    )
    finish_request(runtime, SimpleNamespace(folder="example-pack"), complete=True)
    idle_heartbeat(runtime)
    prefill, decode = plane_totals(tmp_path / "firing.sqlite")
    assert int(prefill[1, 7]) == 4
    assert int(decode[1, 7]) == 2
    totals = request_totals(tmp_path / "firing.sqlite")
    assert totals["requests"] == 1
    assert totals["prefill_tokens"] == 3
    assert totals["decode_tokens"] == 5
    assert totals["cached_tokens"] == 9


def test_foem_turns_default_and_setter(tmp_path) -> None:
    from favlo.registry import load_registry, save_registry
    from qwen4_35b_a3b.portable.turns import DEFAULT_TURNS, foem_turns, set_foem_turns

    save_registry({"version": 1, "models": {}}, tmp_path)
    assert foem_turns(tmp_path) == DEFAULT_TURNS
    assert set_foem_turns(8, tmp_path) == 8
    assert foem_turns(tmp_path) == 8
    assert load_registry(tmp_path)["foem_turns"] == 8


def test_foem_replay_default_and_newest_turns(tmp_path) -> None:
    from favlo.registry import load_registry, save_registry
    from qwen4_35b_a3b.portable.turns import (
        DEFAULT_REPLAY,
        foem_replay,
        load_turn,
        replay_turns,
        set_foem_replay,
        write_turn,
    )

    save_registry({"version": 1, "models": {}}, tmp_path)
    assert foem_replay(tmp_path) == DEFAULT_REPLAY
    assert set_foem_replay(4, tmp_path) == 4
    assert foem_replay(tmp_path) == 4
    assert load_registry(tmp_path)["foem_replay"] == 4
    for token in (1, 2, 3):
        write_turn("example-pack", [token], [token + 10], [], [], home=tmp_path, root=tmp_path)
    newest = replay_turns("example-pack", 2, tmp_path)
    assert [load_turn(path)["prompt"] for path in newest] == [[2], [3]]


def test_finished_turn_is_stored_and_capped(tmp_path) -> None:
    from types import SimpleNamespace

    from favlo.registry import save_registry
    from qwen4_35b_a3b.portable.turns import finish_store, list_turns, load_turn, set_foem_turns

    save_registry({"version": 1, "models": {}}, tmp_path)
    set_foem_turns(2, tmp_path)
    runtime = SimpleNamespace(
        record=SimpleNamespace(root=tmp_path / "example-pack"),
        _turn_done=True,
        _foem_prompt=[1, 2, 3],
        _foem_decode=[4, 5],
        _foem_images=[b"still"],
        _foem_videos=[(b"clip", 8.0)],
    )
    finish_store(runtime, SimpleNamespace(folder="example-pack"), complete=True, home=tmp_path, root=tmp_path)
    runtime._foem_prompt = [9]
    runtime._foem_decode = [10]
    runtime._foem_images = []
    runtime._foem_videos = []
    finish_store(runtime, SimpleNamespace(folder="example-pack"), complete=True, home=tmp_path, root=tmp_path)
    runtime._foem_prompt = [11]
    finish_store(runtime, SimpleNamespace(folder="example-pack"), complete=True, home=tmp_path, root=tmp_path)
    stored = list_turns("example-pack", tmp_path)
    assert len(stored) == 2
    first = load_turn(stored[0])
    assert first["prompt"] == [9]
    last = load_turn(stored[1])
    assert last["prompt"] == [11]


def test_cancelled_turn_is_not_stored(tmp_path) -> None:
    from types import SimpleNamespace

    from favlo.registry import save_registry
    from qwen4_35b_a3b.portable.turns import finish_store, list_turns

    save_registry({"version": 1, "models": {}}, tmp_path)
    runtime = SimpleNamespace(
        record=SimpleNamespace(root=tmp_path / "example-pack"),
        _turn_done=True,
        _foem_prompt=[1, 2],
        _foem_decode=[3],
        _foem_images=[],
        _foem_videos=[],
    )
    finish_store(runtime, SimpleNamespace(folder="example-pack"), complete=False, home=tmp_path, root=tmp_path)
    assert list_turns("example-pack", tmp_path) == []


def test_nearest_when_the_gram_is_missing() -> None:
    from qwen4_35b_a3b.portable.calibrate import _choose

    weight = np.ones((32, 256), np.float32)
    blob, record = _choose(weight, np.zeros((1, 1), np.float32), live=False)
    assert record["kept"] == "nearest"
    assert len(blob) > 0


@pytest.mark.skipif(__import__("sys").platform != "darwin", reason="Metal firing log")
def test_stopped_request_does_not_write_the_firing_log(tmp_path, monkeypatch) -> None:
    from types import SimpleNamespace

    from qwen4_35b_a3b.metal41.firing import RouteScratch, finish_request, idle_heartbeat

    monkeypatch.setattr("qwen4_35b_a3b.metal41.firing.telemetry_dir", lambda folder: tmp_path)
    monkeypatch.setattr("qwen4_35b_a3b.metal41.firing.QUIET_SECONDS", 0)
    runtime = SimpleNamespace(
        engine=SimpleNamespace(
            routes=RouteScratch(),
            widths=np.array([4], dtype=np.uint8),
            _route_plane=0,
            _pull_route_hist=lambda plane=None: None,
            _clear_route_hist=lambda plane=None: None,
            _bind_route_plane=lambda plane: None,
        ),
        record=SimpleNamespace(root=tmp_path / "pack"),
        _turn_done=False,
        _firing_open=True,
    )
    finish_request(runtime, SimpleNamespace(folder="example-pack"), complete=False)
    idle_heartbeat(runtime)
    assert not (tmp_path / "firing.sqlite").exists()


def test_a_later_turn_shares_the_prompt_boundary() -> None:
    from favlo.registry import resolve
    from qwen4_35b_a3b.portable.chat import encode_chat

    try:
        root = resolve("qwen4_35b_a3b").path
    except LookupError:
        pytest.skip("packed record is not installed")
    if not (root / "tokenizer.json").is_file() and not (root / "tokenizer-compat" / "tokenizer.json").is_file():
        pytest.skip("packed record is not installed")
    first = [{"role": "user", "content": "Describe the picture."}]
    follow = [
        *first,
        {
            "role": "assistant",
            "reasoning_content": "The horse is running.",
            "content": "The picture shows a horse running.",
        },
        {"role": "user", "content": "Build ledger.py."},
    ]
    for thinking in (True, False):
        prompt = encode_chat(root, first, None, thinking, preserve_thinking=False)
        nxt = encode_chat(root, follow, None, thinking, preserve_thinking=False)
        assert nxt[: len(prompt)] == prompt
    kept_prompt = encode_chat(root, first, None, True, preserve_thinking=True)
    kept = encode_chat(root, follow, None, True, preserve_thinking=True)
    assert kept[: len(kept_prompt)] == kept_prompt


def test_prompt_boundary_is_pinned_before_the_reply() -> None:
    from pathlib import Path
    from qwen4_35b_a3b.portable.turn import _keep_boundary, _keep_prefix

    class Store:
        def __init__(self) -> None:
            self.pinned = None

        def pin(self, path) -> None:
            self.pinned = path

    class Session:
        def __init__(self) -> None:
            self.notes: list[list[int]] = []
            self.store = Store()
            self.tokens: list[int] = []

        def note(self, tokens) -> None:
            self.tokens = list(tokens)
            self.notes.append(list(tokens))

        def flush(self):
            return Path("boundary.bin")

    session = Session()
    _keep_boundary(session, None, [1, 2, 3])
    _keep_prefix(session, None, [1, 2, 3], [4])
    assert session.notes == [[1, 2, 3], [1, 2, 3, 4]]
    assert session.store.pinned == Path("boundary.bin")


def test_omitted_preserve_thinking_keeps_earlier_traces() -> None:
    from types import SimpleNamespace

    from qwen4_35b_a3b.portable.sampling import PRESERVE_THINKING
    from qwen4_35b_a3b.portable.turn import _preserve

    assert PRESERVE_THINKING is True
    assert _preserve({}, SimpleNamespace()) is True
    assert _preserve({}, SimpleNamespace(preserve_thinking=False)) is False
    assert _preserve({"preserve_thinking": False}, SimpleNamespace(preserve_thinking=True)) is False


def test_setup_writes_preserve_thinking(tmp_path) -> None:
    from favlo.registry import load_registry, register_quantized
    from qwen4_35b_a3b.portable.quantize import record_preserve_thinking

    folder = tmp_path / "models" / "packed"
    folder.mkdir(parents=True)
    (folder / "manifest.json").write_text(json.dumps({"complete": True}))
    source = tmp_path / "bf16"
    source.mkdir()
    register_quantized(
        "packed",
        source=source,
        alias=None,
        directory=folder,
        root=tmp_path,
        pipeline="qwen4_35b_a3b",
        runtime="portable",
    )
    record_preserve_thinking("packed", root=tmp_path)
    assert load_registry(tmp_path)["models"]["packed"]["preserve_thinking"] is True


def test_parallel_expert_scores_match_the_stacked_plane() -> None:
    from concurrent.futures import ThreadPoolExecutor

    from qwen4_35b_a3b.portable.quantize import _plane_scores, _score_stack

    stack = np.random.default_rng(0).standard_normal((4, 2, 256)).astype(np.float32)
    with ThreadPoolExecutor(max_workers=2) as pool:
        scored = _score_stack(stack, pool)
    assert np.allclose(scored, _plane_scores(stack))


def test_image_span_matches_the_packed_matrix() -> None:
    from qwen4_35b_a3b.portable.quantize import _image_span, _pack_matrix

    matrix = np.random.default_rng(1).standard_normal((2, 32)).astype(np.float32)
    wider = np.random.default_rng(1).standard_normal((3, 64)).astype(np.float32)
    for values in (matrix, wider):
        rows, width = values.shape
        for bits in (4, 8):
            assert _image_span(rows, width, bits) == len(_pack_matrix(values, bits))


def _bf16_checkout(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.mkdir(parents=True)
    header: dict[str, dict] = {}
    blobs: list[bytes] = []
    cursor = 0
    for name, array in arrays.items():
        words = np.ascontiguousarray(array, np.float32).view(np.uint32) >> np.uint32(16)
        raw = words.astype(np.uint16).tobytes()
        header[name] = {
            "dtype": "BF16",
            "shape": [int(part) for part in array.shape],
            "data_offsets": [cursor, cursor + len(raw)],
        }
        blobs.append(raw)
        cursor += len(raw)
    encoded = json.dumps(header).encode()
    (path / "model.safetensors").write_bytes(len(encoded).to_bytes(8, "little") + encoded + b"".join(blobs))


def _tiny_checkpoint(root: Path) -> tuple[Path, Path]:
    arrays: dict[str, np.ndarray] = {
        "model.language_model.norm.weight": np.arange(8, dtype=np.float32),
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": np.ones((4, 128), np.float32),
        "model.language_model.layers.0.ngram_embedding.shard_0": np.linspace(-1, 1, 2 * 128, dtype=np.float32).reshape(2, 128),
    }
    rng = np.random.default_rng(2)
    for layer in (0, 1):
        for kind in ("gate_up_proj", "down_proj"):
            name = f"model.language_model.layers.{layer}.mlp.experts.{kind}"
            arrays[name] = rng.standard_normal((256, 2, 256)).astype(np.float32)
    source = root / "bf16"
    _bf16_checkout(source, arrays)
    return source, root / "packed"


def test_quantize_rewrites_a_torn_expert_span_and_resumes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from qwen4_35b_a3b.portable.quantize import quantize

    source, output = _tiny_checkpoint(tmp_path)
    quantize(source, output, expert_fp8=50, alias=None, root=tmp_path)
    images = output / "experts" / "images.bin"
    good = images.read_bytes()
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["complete"] is True
    assert manifest["source"] == source.name
    assert manifest["experts"]["bytes"] == len(good)
    assert manifest["ngram"]["stride"] == NGRAM_HALF_STRIDE
    assert manifest["ngram"]["dtype"] == "f16"
    assert (output / "ngram.bin").stat().st_size == 2 * NGRAM_HALF_STRIDE
    torn = bytearray(good)
    torn[-1] ^= 0xFF
    images.write_bytes(torn)
    (output / "manifest.json").unlink()
    quantize(source, output, expert_fp8=50, alias=None, root=tmp_path)
    assert images.read_bytes() == good

    def fail(_matrix: np.ndarray) -> float:
        raise AssertionError("rescored")

    monkeypatch.setattr("qwen4_35b_a3b.portable.quantize._score_matrix", fail)
    monkeypatch.setattr("qwen4_35b_a3b.portable.quantize._pack_expert", fail)
    (output / "manifest.json").unlink()
    quantize(source, output, expert_fp8=50, alias=None, root=tmp_path)
    assert images.read_bytes() == good


def _firing_log(path: Path, layer: int, hits: int) -> None:
    import sqlite3

    counts = np.full(256, hits, np.uint32).tobytes()
    zeros = np.zeros(256, np.uint32).tobytes()
    db = sqlite3.connect(path)
    db.executescript(
        """
        CREATE TABLE request (
            id INTEGER PRIMARY KEY,
            record TEXT NOT NULL,
            prefill_tokens INTEGER NOT NULL,
            decode_tokens INTEGER NOT NULL,
            complete INTEGER NOT NULL
        );
        CREATE TABLE layer_hits (
            request_id INTEGER NOT NULL,
            layer INTEGER NOT NULL,
            prefill BLOB NOT NULL,
            decode BLOB NOT NULL
        );
        """
    )
    db.execute(
        "INSERT INTO request (record, prefill_tokens, decode_tokens, complete) VALUES (?, 1, 0, 1)",
        ("req",),
    )
    db.execute(
        "INSERT INTO layer_hits (request_id, layer, prefill, decode) VALUES (1, ?, ?, ?)",
        (layer, counts, zeros),
    )
    db.commit()
    db.close()


def test_firing_resume_keeps_the_stored_order_when_the_log_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qwen4_35b_a3b.portable.quantize import quantize

    source, output = _tiny_checkpoint(tmp_path)
    log = tmp_path / "firing.sqlite"
    _firing_log(log, 0, 1)
    quantize(source, output, expert_fp8=50, promote="firing", firing=log, alias=None, root=tmp_path)
    images = output / "experts" / "images.bin"
    good = images.read_bytes()
    (output / "manifest.json").unlink()
    log.unlink()
    _firing_log(log, 1, 9)

    def fail(_path: Path) -> np.ndarray:
        raise AssertionError("reread")

    monkeypatch.setattr("qwen4_35b_a3b.portable.quantize.hit_matrix", fail)
    quantize(source, output, expert_fp8=50, promote="firing", firing=log, alias=None, root=tmp_path)
    assert images.read_bytes() == good


def test_changed_firing_log_resets_before_the_order_is_stored(tmp_path: Path) -> None:
    from qwen4_35b_a3b.portable.quantize import _open_progress

    output = tmp_path / "packed"
    output.mkdir()
    (output / "resident.bin").write_bytes(b"partial")
    (output / "quantize_progress.json").write_text(
        json.dumps(
            {
                "expert_fp8_percent": 50,
                "promote": "firing",
                "source": "bf16",
                "planes": 2,
                "firing_bytes": 1,
                "firing_mtime_ns": 1,
            }
        )
    )
    body, _path = _open_progress(
        output,
        {
            "expert_fp8_percent": 50,
            "promote": "firing",
            "source": "bf16",
            "planes": 2,
            "firing_bytes": 2,
            "firing_mtime_ns": 2,
        },
    )
    assert body["experts"] == []
    assert not (output / "resident.bin").exists()


def test_corrupt_progress_resets_the_partial_pack(tmp_path: Path) -> None:
    from qwen4_35b_a3b.portable.quantize import _open_progress

    output = tmp_path / "packed"
    output.mkdir()
    (output / "quantize_progress.json").write_text("{")
    (output / "resident.bin").write_bytes(b"torn")
    body, _path = _open_progress(
        output,
        {"expert_fp8_percent": 50, "promote": "error", "source": "bf16", "planes": 2},
    )
    assert body["scores"] == []
    assert not (output / "resident.bin").exists()


def test_output_limit_comes_from_the_request_then_the_registry() -> None:
    from types import SimpleNamespace

    from qwen4_35b_a3b.portable.turn import _limit

    open_row = SimpleNamespace(max_tokens=None)
    assert _limit({}, open_row) is None
    assert _limit({"max_output_tokens": 32}, open_row) == 32
    assert _limit({"max_tokens": 16}, open_row) == 16
    assert _limit({"max_output_tokens": 32, "max_tokens": 16}, open_row) == 32
    capped = SimpleNamespace(max_tokens=64)
    assert _limit({}, capped) == 64
    assert _limit({"max_output_tokens": 8}, capped) == 8
    assert _limit({"max_tokens": 0}, capped) == 0
    assert _limit({"max_output_tokens": "nope"}, capped) == 64


def test_finished_record_with_a_different_budget_is_kept(tmp_path: Path) -> None:
    from qwen4_35b_a3b.portable.quantize import quantize

    source = tmp_path / "bf16"
    encoded = b"{}"
    source.mkdir()
    (source / "model.safetensors").write_bytes(len(encoded).to_bytes(8, "little") + encoded)
    output = tmp_path / "packed"
    output.mkdir()
    sentinel = b"installed"
    (output / "resident.bin").write_bytes(sentinel)
    (output / "manifest.json").write_text(
        json.dumps({"complete": True, "expert_fp8_percent": 20, "promote": "error", "source": "bf16"})
    )
    with pytest.raises(RuntimeError, match="does not match"):
        quantize(source, output, expert_fp8=50, alias=None, root=tmp_path)
    assert (output / "resident.bin").read_bytes() == sentinel


def test_vision_kernel_bind_calls_memory_bind(monkeypatch) -> None:
    from qwen4_35b_a3b.portable import vision

    bound: list[tuple[int, object, int]] = []

    class Encoder:
        def setComputePipelineState_(self, _state) -> None:
            return None

        def setBytes_length_atIndex_(self, _raw, _length, _index) -> None:
            return None

    class Lib:
        pipelines = {"vision_residual": object()}

    class Engine:
        lib = Lib()

    def fake_bind(_encoder, index, handle, offset=0) -> None:
        bound.append((index, handle, offset))

    monkeypatch.setattr("favlo.memory.bind", fake_bind)
    vision._bind(Encoder(), [], Engine(), "vision_residual", ("left", ("right", 16)), ())
    assert bound == [(0, "left", 0), (1, "right", 16)]


def test_video_pairs_and_timestamps_follow_the_temporal_patch() -> None:
    from qwen4_35b_a3b.portable.vision import (
        expand_video_ids,
        pair_frames,
        sample_indices,
        timestamps,
        video_size,
    )

    frames = [np.full((2, 2, 3), index, np.uint8) for index in range(3)]
    pairs = pair_frames(frames)
    assert len(pairs) == 2
    assert np.array_equal(pairs[1][0], pairs[1][1])
    indices = sample_indices(9, 24.0, 8.0)
    assert indices == [0, 3, 5, 8]
    assert sample_indices(9, 24.0, 2.0) == indices
    assert timestamps(indices, 24.0) == pytest.approx([0.0625, 6.5 / 24])
    assert video_size(4, 480, 832) == (480, 832)
    ids, spans = expand_video_ids(
        [9, 2, 3, 4],
        [[(1.0, 2)]],
        video_id=2,
        vision_start=9,
        vision_end=3,
        encode_text=lambda text: [7, 7] if text == "<1.0 seconds>" else [],
    )
    assert spans == [3]
    assert ids == [7, 7, 9, 2, 2, 3, 4]
    from pathlib import Path

    from qwen4_35b_a3b.portable.vision import _sample_frames

    blob = (Path(__file__).resolve().parents[1] / "tests" / "assets" / "favlo-horse.mp4").read_bytes()

    sampled, source, picked = _sample_frames(blob, 8.0)
    assert source == 24.0
    assert picked == indices
    assert len(sampled) == 4
    assert sampled[0].shape == (480, 832, 3)


def test_cuda_int4_image_and_kv_record() -> None:
    from qwen4_35b_a3b.cuda.layout import INT4_IMAGE, KV_RECORD, atlas_bytes, expert_image_bytes, kv_bytes
    from qwen4_35b_a3b.cuda.qplane import pack_q4k, pack_q8_0, unpack_q4k, unpack_q8_0

    assert expert_image_bytes() == 1_769_472
    assert INT4_IMAGE == 1_769_472
    assert atlas_bytes() == 40 * 256 * 1_769_472
    assert KV_RECORD == 288
    assert kv_bytes(4096) == 40 * 4096 * 288
    rng = np.random.default_rng(0)
    q4 = rng.normal(0.0, 0.02, (4, 512)).astype(np.float32)
    restored = unpack_q4k(pack_q4k(q4), 4, 512)
    assert float(np.max(np.abs(q4 - restored))) < 0.01
    q8 = rng.normal(0.0, 0.02, (4, 2048)).astype(np.float32)
    restored8 = unpack_q8_0(pack_q8_0(q8), 4, 2048)
    assert float(np.max(np.abs(q8 - restored8))) < 0.001
    from qwen4_35b_a3b.cuda.convert import pack_ngram_i8
    from qwen4_35b_a3b.cuda.layout import NGRAM_STRIDE

    half = rng.normal(0.0, 0.2, (3, 128)).astype(np.float16)
    packed = pack_ngram_i8(half.tobytes())
    assert len(packed) == 3 * NGRAM_STRIDE
    rows = np.frombuffer(packed, dtype=np.uint8).reshape(3, NGRAM_STRIDE)
    scale = rows[:, :4].copy().view(np.float32).reshape(3)
    codes = rows[:, 4:].view(np.int8).astype(np.float32)
    restored_n = codes * scale[:, None]
    assert float(np.max(np.abs(half.astype(np.float32) - restored_n))) < 0.01


def test_cuda_prefix_planes_keep_the_filled_positions() -> None:
    from qwen4_35b_a3b.cuda.prefix import pack_planes, unpack_planes

    ctx = 8
    count = 3
    record = 288
    raw = bytes((index % 251) for index in range(40 * ctx * record))
    packed = pack_planes(raw, count, ctx, record)
    assert len(packed) == 40 * count * record
    restored = unpack_planes(packed, count, ctx, record)
    for plane in range(40):
        start = plane * ctx * record
        assert restored[start : start + count * record] == raw[start : start + count * record]
        assert restored[start + count * record : start + ctx * record] == bytes( (ctx - count) * record)


def test_windows_read_at_matches_the_file(tmp_path) -> None:
    from qwen4_35b_a3b.portable.layout import open_read, read_at

    path = tmp_path / "blob.bin"
    path.write_bytes(b"abcdefghij")
    fd = open_read(path)
    try:
        assert read_at(fd, 4, 3) == b"defg"
        assert read_at(fd, 10, 0) == b"abcdefghij"
    finally:
        os.close(fd)
