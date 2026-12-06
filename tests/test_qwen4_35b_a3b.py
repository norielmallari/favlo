"""Pack math and pread layout for qwen4_35b_a3b."""

from __future__ import annotations

import json
import os

import numpy as np

from favlo.reply import MemoryReply
from qwen4_35b_a3b.portable.codec import (
    NGRAM_STRIDE,
    quantize_rows,
    relative_rms,
    restore_rows,
)
from qwen4_35b_a3b.portable.layout import coalesce_rows, pread_into, pread_rows
from qwen4_35b_a3b.portable.prefix import pack_planes, unpack_planes
from qwen4_35b_a3b.portable.quantize import fp8_expert_count
from qwen4_35b_a3b.portable.stream import Live, growth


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


def test_fp8_expert_share() -> None:
    assert fp8_expert_count(41 * 256, 20) == 2099


def test_coalesce_and_pread_rows(tmp_path) -> None:
    stride = 8
    blob = bytes(range(20)) * stride
    path = tmp_path / "rows.bin"
    path.write_bytes(blob[: 20 * stride])
    fd = os.open(path, os.O_RDONLY)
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
    fd = os.open(path, os.O_RDONLY)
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
    assert growth("plan", "plan the") == " the"
    assert growth("planX", "plan the") == " the"


def test_prefix_planes_keep_the_filled_positions() -> None:
    count = 3
    raw = bytearray(40 * 16384 * 512)
    for plane in range(40):
        start = plane * 16384 * 512
        raw[start : start + count * 512] = bytes([plane + 1]) * (count * 512)
        raw[start + count * 512] = 9
    packed = pack_planes(bytes(raw), count)
    restored = unpack_planes(packed, count)
    for plane in range(40):
        start = plane * 16384 * 512
        assert restored[start : start + count * 512] == bytes([plane + 1]) * (count * 512)
        assert restored[start + count * 512] == 0
