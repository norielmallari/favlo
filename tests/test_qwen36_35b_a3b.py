"""Shader checks for the Qwen3.6-35B-A3B pipeline. They do not load a checkpoint."""

from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from qwen36_35b_a3b.metal41.atlas import atlas_slots
from qwen36_35b_a3b.metal41.cache import (
    cache_bytes,
    fit_positions,
    kv_buffer_bytes,
    kv_mode,
    max_position,
    repack_plane,
)
from qwen36_35b_a3b.metal41.checks import run_checks
from qwen36_35b_a3b.metal41.formats import (
    EXPERT_FP8,
    EXPERT_IMAGE,
    dequant_fp4,
    dequant_fp8,
    expert_file_bytes,
    expert_offsets,
    fp4_image,
    fp8_image,
    promote_count,
    promoted_indices,
    quantize_fp4,
    quantize_fp8,
)
from qwen36_35b_a3b.metal41.forward import (
    ThinkBudget,
    _sample,
    decode_steps,
    limit_keeps_piece,
)
from qwen36_35b_a3b.portable.tools import (
    StreamText,
    completion_fields,
    function_has_parameters,
    parse_tool_calls,
    required_function,
)


def test_open_runtime_forwards_owner(monkeypatch: pytest.MonkeyPatch) -> None:
    from qwen36_35b_a3b.metal41.runtime import open_device

    captured: dict[str, object] = {}

    def fake(path: Path, **kwargs: object) -> str:
        captured["path"] = path
        captured.update(kwargs)
        return "runtime"

    monkeypatch.setattr("qwen36_35b_a3b.metal41.runtime.Qwen36Runtime", fake)
    assert open_device(Path("record"), owner="qwen36_35b_a3b:7") == "runtime"
    assert captured["owner"] == "qwen36_35b_a3b:7"
    assert "max_memory" not in captured


def test_a_missing_record_keeps_the_passed_owner(tmp_path: Path) -> None:
    from qwen36_35b_a3b.metal41.forward import Qwen36Runtime

    owner = "qwen36_35b_a3b:7"
    held: dict[str, str] = {}

    class _Probe(Qwen36Runtime):
        def __init__(self, path: Path, **kwargs: object) -> None:
            try:
                super().__init__(path, **kwargs)
            except FileNotFoundError:
                held["owner"] = self._owner
                raise

    with pytest.raises(FileNotFoundError):
        _Probe(tmp_path, owner=owner)
    assert held["owner"] == owner


def test_a_missing_record_mints_an_owner(tmp_path: Path) -> None:
    from qwen36_35b_a3b.metal41.forward import Qwen36Runtime

    held: dict[str, str] = {}

    class _Probe(Qwen36Runtime):
        def __init__(self, path: Path, **kwargs: object) -> None:
            try:
                super().__init__(path, **kwargs)
            except FileNotFoundError:
                held["owner"] = self._owner
                raise

    with pytest.raises(FileNotFoundError):
        _Probe(tmp_path)
    minted = held["owner"]
    assert minted.startswith("qwen36_35b_a3b:")
    assert minted != "qwen36_35b_a3b:7"


def test_partial_grid_matches_the_span_launch() -> None:
    from qwen36_35b_a3b.metal41.forward import _MERGE_THREADS, _PARTIAL_GROUPS, _PARTIAL_THREADS
    from qwen36_35b_a3b.metal41.span import (
        _MERGE_THREADS as span_merge,
        _PARTIAL_GROUPS as span_groups,
        _PARTIAL_THREADS as span_threads,
    )

    assert (span_merge, span_groups, span_threads) == (
        _MERGE_THREADS,
        _PARTIAL_GROUPS,
        _PARTIAL_THREADS,
    )


def test_fp4_tie_picks_the_even_code() -> None:
    block = np.zeros((1, 32), dtype=np.float32)
    block[0, 0] = 6.0
    block[0, 1] = 0.75
    packed, scales = quantize_fp4(block)
    restored = dequant_fp4(packed, scales, 1, 32)
    assert restored[0, 0] == np.float32(6.0)
    assert restored[0, 1] == np.float32(1.0)


def test_default_pack_leaves_out_mtp_experts() -> None:
    from qwen36_35b_a3b.metal41.convert import LANGUAGE_EXPERTS
    from qwen36_35b_a3b.metal41.fetch import record_bytes
    from qwen36_35b_a3b.metal41.formats import EXPERT_FP8, EXPERT_IMAGE, promote_count

    language = promote_count(20, LANGUAGE_EXPERTS)
    experts = language * EXPERT_FP8 + (LANGUAGE_EXPERTS - language) * EXPERT_IMAGE
    assert record_bytes(20) == experts + 3_082_002_816
    assert record_bytes(0) == LANGUAGE_EXPERTS * EXPERT_IMAGE + 3_082_002_816


def test_expert_budget_keeps_the_lower_index() -> None:
    assert promote_count(20, 10240) == 2048
    assert promote_count(20, 256) == 51
    assert promote_count(0, 10240) == 0
    assert promote_count(0, 256) == 0
    assert promote_count(100, 10240) == 10240
    assert promote_count(100, 256) == 256
    with pytest.raises(ValueError, match="outside 0..100"):
        promote_count(-1, 256)
    with pytest.raises(ValueError, match="outside 0..100"):
        promote_count(101, 256)
    scores = {0: 0.2, 1: 0.5, 2: 0.5, 3: 0.1}
    assert promoted_indices(scores, 2) == [1, 2]
    assert promoted_indices(scores, 0) == []
    assert promoted_indices(scores, 4) == [0, 1, 2, 3]


def test_firing_promote_ranks_by_total_hits(tmp_path: Path) -> None:
    import sqlite3

    import numpy as np

    from qwen36_35b_a3b.metal41.convert import _promoted_sets_firing
    from qwen36_35b_a3b.metal41.firing import EXPERTS, LAYERS, flat_hit_scores

    db = tmp_path / "firing.sqlite"
    with sqlite3.connect(db) as con:
        con.executescript(
            """
            CREATE TABLE request (id INTEGER PRIMARY KEY, complete INTEGER);
            CREATE TABLE layer_hits (
                request_id INTEGER NOT NULL,
                layer INTEGER NOT NULL,
                prefill BLOB NOT NULL,
                decode BLOB NOT NULL,
                PRIMARY KEY (request_id, layer)
            );
            """
        )
        con.execute("INSERT INTO request (id, complete) VALUES (1, 1)")
        for layer in range(LAYERS):
            prefill = np.zeros(EXPERTS, dtype=np.uint32)
            decode = np.zeros(EXPERTS, dtype=np.uint32)
            prefill[0] = 10
            decode[1] = 100 if layer == 0 else 1
            con.execute(
                "INSERT INTO layer_hits (request_id, layer, prefill, decode) VALUES (1, ?, ?, ?)",
                (layer, prefill.tobytes(), decode.tobytes()),
            )
    scores = flat_hit_scores(db)
    assert scores[1] == 100.0
    assert scores[0] == 10.0
    assert scores[256 + 1] == 1.0
    output = tmp_path / "record"
    output.mkdir()
    chosen = _promoted_sets_firing(output, 20.0, 2, db)
    assert chosen == {(0, 0), (0, 1)}
    body = json.loads((output / "expert_firing.json").read_text())
    assert body["promote"] == "firing"
    assert body["language"]["count"] == 2


def test_load_row_opens_when_the_console_shows_bars() -> None:
    from qwen36_35b_a3b.metal41.forward import Qwen36Runtime

    begun: list[dict[str, object]] = []

    class _Bars:
        shows_bars = True

        def begin(self, phase: str, **kwargs: object) -> SimpleNamespace:
            begun.append({"phase": phase, **kwargs})
            return SimpleNamespace(total=kwargs["total"], done=0, closed=False)

    runtime = Qwen36Runtime.__new__(Qwen36Runtime)
    runtime.console = _Bars()
    runtime.root = SimpleNamespace(name="record")
    runtime._load_progress = runtime._begin_load(100)
    runtime._note_load(40)
    assert begun[0]["phase"] == "load"
    assert begun[0]["unit"] == "bytes"
    assert runtime._load_progress.done == 40

    class _Plain:
        shows_bars = False

    runtime.console = _Plain()
    assert runtime._begin_load(100) is None


def test_an_omitted_completion_cap_is_the_context_room() -> None:
    from qwen36_35b_a3b.portable.chat import completion_limit, requested_limit

    assert requested_limit({}) is None
    assert requested_limit({"max_tokens": None, "max_completion_tokens": 16}) == 16
    assert requested_limit({"max_tokens": 32}) == 32
    assert requested_limit({"max_tokens": 0}) == 0
    assert requested_limit({"max_output_tokens": 80}) == 80
    assert requested_limit({"max_output_tokens": 80, "max_tokens": 32}) == 80
    assert completion_limit(100, 40, None) == 60
    assert completion_limit(100, 40, 10) == 10
    assert completion_limit(100, 40, 80) == 60
    assert completion_limit(100, 140, 10) == 0
    # The room is the context ceiling. A 35k prompt is not cut at the cache
    # that was grown only to hold the prompt.
    assert decode_steps(262144, 262144, 35000) == 227144
    assert decode_steps(32, 262144, 35000) == 32
    assert decode_steps(262144, 36864, 35000) == 1864


def _chat_root() -> Path | None:
    from favlo.registry import models_dir

    for name in (
        "Qwen3.6-35B-A3B-fp8-e30-24h",
        "Qwen3.6-35B-A3B-fp8-e20",
        "Qwen3.6-35B-A3B-fp4",
    ):
        root = models_dir() / name
        if (root / "chat_template.jinja").is_file() and (root / "tokenizer.json").is_file():
            return root
    return None


def test_a_closed_think_tool_call_is_a_prefix_of_the_next_prompt() -> None:
    root = _chat_root()
    if root is None:
        pytest.skip("chat template is not installed")
    from qwen36_35b_a3b.portable.chat import encode_chat, encode_text

    user = "Call read_file with path qwen38_flash_next/runtime.py."
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        }
    ]
    call = (
        "<tool_call>\n<function=read_file>\n<parameter=path>\n"
        "qwen38_flash_next/runtime.py\n</parameter>\n</function>\n</tool_call>"
    )
    prompt = encode_chat(root, [{"role": "user", "content": user}], tools, False, None)
    joined = prompt + encode_text(root, call)
    whole = encode_chat(
        root,
        [
            {"role": "user", "content": user},
            {"role": "assistant", "reasoning_content": "", "content": call},
            {"role": "user", "content": "<tool_response>\nfile\n</tool_response>"},
        ],
        tools,
        True,
        None,
    )
    assert whole[: len(joined)] == joined


def test_close_drops_device_buffers_before_another_pipeline() -> None:
    from qwen36_35b_a3b.metal41.forward import Qwen36Runtime

    class _Atlas:
        def __init__(self) -> None:
            self.calls = 0

        def close(self) -> None:
            self.calls += 1

    class _Session:
        def __init__(self) -> None:
            self.ended = 0

        def end(self) -> None:
            self.ended += 1

        def close(self) -> None:
            self.end()

    class _Prefix:
        def __init__(self) -> None:
            self.flushed = 0

        def flush(self) -> None:
            self.flushed += 1

    atlas = _Atlas()
    session = _Session()
    prefix = _Prefix()
    runtime = Qwen36Runtime.__new__(Qwen36Runtime)
    runtime._pending = None
    runtime.session = session
    runtime.atlas = atlas
    runtime.prefix = prefix
    runtime._prefill = object()
    runtime._held = [object()]
    runtime.resident = object()
    runtime.hidden = object()
    runtime.k_cache = [object()]
    runtime.v_cache = [object()]
    runtime.plane_scores = object()
    Qwen36Runtime.close(runtime)
    Qwen36Runtime.close(runtime)
    assert session.ended == 1
    assert atlas.calls == 1
    assert prefix.flushed == 1
    assert runtime.session is None
    assert runtime.atlas is None
    assert runtime.prefix is None
    assert runtime.resident is None
    assert runtime.hidden is None
    assert runtime.plane_scores is None
    assert runtime.k_cache == []
    assert runtime.v_cache == []
    assert runtime._held == []


def test_a_later_turn_shares_the_user_turn_not_the_open_think() -> None:
    root = _chat_root()
    if root is None:
        pytest.skip("chat template is not installed")
    from qwen36_35b_a3b.portable.chat import encode_chat, generation_cut, user_turn_cut

    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        }
    ]
    call = (
        "<tool_call>\n<function=read_file>\n<parameter=path>\n"
        "a.py\n</parameter>\n</function>\n</tool_call>"
    )
    user = {"role": "user", "content": "Read a.py"}
    assistant = {
        "role": "assistant",
        "reasoning_content": "I should read the file first.",
        "content": call,
    }
    tool = {"role": "tool", "tool_call_id": "call_0", "content": "print(1)\n"}
    mid = [user, assistant, tool]
    prompt = encode_chat(root, mid, tools, True, preserve_thinking=False)
    cut = user_turn_cut(root, mid, tools, True)
    suffix = generation_cut(root, prompt)
    assert cut is not None and suffix is not None and cut < suffix
    assert prompt[:cut] == encode_chat(root, [user], tools, True, preserve_thinking=False)[:cut]
    follow = [
        *mid,
        {"role": "assistant", "reasoning_content": "The file prints one.", "content": "It prints 1."},
        {"role": "user", "content": "Now change it."},
    ]
    nxt = encode_chat(root, follow, tools, True, preserve_thinking=False)
    assert nxt[:cut] == prompt[:cut]
    assert nxt[:suffix] != prompt[:suffix]


def test_a_dropped_think_shares_the_prompt_before_the_generation_suffix() -> None:
    root = _chat_root()
    if root is None:
        pytest.skip("chat template is not installed")
    from qwen36_35b_a3b.portable.chat import encode_chat, generation_cut

    first = [{"role": "user", "content": "Describe the picture."}]
    follow_up = [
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
        cut = generation_cut(root, prompt)
        assert cut is not None
        nxt = encode_chat(root, follow_up, None, thinking, preserve_thinking=False)
        assert nxt[:cut] == prompt[:cut]
        assert nxt[: len(prompt)] != prompt
    kept_prompt = encode_chat(root, first, None, True, preserve_thinking=False)
    kept = encode_chat(root, follow_up, None, True, preserve_thinking=True)
    assert kept[: len(kept_prompt)] == kept_prompt


def test_an_omitted_assistant_turn_stays_a_prefix_of_the_next_prompt() -> None:
    root = _chat_root()
    if root is None:
        pytest.skip("chat template is not installed")
    from qwen36_35b_a3b.portable.chat import encode_chat

    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        }
    ]
    asked = [
        {"role": "user", "content": "Call read_file with path a.py."},
        {
            "role": "assistant",
            "content": (
                "<tool_call>\n<function=read_file>\n<parameter=path>\n"
                "a.py\n</parameter>\n</function>\n</tool_call>"
            ),
        },
        {"role": "tool", "content": "print(1)\n"},
        {"role": "user", "content": "Call read_file with path b.metal."},
    ]
    previous = encode_chat(root, asked, tools, False, None, preserve_thinking=True)
    follow = encode_chat(
        root,
        [*asked, {"role": "user", "content": "Call read_file with path c.py."}],
        tools,
        False,
        None,
        preserve_thinking=True,
    )
    assert follow[: len(previous)] == previous


def test_the_chat_codec_loads_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit

    from qwen36_35b_a3b.portable import chat

    vocab = {
        "[UNK]": 0,
        "Hello": 1,
        "there": 2,
        "<think>": 3,
        "</think>": 4,
        "<tool_call>": 5,
        "</tool_call>": 6,
    }
    codec = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    codec.pre_tokenizer = WhitespaceSplit()
    codec.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "chat_template.jinja").write_text("{{ messages[0].content }}", encoding="utf-8")
    key = str(tmp_path)
    chat._TOKENIZERS.pop(key, None)
    chat._TEMPLATES.pop(key, None)
    chat._MARKERS.pop(key, None)
    loads = {"n": 0}
    reads = {"n": 0}
    real_open = Tokenizer.from_file
    real_read = Path.read_text

    def counting_open(path: str) -> Tokenizer:
        loads["n"] += 1
        return real_open(path)

    def counting_read(self: Path, *args: object, **kwargs: object) -> str:
        if self.name == "chat_template.jinja":
            reads["n"] += 1
        return real_read(self, *args, **kwargs)

    monkeypatch.setattr(chat.Tokenizer, "from_file", staticmethod(counting_open))
    monkeypatch.setattr(Path, "read_text", counting_read)
    first = chat.encode_chat(tmp_path, [{"role": "user", "content": "Hello"}], None, False)
    second = chat.encode_chat(tmp_path, [{"role": "user", "content": "Hello there"}], None, True)
    assert first != second
    chat.think_open_id(tmp_path)
    chat.think_close_ids(tmp_path)
    chat.tool_call_forbid(tmp_path)
    assert loads["n"] == 1
    assert reads["n"] == 1


def test_a_passed_reasoning_effort_is_not_rendered(tmp_path: Path) -> None:
    from favlo.registry import models_dir

    source = models_dir() / "Qwen3.6-35B-A3B-fp4" / "tokenizer.json"
    if not source.is_file():
        pytest.skip("tokenizer is not installed")
    (tmp_path / "tokenizer.json").symlink_to(source.resolve())
    (tmp_path / "chat_template.jinja").write_text(
        "{%- if reasoning_effort is defined -%}{{ reasoning_effort }}{%- endif -%}"
        "{{ messages[0].content }}",
        encoding="utf-8",
    )
    from qwen36_35b_a3b.portable.chat import decode_text, encode_chat

    messages = [{"role": "user", "content": "Hello"}]
    plain = decode_text(tmp_path, encode_chat(tmp_path, messages, None, True))
    for effort in ("low", "medium", "high", "xhigh"):
        rendered = decode_text(
            tmp_path, encode_chat(tmp_path, messages, None, True, effort)
        )
        assert rendered == plain
        assert effort not in rendered
    assert "Hello" in plain


def test_a_blank_piece_is_dropped_when_the_limit_cuts_an_open_think() -> None:
    assert not limit_keeps_piece(True, True)
    assert limit_keeps_piece(True, False)
    assert limit_keeps_piece(False, True)


def test_a_repeated_clause_ends_after_the_close() -> None:
    budget = ThinkBudget([2, 9, 3], 9, 8)
    assert budget._start(stop_after=True) == 2
    assert budget.stop_after
    assert not budget.closed
    assert budget.forced() == 9
    assert budget.forced() == 3
    assert budget.closed
    assert not budget.forcing


def test_an_unset_thinking_budget_does_not_close_on_a_count() -> None:
    budget = ThinkBudget([2, 9, 3], 9, None)
    for _ in range(32):
        assert budget.take(4) == 4
    assert not budget.forcing
    assert not budget.closed


def test_a_stop_while_the_block_is_open_draws_the_close() -> None:
    stops = {248046, 248044}
    budget = ThinkBudget([2, 9, 3], 9, None)
    assert budget.take(7, stops) == 7
    assert budget.take(248046, stops) == 2
    assert budget.forcing
    assert not budget.closed
    assert budget.take(4, stops) == 9
    assert budget.take(4, stops) == 3
    assert budget.closed
    assert not budget.forcing
    assert budget.take(248046, stops) == 248046


def test_thinking_budget_forces_the_close_then_drops_that_token() -> None:
    budget = ThinkBudget([2, 9, 3], 9, 2)
    assert budget.take(4) == 4
    assert budget.take(5) == 5
    assert budget.take(8) == 2
    assert budget.forced() == 9
    assert budget.forced() == 3
    assert budget.closed
    logits = np.full(16, -10.0, dtype=np.float32)
    logits[9] = np.float32(10.0)
    logits[8] = np.float32(3.0)
    assert _sample(logits, 0.0, 1.0, 0, 0.0, set(), {9}) == 8


def test_a_natural_close_rewrites_into_the_canonical_close() -> None:
    budget = ThinkBudget([2, 9, 3], 9, 8)
    assert budget.take(9) == 2
    assert budget.forcing
    assert not budget.closed
    assert budget.take(4) == 9
    assert budget.take(4) == 3
    assert budget.closed
    assert budget.take(4) == 4


def test_a_natural_close_after_the_leading_newline_finishes_the_close() -> None:
    budget = ThinkBudget([2, 9, 3], 9, 8)
    assert budget.take(2) == 2
    assert budget.take(9) == 9
    assert budget.forcing
    assert budget.take(4) == 3
    assert budget.closed


def test_expert_image_is_two_fp4_planes() -> None:
    gate = np.zeros((1024, 2048), dtype=np.float32)
    down = np.zeros((2048, 512), dtype=np.float32)
    assert len(fp4_image(gate) + fp4_image(down)) == EXPERT_IMAGE


def test_fp8_image_is_the_e4m3_expert() -> None:
    gate = np.zeros((1024, 2048), dtype=np.float32)
    down = np.zeros((2048, 512), dtype=np.float32)
    assert len(fp8_image(gate) + fp8_image(down)) == EXPERT_FP8


def test_fp8_ones_restore_to_one() -> None:
    block = np.ones((1, 32), dtype=np.float32)
    data, scales = quantize_fp8(block)
    restored = dequant_fp8(data, scales, 1, 32)
    assert restored[0, 0] == np.float32(1.0)
    assert np.frombuffer(data, dtype=np.uint8)[0] != 0x7F


def test_fp8_tie_keeps_the_even_mantissa() -> None:
    block = np.zeros((1, 32), dtype=np.float32)
    block[0, 0] = np.float32(1.0625)
    block[0, 1] = np.float32(448.0)
    data, scales = quantize_fp8(block)
    codes = np.frombuffer(data, dtype=np.uint8)
    assert codes[0] == 0x38
    assert codes[1] == 0x7E
    assert 0x7F not in codes
    assert 0xFF not in codes
    restored = dequant_fp8(data, scales, 1, 32)
    assert restored[0, 0] == np.float32(1.0)
    assert restored[0, 1] == np.float32(448.0)


def test_expert_offsets_place_an_fp8_image_on_a_128_byte_boundary() -> None:
    widths = np.array([[4, 8, 4, 4]], dtype=np.uint8)
    offsets = expert_offsets(widths)
    assert offsets[0].tolist() == [
        0,
        EXPERT_IMAGE,
        EXPERT_IMAGE + EXPERT_FP8,
        EXPERT_IMAGE * 2 + EXPERT_FP8,
    ]
    assert expert_file_bytes(widths, offsets) == [EXPERT_IMAGE * 3 + EXPERT_FP8]
    assert all(int(off) % 128 == 0 for off in offsets[0])
    overlap = np.array([[0, 128]], dtype=np.uint64)
    with pytest.raises(ValueError, match="overlap"):
        expert_file_bytes(np.array([[4, 4]], dtype=np.uint8), overlap)


def test_a_repeated_image_reuses_the_vision_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    from qwen36_35b_a3b.metal41 import vision

    calls: list[bytes] = []

    def embed(runtime: object, blob: bytes, *, min_pixels: int, max_pixels: int) -> tuple:
        del runtime, min_pixels, max_pixels
        calls.append(blob)
        return np.ones((4, 8), dtype=np.float32), 4, 4

    monkeypatch.setattr(vision, "embed_image", embed)
    disk: dict[tuple, tuple] = {}

    def load(key: tuple) -> tuple | None:
        return disk.get(key)

    def store(key: tuple, embedded: np.ndarray, grid_h: int, grid_w: int) -> None:
        disk[key] = (embedded.copy(), grid_h, grid_w)

    monkeypatch.setattr(vision, "_load_vision_disk", load)
    monkeypatch.setattr(vision, "_store_vision_disk", store)
    runtime = SimpleNamespace(root="example-model")
    first = vision._vision_row(runtime, b"png", min_pixels=1, max_pixels=2)
    reloaded = SimpleNamespace(root="example-model")
    second = vision._vision_row(reloaded, b"png", min_pixels=1, max_pixels=2)
    assert calls == [b"png"]
    assert np.array_equal(second[0], first[0])
    assert second[0] is not first[0]
    assert second[1:] == (4, 4)


def test_qwen36_reports_vision() -> None:
    from qwen36_35b_a3b.portable.chat import Pipeline

    assert Pipeline().has_vision() is True


def test_stream_delta_holds_a_partial_character() -> None:
    from qwen36_35b_a3b.portable.chat import _stream_delta

    piece, shown = _stream_delta("hello\ufffd", "", final=False)
    assert piece == "hello"
    assert shown == "hello"
    piece, shown = _stream_delta("hello世", shown, final=False)
    assert piece == "世"
    assert shown == "hello世"


def test_completion_usage_uses_the_phase_clocks() -> None:
    from qwen36_35b_a3b.portable.chat import _usage

    runtime = SimpleNamespace(
        _context_limit=131072,
        _cached_tokens=12,
        _prefill_seconds=2.0,
        _decode_seconds=4.0,
    )
    usage = _usage(runtime, 100, 4)
    timings = usage["timings"]
    assert usage["prompt_tokens_details"] == {"cached_tokens": 12}
    assert timings["prompt_n"] == 88
    assert timings["prompt_per_second"] == 44.0
    assert timings["predicted_n"] == 4
    assert timings["predicted_per_second"] == 1.0
    runtime._decode_seconds = 0.0
    single = _usage(runtime, 100, 1)
    assert single["timings"]["predicted_n"] == 1
    assert single["timings"]["predicted_per_second"] == 0.0


def test_a_zero_clock_prints_a_zero_rate() -> None:
    from favlo.console import format_rate

    assert format_rate("decode", 1, 0.0) == "decode 0 tok/s"
    assert format_rate("prefill", 4, 2.0) == "prefill 2.00 tok/s (4 tok in 2.00s)"


def test_stream_chunks_carry_reasoning_then_the_reply() -> None:
    from favlo.reply import MemoryReply
    from qwen36_35b_a3b.portable.chat import _stream

    class _Runtime:
        _hit_limit = False
        _cached_tokens = 2
        _prefill_seconds = 2.0
        _decode_seconds = 4.0
        _output_ids: list[int] = []

        def decode(self, ids: list[int]) -> str:
            words = {1: "Need", 2: " to", 3: "</think>", 4: "4"}
            return "".join(words[token] for token in ids)

        def generate(self, prompt, limit, temperature, top_p, top_k, presence, stop, **kwargs):
            del prompt, limit, temperature, top_p, top_k, presence, stop
            ids = [1, 2, 3, 4]
            on_token = kwargs["on_token"]
            for token in ids:
                on_token(token)
            self._output_ids = ids
            return ids

    reply = MemoryReply("qwen36_35b_a3b")
    _stream(reply, _Runtime(), [9, 9, 9], [], False, 8, 0.0, 1.0, 1, 0.0, True, [], None)
    assert reply.sent == [b"data: [DONE]\n\n"]
    seen: list[tuple[str, object]] = []
    for payload in reply.events:
        kind = payload.get("type")
        if kind == "response.reasoning_text.delta":
            seen.append(("reasoning", payload.get("delta")))
        elif kind == "response.output_text.delta":
            seen.append(("content", payload.get("delta")))
        elif kind == "response.completed":
            response = payload.get("response") or {}
            extra = response.get("_chat_usage") or {}
            timings = extra.get("timings") or {}
            seen.append(("usage", timings.get("predicted_n")))
            assert timings.get("prompt_n") == 1
            assert timings.get("predicted_per_second") == 1.0
            assert response.get("status") == "completed"
    assert seen == [
        ("reasoning", "Need"),
        ("reasoning", " to"),
        ("content", "4"),
        ("usage", 4),
    ]


def test_a_thinking_off_reply_streams_before_the_response_completes() -> None:
    from favlo.reply import MemoryReply
    from qwen36_35b_a3b.portable.chat import _stream

    class _Runtime:
        _hit_limit = False
        _cached_tokens = 0
        _prefill_seconds = 0.1
        _decode_seconds = 0.2
        _output_ids: list[int] = []

        def decode(self, ids: list[int]) -> str:
            words = {1: "Hello", 2: " there", 3: "."}
            return "".join(words[token] for token in ids)

        def generate(self, prompt, limit, temperature, top_p, top_k, presence, stop, **kwargs):
            del prompt, limit, temperature, top_p, top_k, presence, stop
            ids = [1, 2, 3]
            for token in ids:
                kwargs["on_token"](token)
            self._output_ids = ids
            return ids

    reply = MemoryReply("qwen36_35b_a3b")
    _stream(reply, _Runtime(), [9], [], False, 8, 0.0, 1.0, 1, 0.0, False, [], None)
    deltas = [
        str(payload.get("delta") or "")
        for payload in reply.events
        if payload.get("type") == "response.output_text.delta"
    ]
    indexes = [
        payload.get("output_index")
        for payload in reply.events
        if payload.get("type") == "response.output_text.delta"
    ]
    added = next(
        payload
        for payload in reply.events
        if payload.get("type") == "response.output_item.added"
        and (payload.get("item") or {}).get("type") == "message"
    )
    completed = next(
        payload for payload in reply.events if payload.get("type") == "response.completed"
    )
    message = next(
        item
        for item in (completed.get("response") or {}).get("output") or []
        if item.get("type") == "message"
    )
    assert indexes == [0, 0, 0]
    assert deltas == ["Hello", " there", "."]
    assert message["id"] == added["item"]["id"]
    assert message["content"][0]["text"] == "Hello there."
    assert _responses_stream_accepts(reply.events) == []


def test_a_thinking_reply_completes_after_the_text_deltas() -> None:
    from favlo.reply import MemoryReply
    from qwen36_35b_a3b.portable.chat import _stream

    class _Runtime:
        _hit_limit = False
        _cached_tokens = 0
        _prefill_seconds = 0.1
        _decode_seconds = 0.2
        _output_ids: list[int] = []

        def decode(self, ids: list[int]) -> str:
            words = {1: "Need", 2: " a plan", 3: "\n</think>\n\n", 4: "The", 5: " answer."}
            return "".join(words[token] for token in ids)

        def generate(self, prompt, limit, temperature, top_p, top_k, presence, stop, **kwargs):
            del prompt, limit, temperature, top_p, top_k, presence, stop
            ids = [1, 2, 3, 4, 5]
            for token in ids:
                kwargs["on_token"](token)
            self._output_ids = ids
            return ids

    reply = MemoryReply("qwen36_35b_a3b")
    _stream(reply, _Runtime(), [9], [], False, 8, 0.0, 1.0, 1, 0.0, True, [], None)
    kinds = [payload.get("type") for payload in reply.events]
    assert "response.reasoning_text.done" in kinds
    assert "response.content_part.added" in kinds
    assert "response.output_text.done" in kinds
    closed = next(
        payload
        for payload in reply.events
        if payload.get("type") == "response.output_item.done"
        and (payload.get("item") or {}).get("type") == "reasoning"
    )
    assert closed["item"]["summary"][0]["text"] == "Need a plan\n"
    assert closed["item"]["content"][0]["text"] == "Need a plan\n"
    assert closed["item"]["encrypted_content"] == "Need a plan\n"
    reason_done = kinds.index("response.output_item.done")
    message_added = next(
        i
        for i, payload in enumerate(reply.events)
        if payload.get("type") == "response.output_item.added"
        and (payload.get("item") or {}).get("type") == "message"
    )
    assert reason_done < message_added
    content_indexes = [
        payload.get("output_index")
        for payload in reply.events
        if payload.get("type") == "response.output_text.delta"
    ]
    assert content_indexes
    assert set(content_indexes) == {1}
    assert _responses_stream_accepts(reply.events) == []


def test_chat_completions_stream_content_after_thinking() -> None:
    from favlo.reply import MemoryReply
    from favlo.responses import ChatWire
    from qwen36_35b_a3b.portable.chat import _stream

    class _Runtime:
        _hit_limit = False
        _cached_tokens = 0
        _prefill_seconds = 0.1
        _decode_seconds = 0.2
        _output_ids: list[int] = []

        def decode(self, ids: list[int]) -> str:
            words = {1: "Need", 2: " a plan", 3: "\n</think>\n\n", 4: "The", 5: " answer."}
            return "".join(words[token] for token in ids)

        def generate(self, prompt, limit, temperature, top_p, top_k, presence, stop, **kwargs):
            del prompt, limit, temperature, top_p, top_k, presence, stop
            ids = [1, 2, 3, 4, 5]
            for token in ids:
                kwargs["on_token"](token)
            self._output_ids = ids
            return ids

    inner = MemoryReply("qwen36_35b_a3b")
    _stream(ChatWire(inner), _Runtime(), [9], [], False, 8, 0.0, 1.0, 1, 0.0, True, [], None)
    seen: list[tuple[str, str]] = []
    for payload in inner.events:
        choices = payload.get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta") or {}
        if delta.get("reasoning_content"):
            seen.append(("reasoning", str(delta["reasoning_content"])))
        if delta.get("content"):
            seen.append(("content", str(delta["content"])))
    assert ("reasoning", "Need") in seen
    assert ("reasoning", "\n") in seen
    assert ("content", "The") in seen
    assert ("content", " answer.") in seen
    assert seen.index(("reasoning", "Need")) < seen.index(("content", "The"))


def test_live_reply_keeps_streaming_past_a_brief_stall() -> None:
    import threading
    import time

    from favlo.reply import LiveReply

    reply = LiveReply(threading.Event())
    reply.begin_events()
    errors: list[BaseException] = []

    def producer() -> None:
        try:
            for index in range(200):
                reply.event({"type": "tick", "n": index})
            reply.done()
            reply.finish_stream()
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=producer)
    thread.start()
    time.sleep(0.05)
    got = 0
    while True:
        item = reply.pull()
        if item is None:
            break
        if item:
            got += 1
    thread.join(timeout=2)
    assert errors == []
    assert got >= 200


def _responses_stream_accepts(events: list[dict]) -> list[str]:
    from openai._models import construct_type_unchecked
    from openai._types import omit
    from openai.lib.streaming.responses._responses import ResponseStreamState
    from openai.types.responses import ResponseStreamEvent as RawResponseStreamEvent

    state = ResponseStreamState(input_tools=omit, text_format=omit)
    deltas: list[str] = []
    for payload in events:
        try:
            event = construct_type_unchecked(type_=RawResponseStreamEvent, value=payload)
            fired = state.handle_event(event)
        except Exception as exc:
            return [f"stream error: {exc}"]
        for item in fired:
            if getattr(item, "type", "") == "response.output_text.delta":
                deltas.append(str(getattr(item, "delta", "") or ""))
    if len(deltas) < 2:
        return ["the reply did not stream"]
    return []


def test_an_open_think_block_stays_out_of_the_reply() -> None:
    reasoning, reply = completion_fields("the draft reply", True)
    assert reasoning == "the draft reply"
    assert reply == ""
    content, calls = parse_tool_calls(reply)
    assert content == ""
    assert calls == []


def test_a_split_parameter_keeps_the_markup_newline_out_of_the_value() -> None:
    gate = StreamText(False)
    events: list[tuple[str, object]] = []
    events.extend(gate.push("<tool_call>\n<function=glob>\n<parameter=pattern>"))
    events.extend(gate.push("\nnotes/**/*\n</parameter>\n</function>\n</tool_call>"))
    events.extend(gate.finish())
    arguments = "".join(
        payload["arguments"]
        for kind, payload in events
        if kind == "tool_args" and isinstance(payload, dict)
    )
    assert arguments == '{"pattern": "notes/**/*"}'


def test_a_tool_call_before_the_close_ends_the_trace() -> None:
    call = "<tool_call>\n<function=read_file>\n</function>\n</tool_call>"
    reasoning, reply = completion_fields("Look\n" + call, True)
    assert reasoning == "Look\n"
    content, calls = parse_tool_calls(reply)
    assert content is None
    assert calls[0]["function"]["name"] == "read_file"
    gate = StreamText(True)
    parts: list[tuple[str, str]] = []
    parts.extend(gate.push("Look\n"))
    parts.extend(gate.push(call))
    parts.extend(gate.finish())
    assert ("reasoning", "Look\n") in parts
    assert ("tool_start", {"index": 0, "id": "call_0", "name": "read_file"}) in parts
    assert all(
        "<tool_call>" not in text for _channel, text in parts if isinstance(text, str)
    )


def test_a_tool_call_is_not_sent_as_a_chat_message() -> None:
    from favlo.reply import MemoryReply
    from qwen36_35b_a3b.portable.chat import _stream

    call = "<tool_call>\n<function=read_file>\n</function>\n</tool_call>"

    class _Runtime:
        _hit_limit = False
        _cached_tokens = 0
        _prefill_seconds = 1.0
        _decode_seconds = 1.0
        _output_ids: list[int] = []

        def decode(self, ids: list[int]) -> str:
            words = {1: "Look", 2: " here\n", 3: call}
            return "".join(words[token] for token in ids)

        def generate(self, prompt, limit, temperature, top_p, top_k, presence, stop, **kwargs):
            del prompt, limit, temperature, top_p, top_k, presence, stop
            ids = [1, 2, 3]
            on_token = kwargs["on_token"]
            for token in ids:
                on_token(token)
            self._output_ids = ids
            return ids

    reply = MemoryReply("qwen36_35b_a3b")
    _stream(reply, _Runtime(), [9], [], False, 8, 0.0, 1.0, 1, 0.0, False, [], None)
    content = []
    names = []
    finished = False
    for payload in reply.events:
        kind = payload.get("type")
        if kind == "response.output_text.delta":
            content.append(str(payload.get("delta") or ""))
        if kind == "response.output_item.done":
            item = payload.get("item") or {}
            if item.get("type") == "function_call":
                names.append(str(item.get("name") or ""))
        if kind == "response.completed":
            finished = True
    assert "".join(content) == "Look here\n"
    assert names == ["read_file"]
    assert finished
    assert "<tool_call>" not in "".join(content)


def test_a_thinking_stream_sends_the_tool_name_before_the_arguments() -> None:
    from favlo.reply import MemoryReply
    from favlo.responses import ChatWire
    from qwen36_35b_a3b.portable.chat import _stream

    class _Runtime:
        _hit_limit = False
        _cached_tokens = 0
        _prefill_seconds = 1.0
        _decode_seconds = 1.0
        _output_ids: list[int] = []

        def decode(self, ids: list[int]) -> str:
            words = {
                1: "Plan",
                2: "\n</think>\n",
                3: "<tool_call>\n<function=locker>\n",
                4: "<parameter=code>\npebble-7\n</parameter>\n",
                5: "</function>\n</tool_call>",
            }
            return "".join(words[token] for token in ids)

        def generate(self, prompt, limit, temperature, top_p, top_k, presence, stop, **kwargs):
            del prompt, limit, temperature, top_p, top_k, presence, stop
            ids = [1, 2, 3, 4, 5]
            on_token = kwargs["on_token"]
            for token in ids:
                on_token(token)
            self._output_ids = ids
            return ids

    inner = MemoryReply("qwen36_35b_a3b")
    _stream(ChatWire(inner), _Runtime(), [9], [], False, 8, 0.0, 1.0, 1, 0.0, True, [], None)
    seen: list[tuple[str, str]] = []
    for payload in inner.events:
        choices = payload.get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta") or {}
        if delta.get("reasoning_content"):
            seen.append(("reasoning", str(delta["reasoning_content"])))
        for call in delta.get("tool_calls") or []:
            function = call.get("function") or {}
            if function.get("name"):
                seen.append(("name", str(function["name"])))
            if function.get("arguments"):
                seen.append(("arguments", str(function["arguments"])))
    names = [text for kind, text in seen if kind == "name"]
    arguments = "".join(text for kind, text in seen if kind == "arguments")
    assert names == ["locker"]
    assert arguments == '{"code": "pebble-7"}'
    assert seen.index(("reasoning", "Plan")) < seen.index(("name", "locker"))
    assert seen.index(("name", "locker")) < seen.index(("arguments", '{"code": "pebble-7"'))


def _qwen36_record() -> Path | None:
    from favlo.registry import load_registry, models_dir

    root = models_dir()
    for folder, entry in load_registry()["models"].items():
        if entry.get("pipeline") != "qwen36_35b_a3b":
            continue
        path = root / folder
        if (path / "tokenizer.json").is_file() and (path / "chat_template.jinja").is_file():
            return path
    return None


def test_stream_text_emits_reasoning_then_reply() -> None:
    gate = StreamText(True)
    pieces = ("rea", "son</thi", "nk>\nans", "wer<tool_ca", "ll>")
    emitted: list[tuple[str, str]] = []
    for piece in pieces:
        emitted.extend(gate.push(piece))
    emitted.extend(gate.finish())
    assert emitted == [
        ("reasoning", "rea"),
        ("reasoning", "son"),
        ("content", "ans"),
        ("content", "wer"),
    ]


def test_a_numeric_parameter_is_a_number() -> None:
    text = (
        "<tool_call>\n<function=read_file>\n"
        "<parameter=file_path>\nnotes.txt\n</parameter>\n"
        "<parameter=offset>\n12\n</parameter>\n"
        "<parameter=timeout_seconds>\n1.5\n</parameter>\n"
        "<parameter=scale>\n1e2\n</parameter>\n"
        "<parameter=label>\n01\n</parameter>\n"
        "<parameter=literal>\ntrue\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    _content, calls = parse_tool_calls(text)
    arguments = json.loads(calls[0]["function"]["arguments"])
    assert arguments["file_path"] == "notes.txt"
    assert arguments["offset"] == 12
    assert isinstance(arguments["offset"], int)
    assert arguments["timeout_seconds"] == 1.5
    assert isinstance(arguments["timeout_seconds"], float)
    assert arguments["scale"] == 100.0
    assert arguments["label"] == "01"
    assert arguments["literal"] == "true"


def test_a_json_array_parameter_is_a_list() -> None:
    text = (
        "<tool_call>\n<function=save_intro>\n<parameter=lines>\n"
        '["Hello! I\'m Favlo, a small horse.", "I\'d love a carrot."]\n'
        "</parameter>\n</function>\n</tool_call>"
    )
    _content, calls = parse_tool_calls(text)
    arguments = json.loads(calls[0]["function"]["arguments"])
    assert arguments["lines"] == [
        "Hello! I'm Favlo, a small horse.",
        "I'd love a carrot.",
    ]


def test_a_string_parameter_decodes_a_unicode_escape() -> None:
    text = (
        "it\\u0027s\n<tool_call>\n<function=create_file>\n"
        "<parameter=path>\nnote\\u0027s.txt\n</parameter>\n"
        "<parameter=body>\n"
        '{"note": "say \\u0022hi\\u0022"}\n'
        "</parameter>\n</function>\n</tool_call>"
    )
    content, calls = parse_tool_calls(text)
    assert content == "it's"
    arguments = json.loads(calls[0]["function"]["arguments"])
    assert arguments["path"] == "note's.txt"
    assert arguments["body"] == {"note": 'say "hi"'}


def test_a_reply_without_a_call_decodes_a_unicode_escape() -> None:
    content, calls = parse_tool_calls("it\\u0027s fine")
    assert content == "it's fine"
    assert calls == []


def test_reply_text_decodes_a_split_unicode_escape() -> None:
    gate = StreamText(False)
    assert gate.push("it\\u00") == [("content", "it")]
    assert gate.push("27!") == [("content", "'!")]
    assert gate.finish() == []


def test_a_split_surrogate_pair_becomes_one_character() -> None:
    gate = StreamText(False)
    assert gate.push("\\uD83D") == []
    assert gate.push("\\uDE00") == [("content", "\U0001f600")]


def test_kept_call_text_leaves_a_json_parameter_encoded() -> None:
    gate = StreamText(False, keep_calls=True)
    xml = (
        "<tool_call>\n<function=create_file>\n"
        "<parameter=path>\nnote\\u0027s.txt\n</parameter>\n"
        "<parameter=body>\n"
        '{"note": "say \\u0022hi\\u0022"}\n'
        "</parameter>\n</function>\n</tool_call>"
    )
    assert gate.push(xml) == []
    shown = xml.replace("\\u0027", "'")
    assert gate.finish() == [("content", shown)]


def test_tool_call_text_becomes_an_openai_call() -> None:
    text = (
        "ok\n<tool_call>\n<function=create_file>\n"
        "<parameter=path>\nnote.txt\n</parameter>\n"
        "<parameter=content>\nThe harbor log is open.\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    content, calls = parse_tool_calls(text)
    assert content == "ok"
    assert calls[0]["function"]["name"] == "create_file"
    assert "note.txt" in calls[0]["function"]["arguments"]
    choice = {"type": "function", "function": {"name": "create_file"}}
    assert required_function(choice) == "create_file"


def test_empty_function_has_no_parameters() -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    assert function_has_parameters(tools, "read_file") is False
    assert function_has_parameters(tools, "missing") is True
    with_path = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
            },
        }
    ]
    assert function_has_parameters(with_path, "read_file") is True


def test_a_named_folder_is_the_registry_id(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from qwen36_35b_a3b.metal41.commands import main

    def models_dir(root: Path | None = None) -> Path:
        del root
        return tmp_path / "models"

    monkeypatch.setattr("qwen36_35b_a3b.metal41.commands.models_dir", models_dir)
    monkeypatch.setattr("favlo.registry.models_dir", models_dir)
    monkeypatch.setenv("FAVLO_SKIP_PLATE", "1")

    def list_files(host: str = "", repo: str = "") -> list[tuple[str, int]]:
        del host
        seen["repo"] = repo
        return [("config.json", 2)]

    def download(dest: Path, files: list[tuple[str, int]], on_progress, **kwargs: object) -> None:
        del files
        seen["download_repo"] = kwargs.get("repo")
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "config.json").write_text("{}\n")
        on_progress(2, 2, "config.json")

    def quantize(src: Path, output: Path, on_bytes=None, expert_fp8: float = 20, **_kwargs) -> Path:
        del src
        seen["expert_fp8"] = expert_fp8
        output.mkdir(parents=True, exist_ok=True)
        (output / "manifest.json").write_text(json.dumps({"complete": True}) + "\n")
        if on_bytes is not None:
            on_bytes(1, output.name)
        return output

    seen: dict[str, object] = {}
    monkeypatch.setattr("qwen36_35b_a3b.metal41.commands.list_files", list_files)
    monkeypatch.setattr("qwen36_35b_a3b.metal41.commands.download", download)
    monkeypatch.setattr("qwen36_35b_a3b.metal41.commands.quantize", quantize)
    monkeypatch.setattr("qwen36_35b_a3b.metal41.commands.shortfall", lambda *_args, **_kwargs: None)
    code = main(
        [
            "setup",
            "--repo",
            "example-org/example-model",
            "--name",
            "example-model",
            "--console",
            "plain",
        ]
    )
    assert code == 0
    assert seen["repo"] == "example-org/example-model"
    assert seen["download_repo"] == "example-org/example-model"
    assert seen["expert_fp8"] == 20
    checkout = tmp_path / "models" / "example-org--example-model-bf16"
    assert not checkout.exists()
    record = tmp_path / "models" / "example-model"
    assert (record / "manifest.json").is_file()
    registry = json.loads((tmp_path / "models" / "registry.json").read_text())
    row = registry["models"]["example-model"]
    assert row["alias"] is None
    assert row["pipeline"] == "qwen36_35b_a3b"
    from favlo.registry import resolve

    selection = resolve("example-model:instruct")
    assert selection.folder == "example-model"
    assert selection.variant == "instruct"
    assert selection.path == record


def test_an_omitted_name_appends_the_quant_format(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qwen36_35b_a3b.metal41.commands import _checkout_name, _folder_name, _packed_dir, _repo_id, main

    def models_dir(root: Path | None = None) -> Path:
        del root
        return tmp_path / "models"

    monkeypatch.setattr("qwen36_35b_a3b.metal41.commands.models_dir", models_dir)
    monkeypatch.setattr("favlo.registry.models_dir", models_dir)
    monkeypatch.setenv("FAVLO_SKIP_PLATE", "1")
    _src, output, alias = _packed_dir("example-org/example-model", None, 20)
    assert output.name == "example-model-fp8-e20"
    assert alias is None
    _src, output, alias = _packed_dir("example-org/example-model", None, 0)
    assert output.name == "example-model-fp4"
    _src, official, alias = _packed_dir("Qwen/Qwen3.6-35B-A3B", None, 20)
    assert official.name == "Qwen3.6-35B-A3B-fp8-e20"
    assert alias == "qwen36_35b_a3b"
    assert _repo_id("example-org/example-model") == "example-org/example-model"
    assert (
        _repo_id("https://huggingface.co/example-org/example-model/tree/main")
        == "example-org/example-model"
    )
    assert _repo_id("https://hf.co/example-org/example-model/") == "example-org/example-model"
    assert _folder_name("example-model") == "example-model"
    assert _checkout_name("Qwen/Qwen3.6-35B-A3B") == "Qwen3.6-35B-A3B-bf16"
    assert _checkout_name("example-org/example-model") == "example-org--example-model-bf16"
    with pytest.raises(argparse.ArgumentTypeError):
        _repo_id("example-model")
    with pytest.raises(argparse.ArgumentTypeError):
        _repo_id("https://example.com/example-org/example-model")
    with pytest.raises(argparse.ArgumentTypeError):
        _folder_name("example/model")
    assert main(["setup", "--repo", "example-model"]) == 2
    assert main(["quantize", "--name", "example/model"]) == 2
    assert main(["setup", "--expert-fp8", "101"]) == 2

    seen: dict[str, object] = {}

    def quantize(src: Path, output: Path, on_bytes=None, expert_fp8: float = 20, **_kwargs) -> Path:
        del src
        seen["expert_fp8"] = expert_fp8
        seen["output"] = output.name
        output.mkdir(parents=True, exist_ok=True)
        (output / "manifest.json").write_text(json.dumps({"complete": True}) + "\n")
        if on_bytes is not None:
            on_bytes(1, output.name)
        return output

    monkeypatch.setattr(
        "qwen36_35b_a3b.metal41.commands.list_files", lambda **_kwargs: [("config.json", 2)]
    )
    monkeypatch.setattr(
        "qwen36_35b_a3b.metal41.commands.download",
        lambda dest, files, on_progress, **_kwargs: (
            dest.mkdir(parents=True, exist_ok=True),
            on_progress(2, 2, "config.json"),
        ),
    )
    monkeypatch.setattr("qwen36_35b_a3b.metal41.commands.quantize", quantize)
    monkeypatch.setattr("qwen36_35b_a3b.metal41.commands.shortfall", lambda *_args, **_kwargs: None)
    code = main(
        ["setup", "--repo", "example-org/example-model", "--expert-fp8", "0", "--console", "plain"]
    )
    assert code == 0
    assert seen["output"] == "example-model-fp4"
    assert seen["expert_fp8"] == 0
    registry = json.loads((tmp_path / "models" / "registry.json").read_text())
    assert registry["models"]["example-model-fp4"]["alias"] is None


def test_keep_bf16_leaves_the_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from qwen36_35b_a3b.metal41.commands import main

    def models_dir(root: Path | None = None) -> Path:
        del root
        return tmp_path / "models"

    monkeypatch.setattr("qwen36_35b_a3b.metal41.commands.models_dir", models_dir)
    monkeypatch.setattr("favlo.registry.models_dir", models_dir)
    checkout = tmp_path / "models" / "example-org--example-model-bf16"
    checkout.mkdir(parents=True)
    (checkout / "config.json").write_text("{}\n")

    def quantize(src: Path, output: Path, expert_fp8: float = 20, **_kwargs) -> Path:
        del src, expert_fp8
        output.mkdir(parents=True, exist_ok=True)
        (output / "manifest.json").write_text(json.dumps({"complete": True}) + "\n")
        return output

    monkeypatch.setattr("qwen36_35b_a3b.metal41.commands.quantize", quantize)
    kept = main(
        ["quantize", "--src", str(checkout), "--name", "example-kept", "--keep-bf16"]
    )
    assert kept == 0
    assert checkout.is_dir()
    removed = main(["quantize", "--src", str(checkout), "--name", "example-dropped"])
    assert removed == 0
    assert not checkout.exists()
    assert (tmp_path / "models" / "example-kept").is_dir()
    assert (tmp_path / "models" / "example-dropped").is_dir()


def test_delete_removes_the_record_the_checkout_and_the_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from favlo.prefix import checkpoint_digest
    from favlo.registry import register_quantized
    from qwen36_35b_a3b.metal41.commands import main

    def models_dir(root: Path | None = None) -> Path:
        del root
        return tmp_path / "models"

    prefix_root = tmp_path / "prefix"
    monkeypatch.setattr("qwen36_35b_a3b.metal41.commands.models_dir", models_dir)
    monkeypatch.setattr("favlo.registry.models_dir", models_dir)
    monkeypatch.setattr("qwen36_35b_a3b.metal41.commands.default_prefix_dir", lambda: prefix_root)
    packed = tmp_path / "models" / "example-model-fp8-e20"
    packed.mkdir(parents=True)
    (packed / "manifest.json").write_text(json.dumps({"complete": True}) + "\n")
    checkout = tmp_path / "models" / "example-org--example-model-bf16"
    checkout.mkdir()
    (checkout / "config.json").write_text("{}\n")
    kept = tmp_path / "models" / "kept-model"
    kept.mkdir()
    (kept / "manifest.json").write_text(json.dumps({"complete": True, "kept": True}) + "\n")
    outside = tmp_path / "outside-bf16"
    outside.mkdir()
    register_quantized(
        "example-model-fp8-e20",
        source=checkout,
        alias="example-alias",
        directory=packed,
        pipeline="qwen36_35b_a3b",
        runtime="metal41",
    )
    register_quantized(
        "kept-model",
        source=outside,
        alias=None,
        directory=kept,
        pipeline="qwen36_35b_a3b",
        runtime="metal41",
    )
    digest = checkpoint_digest(packed).hex()
    partition = prefix_root / "qwen36_35b_a3b" / digest
    partition.mkdir(parents=True)
    (partition / "cache.bin").write_bytes(b"x")
    assert main(["delete", "example-alias:instruct"]) == 0
    assert not packed.exists()
    assert not checkout.exists()
    assert not partition.exists()
    assert outside.is_dir()
    assert kept.is_dir()
    registry = json.loads((tmp_path / "models" / "registry.json").read_text())
    assert "example-model-fp8-e20" not in registry["models"]
    assert "kept-model" in registry["models"]
    assert main(["delete", "kept-model"]) == 0
    assert not kept.exists()
    assert outside.is_dir()


def test_quantize_name_is_the_registry_id(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from qwen36_35b_a3b.metal41.commands import main

    def models_dir(root: Path | None = None) -> Path:
        del root
        return tmp_path / "models"

    monkeypatch.setattr("qwen36_35b_a3b.metal41.commands.models_dir", models_dir)
    monkeypatch.setattr("favlo.registry.models_dir", models_dir)
    src = tmp_path / "checkout"
    src.mkdir()

    def quantize(src: Path, output: Path, expert_fp8: float = 20, **_kwargs) -> Path:
        del src, expert_fp8
        output.mkdir(parents=True, exist_ok=True)
        (output / "manifest.json").write_text(json.dumps({"complete": True}) + "\n")
        return output

    monkeypatch.setattr("qwen36_35b_a3b.metal41.commands.quantize", quantize)
    code = main(["quantize", "--src", str(src), "--name", "example-model", "--expert-fp8", "0"])
    assert code == 0
    registry = json.loads((tmp_path / "models" / "registry.json").read_text())
    assert registry["models"]["example-model"]["alias"] is None
    assert (tmp_path / "models" / "example-model" / "manifest.json").is_file()


def test_quantize_accepts_a_budget_from_zero_to_one_hundred() -> None:
    from qwen36_35b_a3b.metal41.commands import _expert_budget, main

    assert _expert_budget("0") == 0.0
    assert _expert_budget("20") == 20.0
    assert _expert_budget("100") == 100.0
    with pytest.raises(argparse.ArgumentTypeError, match="outside 0..100"):
        _expert_budget("-1")
    with pytest.raises(argparse.ArgumentTypeError, match="outside 0..100"):
        _expert_budget("101")
    assert main(["quantize", "--expert-fp8", "101"]) == 2


def test_record_name_uses_the_expert_percentage() -> None:
    from qwen36_35b_a3b.metal41.convert import record_name

    plain = Path("models/Example-Model")
    assert record_name(plain) == "Example-Model-fp4"
    assert record_name(plain, 20) == "Example-Model-fp8-e20"
    checkout = Path("models/Qwen3.6-35B-A3B-bf16")
    assert record_name(checkout, 20) == "Qwen3.6-35B-A3B-fp8-e20"
    assert record_name(checkout, 0) == "Qwen3.6-35B-A3B-fp4"
    assert record_name(checkout, 100) == "Qwen3.6-35B-A3B-fp8-e100"
    snapshot = Path("hub/models--org--Example-Model/snapshots/abc123")
    assert record_name(snapshot) == "Example-Model-fp4"


def test_a_widths_file_of_fours_keeps_the_fp4_stride(tmp_path: Path) -> None:
    from qwen36_35b_a3b.metal41.atlas import EXPERTS, LAYERS, read_expert_layout

    folder = tmp_path / "experts"
    folder.mkdir()
    (folder / "widths.bin").write_bytes(bytes([4]) * (LAYERS * EXPERTS))
    (folder / "offsets.bin").write_bytes(b"\xff" * (LAYERS * EXPERTS * 8))
    layout = read_expert_layout(tmp_path)
    assert layout.mixed is False
    assert int(layout.offsets[0, 3]) == 3 * EXPERT_IMAGE


def test_an_fp8_width_needs_the_layer_file(tmp_path: Path) -> None:
    from qwen36_35b_a3b.metal41.atlas import EXPERTS, LAYERS, read_expert_layout

    folder = tmp_path / "experts"
    folder.mkdir()
    widths = np.full((LAYERS, EXPERTS), 4, dtype=np.uint8)
    widths[0, 0] = 8
    (folder / "widths.bin").write_bytes(widths.tobytes())
    with pytest.raises(FileNotFoundError):
        read_expert_layout(tmp_path)


def test_s3_accounts_an_image_by_its_own_length() -> None:
    from qwen36_35b_a3b.metal41.atlas import S3Fifo

    fifo = S3Fifo(1000, 100)
    fifo.insert((0, 1), 300)
    assert fifo._small_bytes == 300
    assert fifo.relieve(set()) == (0, 1)
    assert fifo._small_bytes == 0


def test_byte_arena_reuses_a_freed_image() -> None:
    from qwen36_35b_a3b.metal41.atlas import ByteArena

    arena = ByteArena(4096)
    first = arena.alloc(100)
    second = arena.alloc(100)
    assert first == 0
    assert second == 128
    arena.free(first, 100)
    assert arena.alloc(100) == 0


def test_sequential_windows_cover_a_short_gap() -> None:
    from qwen36_35b_a3b.metal41.atlas import _PIECE, sequential_windows

    piece = _PIECE
    assert sequential_windows([(0, 100), (200, 100)], piece * 4) == [(0, 300)]
    assert sequential_windows([(0, 100), (piece + 100, 100)], piece * 4) == [
        (0, 100),
        (piece + 100, 100),
    ]


class _Span:
    def __init__(self, nbytes: int) -> None:
        self.data = bytearray(nbytes)

    def contents(self) -> _Span:
        return self

    def as_buffer(self, nbytes: int) -> memoryview:
        return memoryview(self.data)[:nbytes]


def test_a_short_expert_read_fills_the_piece(tmp_path: Path) -> None:
    import os

    from qwen36_35b_a3b.metal41.atlas import _PIECE, _pread_into

    blob = bytes([index % 251 for index in range(_PIECE)])
    path = tmp_path / "layer.bin"
    path.write_bytes(blob)
    fd = os.open(path, os.O_RDONLY)
    try:
        out = bytearray(_PIECE)
        _pread_into(fd, memoryview(out), 0)
    finally:
        os.close(fd)
    assert bytes(out) == blob


def test_a_layer_file_is_pread_in_pieces(tmp_path: Path) -> None:
    from qwen36_35b_a3b.metal41.atlas import _PIECE, _read_file

    payload = bytes([index % 251 for index in range(_PIECE + 16)])
    path = tmp_path / "0.bin"
    path.write_bytes(payload)
    notes: list[int] = []
    span = _Span(len(payload))
    _read_file(span, path, len(payload), notes.append)
    assert bytes(span.data) == payload
    assert notes == [_PIECE, 16]


def test_a_short_layer_file_names_the_path(tmp_path: Path) -> None:
    from qwen36_35b_a3b.metal41.atlas import _read_file

    path = tmp_path / "0.bin"
    path.write_bytes(b"abc")
    with pytest.raises(OSError, match="0.bin stopped at 3 of 8"):
        _read_file(_Span(8), path, 8)


def test_a_resident_slice_is_pread_into_the_span(tmp_path: Path) -> None:
    from qwen36_35b_a3b.metal41.forward import _file_buffer

    payload = bytes([index % 251 for index in range(64)])
    path = tmp_path / "resident.bin"
    path.write_bytes(payload)
    notes: list[int] = []
    held: list[_Span] = []

    def allocate(nbytes: int) -> _Span:
        span = _Span(nbytes)
        held.append(span)
        return span

    session = SimpleNamespace(allocate=allocate, _load_note=notes.append)
    _file_buffer(session, path, start=10, nbytes=20)
    assert bytes(held[0].data[:20]) == payload[10:30]
    assert notes == [20]


def test_an_index_table_is_pread_into_the_span(tmp_path: Path) -> None:
    from qwen36_35b_a3b.metal41.forward import _index_span, _span_array

    payload = bytes([index % 251 for index in range(32)])
    path = tmp_path / "widths.bin"
    path.write_bytes(payload)
    held: list[_Span] = []

    def allocate(nbytes: int) -> _Span:
        span = _Span(nbytes)
        held.append(span)
        return span

    buffer = _index_span(SimpleNamespace(allocate=allocate), path, len(payload))
    viewed = _span_array(buffer, len(payload), np.dtype(np.uint8), (4, 8))
    assert bytes(held[0].data[: len(payload)]) == payload
    assert viewed.tobytes() == payload
    held[0].data[0] = 9
    assert int(viewed.reshape(-1)[0]) == 9


def test_an_index_table_rejects_the_wrong_length(tmp_path: Path) -> None:
    from qwen36_35b_a3b.metal41.forward import _index_span

    path = tmp_path / "order.bin"
    path.write_bytes(b"abcd")
    with pytest.raises(RuntimeError, match="order.bin is 4 bytes, not 8"):
        _index_span(SimpleNamespace(), path, 8)


def test_a_computed_offset_table_lands_in_the_span() -> None:
    from qwen36_35b_a3b.metal41.forward import _fill_span, _span_array

    values = np.arange(4, dtype="<u8") * np.uint64(128)
    held: list[_Span] = []

    def allocate(nbytes: int) -> _Span:
        span = _Span(nbytes)
        held.append(span)
        return span

    buffer = _fill_span(SimpleNamespace(allocate=allocate), values)
    viewed = _span_array(buffer, int(values.nbytes), np.dtype("<u8"), (4,))
    assert viewed.tolist() == [0, 128, 256, 384]
    held[0].data[0] = 7
    assert int(viewed[0]) == 7


def test_grow_releases_the_previous_planes(monkeypatch: pytest.MonkeyPatch) -> None:
    from qwen36_35b_a3b.metal41 import forward as fwd
    from qwen36_35b_a3b.metal41.forward import Qwen36Runtime

    monkeypatch.setattr(fwd, "kv_buffer_bytes", lambda mode, positions: 64)
    monkeypatch.setattr(fwd, "_reserved_bytes", lambda *args: 0)
    monkeypatch.setattr(fwd, "atlas_slots", lambda *args, **kwargs: 8)
    released: list[object] = []
    runtime = Qwen36Runtime.__new__(Qwen36Runtime)
    old_k, old_v = object(), object()
    runtime.refresh_budget = lambda: None
    runtime._drop_pending = lambda: None
    runtime._plane_bytes = lambda buf, pos: b"x"
    runtime._free_device = lambda bufs: released.extend(bufs)
    runtime._placed_plane = lambda *args, **kwargs: "plane"
    runtime._remember = lambda: None
    runtime._note = lambda *args, **kwargs: None
    runtime._plane_at = lambda positions: 0
    runtime.atlas = SimpleNamespace(
        layout=SimpleNamespace(mixed=False),
        slots=8,
        retune=lambda session, reserved: None,
    )
    runtime.session = SimpleNamespace(wait_inflight=lambda: None)
    runtime.max_pos = 4096
    runtime.filled = 10
    runtime._context_limit = 131072
    runtime.kv_cache = "half"
    runtime._resident_bytes = 0
    runtime._mtp_extra = 0
    runtime.max_memory = 10**12
    runtime.k_cache = [old_k]
    runtime.v_cache = [old_v]
    assert runtime._grow(5000) is True
    assert released == [old_k, old_v]
    assert runtime.k_cache == ["plane"]
    assert runtime.v_cache == ["plane"]
    assert runtime.max_pos == 8192


def test_s3_evicts_a_one_hit_before_a_reused_expert() -> None:
    from qwen36_35b_a3b.metal41.atlas import S3Fifo

    span = 100
    fifo = S3Fifo(span * 10, span)
    one = (0, 1)
    other = (0, 2)
    fifo.insert(one)
    fifo.insert(other)
    assert fifo.relieve(set()) == one
    fifo.hit(other)
    fifo.insert((0, 3))
    assert fifo.relieve(set()) is None
    assert fifo.place(other) == "m"
    fifo.insert((0, 4))
    assert fifo.relieve(set()) == (0, 3)
    assert fifo.place(other) == "m"


def test_a_longer_cache_keeps_the_tokens_already_stored() -> None:
    mode = "fp8_e4m3"
    old, new, count = 2048, 4096, 5
    src = np.zeros(kv_buffer_bytes(mode, old), dtype=np.uint8)
    src[: 2 * old * 256].reshape(2, old, 256)[1, 4, 9] = 77
    src[2 * old * 256 :].reshape(2, old, 8)[1, 4, 2] = 13
    packed = repack_plane(src, old, new, count, mode, "key")
    assert packed[: 2 * new * 256].reshape(2, new, 256)[1, 4, 9] == 77
    assert packed[2 * new * 256 :].reshape(2, new, 8)[1, 4, 2] == 13
    value = np.zeros(kv_buffer_bytes(mode, old), dtype=np.uint8)
    value[: 2 * old * 256].reshape(2, 256, old)[0, 3, 4] = 41
    moved = repack_plane(value, old, new, count, mode, "value")
    assert moved[: 2 * new * 256].reshape(2, 256, new)[0, 3, 4] == 41
    half = "half"
    source = np.zeros(kv_buffer_bytes(half, old), dtype=np.uint8)
    source.reshape(2, 256, old, 2)[1, 7, 4, 0] = 19
    kept = repack_plane(source, old, new, count, half, "value")
    assert kept.reshape(2, 256, new, 2)[1, 7, 4, 0] == 19


def test_context_shrinks_to_the_bytes_the_cache_can_hold() -> None:
    mode = "fp8_e4m3"
    limit = 8192
    fixed = 1000
    def nothing(_positions: int) -> int:
        return 0
    full = fixed + cache_bytes(mode, 8192)
    assert fit_positions(full, fixed, mode, limit, nothing, keep=0) == 8192
    one = cache_bytes(mode, 4096)
    assert fit_positions(full, fixed, mode, limit, nothing, keep=one) == 4096
    short = fixed + cache_bytes(mode, 4096) - 1
    assert fit_positions(short, fixed, mode, limit, nothing, keep=0) is None
    assert fit_positions(fixed, fixed, mode, limit, nothing, keep=0) is None
    wider = fit_positions(full, fixed, "f32", limit, nothing, keep=0)
    assert wider is None


def test_a_tight_budget_keeps_context_by_shrinking_the_atlas() -> None:
    mode = "fp8_e4m3"
    limit = 8192
    fixed = 1000

    def nothing(_positions: int) -> int:
        return 0

    image = 1_671_168
    eight = 8 * image
    layer = 256 * image
    budget = fixed + cache_bytes(mode, limit) + eight
    assert fit_positions(budget, fixed, mode, limit, nothing, keep=eight) == limit
    assert fit_positions(budget, fixed, mode, limit, nothing, keep=layer) is None


def test_penalty_updates_keep_one_delta_per_token() -> None:
    from qwen36_35b_a3b.metal41.forward import penalty_updates

    ids, deltas = penalty_updates(1.5, {4, 9}, {9}, 0.5, {4: 2})
    assert ids == [4, 9] or set(ids) == {4, 9}
    paired = dict(zip(ids, deltas, strict=True))
    assert paired[4] == -1.5 - 1.0
    assert paired[9] == float("-inf")
    assert penalty_updates(0.0, set(), None, 0.0, None) == ([], [])


def test_a_prefill_chunk_splits_experts_that_do_not_fit() -> None:
    from qwen36_35b_a3b.metal41.prefill import masked_expert_passes

    ids = np.arange(10, dtype=np.uint32)
    assert masked_expert_passes(ids, 10) is None
    passes = masked_expert_passes(ids, 8)
    assert passes is not None and len(passes) == 2
    assert passes[0].tolist()[:8] == list(range(8))
    assert passes[0][8] == np.uint32(0xFFFFFFFF)
    assert passes[1][0] == np.uint32(0xFFFFFFFF)
    assert passes[1][8:].tolist() == [8, 9]


def test_kv_widths_and_atlas_budget() -> None:
    assert kv_mode(None) == "half"
    assert kv_mode("") == "half"
    assert kv_mode("f16") == "half"
    assert kv_mode("fp16") == "half"
    assert kv_mode("half") == "half"
    assert kv_mode("e4m3") == "fp8_e4m3"
    assert kv_mode("fp8") == "fp8_e4m3"
    assert kv_mode("fp8_e4m3") == "fp8_e4m3"
    assert kv_mode("fp4") == "e2m1"
    assert kv_mode("f32") == "f32"
    positions = 262144
    assert kv_buffer_bytes("half", positions) == 2 * positions * 512
    assert kv_buffer_bytes("fp8_e4m3", positions) == 2 * positions * 264
    assert kv_buffer_bytes("e2m1", positions) == 2 * positions * 136
    assert kv_buffer_bytes("f32", positions) == 2 * positions * 1024
    assert cache_bytes("half", 131072) == 22 * 2 * 131072 * 512
    assert cache_bytes("fp8_e4m3", 131072) == 22 * 2 * 131072 * 264
    file_bytes = 427_819_008
    reserved = 1 << 30
    assert atlas_slots(reserved + file_bytes * 40, file_bytes, reserved) == 40
    assert atlas_slots(reserved + file_bytes * 4, file_bytes, reserved) == 4
    image = 1_671_168
    images = 40 * 256
    assert atlas_slots((16 << 30), image, 6 << 30, layers=images) < images
    assert atlas_slots((32 << 30), image, 1 << 30, layers=images) == images
    from favlo.memory import parse_memory

    assert parse_memory("32GiB") == 32 << 30
    assert parse_memory("512MiB") == 512 << 20
    try:
        atlas_slots(reserved, file_bytes, reserved)
    except ValueError:
        pass
    else:
        raise AssertionError("a cap below one layer file must fail")
    from favlo.registry import models_dir

    root = models_dir() / "Qwen3.6-35B-A3B-fp4"
    if (root / "config.json").is_file():
        assert max_position(root) == 262144


def test_preserve_thinking_defaults_off_and_the_request_wins() -> None:
    from qwen36_35b_a3b.portable.chat import preserve_thinking

    assert preserve_thinking({}) is False
    assert preserve_thinking({}, None) is False
    assert preserve_thinking({}, True) is True
    assert preserve_thinking({}, False) is False
    assert preserve_thinking({"chat_template_kwargs": {"preserve_thinking": False}}, True) is False
    assert preserve_thinking({"chat_template_kwargs": {"preserve_thinking": True}}) is True
    assert preserve_thinking({"chat_template_kwargs": {}}) is False
    assert preserve_thinking({"preserve_thinking": True}, False) is True
    assert preserve_thinking({"preserve_thinking": False}, True) is False
    assert (
        preserve_thinking(
            {
                "preserve_thinking": True,
                "chat_template_kwargs": {"preserve_thinking": False},
            }
        )
        is True
    )
    try:
        preserve_thinking({"preserve_thinking": "true"})
    except RuntimeError:
        pass
    else:
        raise AssertionError("preserve_thinking must be true or false")


def test_responses_reasoning_merges_into_the_assistant_turn() -> None:
    from favlo.responses import template_messages

    messages, saw = template_messages(
        {
            "input": [
                {"type": "message", "role": "user", "content": "Hi"},
                {
                    "type": "reasoning",
                    "content": [{"type": "reasoning_text", "text": "plan"}],
                },
                {"type": "message", "role": "assistant", "content": "hello"},
                {
                    "type": "function_call",
                    "call_id": "c1",
                    "name": "glob",
                    "arguments": '{"pattern":"*.txt"}',
                },
            ]
        }
    )
    assert saw is True
    assistants = [row for row in messages if row.get("role") == "assistant"]
    assert len(assistants) == 1
    assert assistants[0]["reasoning_content"] == "plan"
    assert assistants[0]["content"] == "hello"
    assert assistants[0]["tool_calls"][0]["function"]["name"] == "glob"


def test_historical_reasoning_follows_the_preserve_setting() -> None:
    root = _chat_root()
    if root is None:
        pytest.skip("chat template is not installed")
    from qwen36_35b_a3b.portable.chat import decode_text, encode_chat

    history = [
        {"role": "user", "content": "First question"},
        {
            "role": "assistant",
            "reasoning_content": "older-trace",
            "content": "visible-answer",
        },
        {"role": "user", "content": "Second question"},
    ]
    dropped = decode_text(root, encode_chat(root, history, None, True))
    kept = decode_text(
        root, encode_chat(root, history, None, True, preserve_thinking=True)
    )
    assert "visible-answer" in dropped
    assert "older-trace" not in dropped
    assert "older-trace" in kept
    assert "visible-answer" in kept

    current = [
        {"role": "user", "content": "Use the tool"},
        {"role": "assistant", "reasoning_content": "live-trace", "content": "ok"},
        {"role": "user", "content": "<tool_response>\ndone\n</tool_response>"},
    ]
    live = decode_text(root, encode_chat(root, current, None, True))
    assert "live-trace" in live
    assert "ok" in live


def test_unsupported_effort_steps_up_or_falls_back() -> None:
    from qwen36_35b_a3b.portable.sampling import resolve_effort

    assert resolve_effort(None) is None
    assert resolve_effort("none") == "none"
    assert resolve_effort("high") == "high"
    assert resolve_effort("minimal") == "high"
    assert resolve_effort("low") == "high"
    assert resolve_effort("medium") == "high"
    assert resolve_effort("xhigh") == "high"
    assert resolve_effort("max") == "high"


def test_effort_opens_thinking_without_changing_the_card() -> None:
    from types import SimpleNamespace

    from qwen36_35b_a3b.portable.chat import _request_effort
    from qwen36_35b_a3b.portable.sampling import mode_card

    instruct = SimpleNamespace(
        variant="instruct",
        sampling={"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5},
        variants=None,
        default_variant="thinking",
        enable_thinking=None,
        reasoning_effort="none",
    )
    thinking, card = mode_card(instruct, _request_effort({"reasoning": {"effort": "low"}}))
    assert thinking is True
    assert card["temperature"] == 0.7
    closed, still = mode_card(instruct, _request_effort({"reasoning": {"effort": "none"}}))
    assert closed is False
    assert still["temperature"] == 0.7
    omitted, instruct_card = mode_card(instruct, _request_effort({}))
    assert omitted is False
    assert instruct_card["temperature"] == 0.7
    stored = SimpleNamespace(
        variant="thinking",
        sampling=None,
        variants=None,
        default_variant="thinking",
        enable_thinking=True,
        reasoning_effort="high",
    )
    open_think, _card = mode_card(stored, _request_effort({}))
    assert open_think is True


def test_omitted_sampling_uses_the_pipeline_card() -> None:
    from types import SimpleNamespace

    from qwen36_35b_a3b.portable.chat import _presence, _sampling
    from qwen36_35b_a3b.portable.sampling import mode_card

    thinking, card = mode_card(None, None)
    assert thinking is True
    assert card is not None
    assert card["presence_penalty"] == 1.5
    closed, still_default = mode_card(None, False)
    assert closed is False
    assert still_default is not None
    assert still_default["temperature"] == 1.0
    named = SimpleNamespace(
        variant="thinking",
        sampling=None,
        variants=None,
        default_variant="thinking",
        enable_thinking=None,
    )
    off, off_card = mode_card(named, False)
    assert off is False
    assert off_card is not None
    assert off_card["temperature"] == 1.0
    instruct = SimpleNamespace(
        variant="instruct",
        sampling={"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5},
        variants=None,
        default_variant="thinking",
        enable_thinking=None,
    )
    open_think, instruct_card = mode_card(instruct, True)
    assert open_think is True
    assert instruct_card["temperature"] == 0.7

    assert _sampling({}, True, None) == (1.0, 0.95, 20)
    assert _presence({}, True, None) == 1.5
    assert _sampling({}, False, None) == (1.0, 0.95, 20)
    assert _presence({}, False, None) == 1.5
    assert _presence({"presence_penalty": 0}, True, None) == 0.0


def test_kernels_match_the_host_formulas() -> None:
    report = run_checks()
    failed = [name for name, ok, _detail in report["rows"] if not ok]
    assert report["ok"], failed


def test_mtp_partial_top_matches_the_full_distribution() -> None:
    import numpy as np

    from qwen36_35b_a3b.metal41.speculate import candidate_probs, merge_top

    scores = np.arange(5000, dtype=np.float32)
    scores[10] = 10000
    threads = 256
    k = 20
    values = np.full(threads * k, -np.inf, dtype=np.float32)
    ids = np.zeros(threads * k, dtype=np.uint32)
    for tid in range(threads):
        kept: list[tuple[float, int]] = []
        for index in range(tid, scores.size, threads):
            value = float(scores[index])
            if len(kept) < k:
                kept.append((value, index))
                continue
            worst = min(range(k), key=lambda slot: (kept[slot][0], -kept[slot][1]))
            if value > kept[worst][0] or (value == kept[worst][0] and index < kept[worst][1]):
                kept[worst] = (value, index)
        for slot, (value, index) in enumerate(kept):
            values[tid * k + slot] = value
            ids[tid * k + slot] = index
    got_i, got_p = merge_top(values, ids, k, 1.0, 0.95)
    exp_i, exp_p = candidate_probs(scores, 1.0, 0.95, k)
    assert np.array_equal(np.sort(got_i), np.sort(exp_i))
    order = np.argsort(got_i)
    exp_order = np.argsort(exp_i)
    assert np.allclose(got_p[order], exp_p[exp_order])


def test_mtp_temperature_zero_is_the_argmax() -> None:
    import numpy as np

    from qwen36_35b_a3b.metal41.speculate import candidate_probs, keep_draft

    scores = np.asarray([0.2, 3.0, 1.0], dtype=np.float32)
    idx, probs = candidate_probs(scores, 0.0, 0.95, 20)
    assert int(idx[0]) == 1
    assert float(probs[0]) == 1.0
    same = np.asarray([1], dtype=np.int64)
    one = np.asarray([1.0], dtype=np.float64)
    other = np.asarray([0], dtype=np.int64)
    kept, token = keep_draft(1, same, one, same, one)
    assert kept and token == 1
    kept, token = keep_draft(1, other, one, same, one)
    assert not kept
    assert token == 0


def test_mtp_equal_distributions_keep_the_draft() -> None:
    import numpy as np

    from qwen36_35b_a3b.metal41.speculate import keep_draft

    idx = np.asarray([4, 9], dtype=np.int64)
    probs = np.asarray([0.25, 0.75], dtype=np.float64)
    kept, token = keep_draft(9, idx, probs, idx, probs)
    assert kept and token == 9


def test_mtp_draft_window_stops_at_a_stop_id() -> None:
    from qwen36_35b_a3b.metal41.speculate import draft_window

    feeds, expected = draft_window(7, [8, 9, 10], {9}, 3)
    assert feeds == [7, 8]
    assert expected == [8, 9]
    feeds, expected = draft_window(7, [8, 9], set(), 1)
    assert feeds == [7]
    assert expected == [8]
    feeds, expected = draft_window(7, [], set(), 3)
    assert feeds == [7]
    assert expected == []


def test_resident_mtp_base_is_the_dense_suffix() -> None:
    from qwen36_35b_a3b.metal41.forward import Qwen36Runtime, _resident_mtp_base

    tensors = {
        "lm_head.weight": {"file": "resident.bin", "offset": 0},
        "mtp.fc.weight": {"file": "resident.bin", "offset": 1000, "data_nbytes": 8, "scale_pad": 0},
        "mtp.layers.0.mlp.experts.down_proj": {"file": "experts/mtp.bin"},
    }
    assert _resident_mtp_base(tensors) == 1000
    assert _resident_mtp_base({"lm_head.weight": {"file": "resident.bin", "offset": 0}}) is None
    runtime = Qwen36Runtime.__new__(Qwen36Runtime)
    runtime.tensors = tensors
    runtime._mtp_resident_base = 1000
    runtime.mtp_resident = None
    runtime.resident = "language"
    with pytest.raises(RuntimeError, match="not loaded"):
        runtime._loc("mtp.fc.weight")
    runtime.mtp_resident = "suffix"
    buf, offset, _entry = runtime._loc("mtp.fc.weight")
    assert buf == "suffix"
    assert offset == 0
    buf, offset, _entry = runtime._loc("lm_head.weight")
    assert buf == "language"
    assert offset == 0


def test_a_prompt_past_the_opening_cache_fits_the_served_window() -> None:
    from favlo.responses import RequestError
    from qwen36_35b_a3b.metal41.cache import DEFAULT_CONTEXT_LENGTH
    from qwen36_35b_a3b.portable.chat import _fit_prompt

    runtime = SimpleNamespace(max_pos=2048, _context_limit=DEFAULT_CONTEXT_LENGTH)
    prompt = [1] * 3000
    messages = [{"role": "user", "content": "hello"}]
    assert _fit_prompt(runtime, {}, messages, [], False, False, prompt) == prompt
    with pytest.raises(RequestError, match="input does not fit"):
        _fit_prompt(runtime, {}, messages, [], False, False, [1] * (DEFAULT_CONTEXT_LENGTH + 1))


def test_mtp_flag_defaults_off(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from qwen36_35b_a3b.portable.chat import _mtp_depth, _mtp_flag

    body = {"temperature": 0.7, "presence_penalty": 1.5, "enable_thinking": False}
    assert _mtp_flag(body) is False
    assert _mtp_flag({**body, "mtp": False}) is False
    assert _mtp_flag({**body, "mtp": True}) is True
    monkeypatch.setattr("favlo.registry.model_mtp", lambda folder, root=None: (True, 4))
    row = SimpleNamespace(folder="example-model")
    assert _mtp_flag(body, row) is True
    assert _mtp_depth(body, row) == 4
    assert _mtp_flag({**body, "mtp": False}, row) is False
    assert _mtp_depth({**body, "mtp_depth": 2}, row) == 2
    with pytest.raises(RuntimeError, match="true or false"):
        _mtp_flag({"mtp": 1})
    assert _mtp_depth({}) == 3
    assert _mtp_depth({"mtp_depth": 4}) == 4
    with pytest.raises(RuntimeError, match="positive integer"):
        _mtp_depth({"mtp_depth": True})
