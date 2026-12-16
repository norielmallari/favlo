"""Checkpoint shapes, fp4 packing, and shader checks for Qwen3.8-27B."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from qwen38_27b.metal41.budget import (
    choose_wire,
    group_tensors,
    growth_budget,
    layout_copies,
    same_weight_image,
    startup_bytes,
    tensor_span,
)
from qwen38_27b.metal41.cache import cache_bytes, plane_bytes, sequence_cache_bytes
from qwen38_27b.metal41.checks import run_checks
from qwen38_27b.metal41.commands import installed_record
from qwen38_27b.metal41.convert import record_name
from qwen38_27b.metal41.formats import (
    dequant_fp4,
    dequant_fp8,
    ffn_promote_count,
    promoted_layer_ids,
    quantize_fp4,
    quantize_fp8,
    relative_error,
    text_shapes,
)
from qwen38_27b.metal41.forward import Qwen38Runtime, repeated_tail
from qwen38_27b.metal41.layout import FULL_LAYERS
from qwen38_27b.metal41.prefill import prefill_ids
from qwen38_27b.portable.chat import (
    _reasoning_effort,
    _stream,
    decode_text,
    encode_chat,
    encode_text,
    generation_cut,
    keeps_token_ids,
    load_tokenizer,
    redirect_open_think,
    think_closes,
)
from qwen38_27b.portable.tools import StreamText, parse_tool_calls


def _config() -> dict:
    layers = (["linear_attention"] * 3 + ["full_attention"]) * 16
    return {
        "text_config": {
            "hidden_size": 5120,
            "num_hidden_layers": 64,
            "vocab_size": 248320,
            "intermediate_size": 17408,
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "max_position_embeddings": 262144,
            "rms_norm_eps": 1e-6,
            "output_gate_type": "swish",
            "layer_types": layers,
            "rope_parameters": {
                "mrope_section": [11, 11, 10],
                "rope_theta": 10_000_000,
            },
        }
    }


def test_mtp_matrices_pack_as_fp8() -> None:
    from qwen38_27b.metal41.convert import _half_matrix_entry, _keep_half, _mtp_needs_half, _pack_array

    assert _keep_half("mtp.norm.weight", np.ones(8, dtype=np.float32)) is True
    assert _mtp_needs_half({"mtp.fc.weight": {"dtype": "fp4"}, "lm_head.weight": {"dtype": "fp4"}}) is True
    assert _mtp_needs_half({"mtp.fc.weight": {"dtype": "fp8"}}) is True
    assert _mtp_needs_half({"mtp.fc.weight": {"dtype": "half"}}) is False
    _blob, body = _half_matrix_entry(np.ones((64, 256), dtype=np.float32))
    assert body["dtype"] == "half"
    assert body["stored_shape"] == [64, 256]
    matrix = np.ones((64, 256), dtype=np.float32)
    for name in ("mtp.fc.weight", "lm_head.weight", "model.embed_tokens.weight"):
        _packed, packed = _pack_array(name, matrix, set())
        assert packed["dtype"] == "fp8"
    _packed, projection = _pack_array("model.layers.0.self_attn.q_proj.weight", matrix, set())
    assert projection["dtype"] == "fp4"


def test_a_new_27b_row_defaults_mtp_on(tmp_path: Path) -> None:
    from favlo.registry import load_registry, register_quantized, save_registry
    from qwen38_27b.metal41.commands import _ensure_mtp_on

    source = tmp_path / "bf16"
    source.mkdir()
    register_quantized(
        "example-model",
        source=source,
        alias="qwen38_27b",
        directory=tmp_path / "example-model",
        root=tmp_path,
        pipeline="qwen38_27b",
        runtime="metal41",
    )
    _ensure_mtp_on("example-model", tmp_path)
    entry = load_registry(tmp_path)["models"]["example-model"]
    assert entry["mtp"] is True
    assert entry["mtp_depth"] == 3
    data = load_registry(tmp_path)
    data["models"]["example-model"]["mtp"] = False
    save_registry(data, tmp_path)
    _ensure_mtp_on("example-model", tmp_path)
    assert load_registry(tmp_path)["models"]["example-model"]["mtp"] is False


def test_open_runtime_forwards_owner(monkeypatch: pytest.MonkeyPatch) -> None:
    from qwen38_27b.metal41.runtime import open_device

    captured: dict[str, object] = {}
    caps: list[object] = []

    def fake(path: Path, **kwargs: object) -> str:
        captured["path"] = path
        captured.update(kwargs)
        return "runtime"

    monkeypatch.setattr("qwen38_27b.metal41.runtime.Qwen38Runtime", fake)
    monkeypatch.setattr("favlo.memory.memory.set_max_memory", caps.append)
    assert open_device(Path("record"), owner="qwen38_27b:7") == "runtime"
    assert captured["owner"] == "qwen38_27b:7"
    assert "max_memory" not in captured
    assert captured["mtp"] is False
    assert caps == [None]
    assert open_device(Path("record"), mtp=True, max_memory="16GiB") == "runtime"
    assert captured["mtp"] is True
    assert caps == [None, "16GiB"]


def test_fit_ceiling_keeps_the_larger_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = Qwen38Runtime.__new__(Qwen38Runtime)
    runtime._fit_ceiling = 0
    runtime.filled = 0
    runtime.max_pos = 0
    runtime.kv_slots = 16
    runtime.k_cache = []
    answers = iter((1000, 400, 2500))
    monkeypatch.setattr("favlo.memory.memory.budget", lambda: next(answers))
    runtime.refresh_budget()
    assert runtime._fit_ceiling == 1000
    assert runtime._budget() == 1000
    assert runtime._growth_budget() == 2500


def test_a_missing_record_keeps_the_passed_owner(tmp_path: Path) -> None:
    from qwen38_27b.metal41.forward import Qwen38Runtime

    owner = "qwen38_27b:7"
    held: dict[str, str] = {}

    class _Probe(Qwen38Runtime):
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
    from qwen38_27b.metal41.forward import Qwen38Runtime

    held: dict[str, str] = {}

    class _Probe(Qwen38Runtime):
        def __init__(self, path: Path, **kwargs: object) -> None:
            try:
                super().__init__(path, **kwargs)
            except FileNotFoundError:
                held["owner"] = self._owner
                raise

    with pytest.raises(FileNotFoundError):
        _Probe(tmp_path)
    minted = held["owner"]
    assert minted.startswith("qwen38_27b:")
    assert minted != "qwen38_27b:7"


def test_text_shapes_follow_the_checkpoint_config() -> None:
    shapes = text_shapes(_config())
    assert shapes.hidden == 5120
    assert shapes.layers == 64
    assert shapes.vocab == 248320
    assert shapes.intermediate == 17408
    assert shapes.full_heads == 24
    assert shapes.kv_heads == 4
    assert shapes.head_dim == 256
    assert shapes.linear_q_heads == 16
    assert shapes.linear_v_heads == 48
    assert shapes.linear_head_dim == 128
    assert shapes.conv_kernel == 4
    assert shapes.rotary_pairs == 32
    assert shapes.mrope_section == (11, 11, 10)
    assert shapes.context == 262144
    assert shapes.output_gate == "swish"
    assert shapes.layer_types.count("full_attention") == 16
    assert shapes.layer_types.count("linear_attention") == 48
    assert shapes.layer_types[:4] == (
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    )


def test_one_token_cache_bytes() -> None:
    assert plane_bytes(1, "fp8_e4m3") == 4 * 264
    assert plane_bytes(1, "half") == 4 * 512
    from qwen38_27b.metal41.cache import kv_mode

    assert kv_mode("half") == "half"
    assert kv_mode("f16") == "half"
    assert kv_mode("fp16") == "half"
    assert kv_mode("fp8_e4m3") == "fp8_e4m3"
    assert kv_mode("e4m3") == "fp8_e4m3"
    assert kv_mode("fp8") == "fp8_e4m3"
    assert kv_mode(None) == "half"
    assert kv_mode("") == "half"
    assert cache_bytes(1) == 65536
    assert cache_bytes(1, "fp8_e4m3") == 33792
    assert cache_bytes(1, "half") == 65536
    assert cache_bytes(262144) == 65536 * 262144
    assert sequence_cache_bytes(1, 17) == 69632
    assert sequence_cache_bytes(1, 17, "fp8_e4m3") == 35904
    assert sequence_cache_bytes(1, 17, "half") == 69632


def test_repeated_tail_catches_a_copied_span() -> None:
    block = list(range(16))
    assert repeated_tail(block + block[:-1]) is False
    assert repeated_tail(block + block) is True
    assert repeated_tail([7] * 8) is False


def test_fp4_round_ties_to_even() -> None:
    row = np.zeros(32, dtype=np.float32)
    row[0] = 6.0
    row[1] = 0.25
    row[2] = 0.75
    row[3] = -0.75
    packed, scales = quantize_fp4(row.reshape(1, 32))
    got = dequant_fp4(packed, scales, 1, 32)
    assert got[0, 0] == np.float32(6.0)
    assert got[0, 1] == np.float32(0.0)
    assert got[0, 2] == np.float32(1.0)
    assert got[0, 3] == np.float32(-1.0)


def test_tool_call_markup_becomes_an_openai_call() -> None:
    text = (
        "ok\n<tool_call><function=grove>\n"
        "<parameter=count>\n6</parameter>\n"
        "</function></tool_call>"
    )
    prefix, calls = parse_tool_calls(text)
    assert prefix == "ok"
    assert calls[0]["function"]["name"] == "grove"
    assert calls[0]["function"]["arguments"] == '{"count": "6"}'


def test_reasoning_effort_none_uses_the_template_default() -> None:
    assert _reasoning_effort({}) is None
    assert _reasoning_effort({"reasoning_effort": None}) is None
    assert _reasoning_effort({"reasoning_effort": "none"}) is None
    assert _reasoning_effort({"reasoning_effort": "None"}) is None
    assert _reasoning_effort({"chat_template_kwargs": {"reasoning_effort": "none"}}) is None
    assert _reasoning_effort({"reasoning_effort": "low"}) == "low"
    assert _reasoning_effort({"chat_template_kwargs": {"reasoning_effort": "medium"}}) == "medium"
    assert _reasoning_effort({"reasoning_effort": "minimal"}) == "low"
    assert _reasoning_effort({"reasoning_effort": "high"}) == "xhigh"
    assert _reasoning_effort({"reasoning_effort": "max"}) == "xhigh"


def test_resolve_effort_maps_onto_the_template_set() -> None:
    from qwen38_27b.portable.sampling import mode_card, resolve_effort

    assert resolve_effort(None) is None
    assert resolve_effort("none") == "none"
    assert resolve_effort("low") == "low"
    assert resolve_effort("medium") == "medium"
    assert resolve_effort("xhigh") == "xhigh"
    assert resolve_effort("minimal") == "low"
    assert resolve_effort("high") == "xhigh"
    assert resolve_effort("max") == "xhigh"

    from qwen38_27b.portable.chat import _request_effort

    instruct = SimpleNamespace(
        variant="instruct",
        sampling={"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5},
        variants=None,
        default_variant="thinking",
        enable_thinking=False,
        reasoning_effort=None,
    )
    thinking, card = mode_card(instruct, _request_effort({"reasoning": {"effort": "high"}}))
    assert thinking is True
    assert card["temperature"] == 0.7
    closed, still = mode_card(instruct, _request_effort({"reasoning": {"effort": "none"}}))
    assert closed is False
    assert still["temperature"] == 0.7
    omitted, _card = mode_card(
        SimpleNamespace(
            variant=None,
            sampling={"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0},
            variants=None,
            default_variant="thinking",
            enable_thinking=True,
            reasoning_effort="medium",
        ),
        _request_effort({}),
    )
    assert omitted is True


def test_responses_body_is_the_generation_path(monkeypatch: pytest.MonkeyPatch) -> None:
    from pathlib import Path

    from favlo.reply import MemoryReply
    from qwen38_27b.portable.chat import handle_responses

    seen: dict[str, object] = {}
    rendered: list[tuple[object, object]] = []

    def encode(*_args, **_kwargs):
        thinking = _args[3] if len(_args) > 3 else None
        effort = _args[4] if len(_args) > 4 else None
        rendered.append((thinking, effort))
        seen["effort"] = effort
        seen["tools"] = _args[2] if len(_args) > 2 else None
        return [1, 2]

    monkeypatch.setattr("qwen38_27b.portable.chat.encode_chat", encode)
    monkeypatch.setattr(
        "qwen38_27b.portable.chat.decode_text",
        lambda _root, _ids: "<think>\nplan\n</think>\nsix carrots",
    )
    monkeypatch.setattr("qwen38_27b.metal41.vision.collect_images", lambda *_args, **_kwargs: [])
    monkeypatch.setattr("qwen38_27b.portable.chat._forced_call", lambda *_args, **_kwargs: ([], False))

    class Runtime:
        root = Path(".")
        _hit_limit = False
        _limit = 131072
        _cached_tokens = 0
        _prefill_seconds = 0.0
        _decode_seconds = 0.0
        _output_ids: list[int] = []

        def generate(self, prompt, limit, stop, **kwargs):
            del prompt, limit, stop
            seen["mtp"] = kwargs.get("mtp")
            seen["depth"] = kwargs.get("mtp_depth")
            self._output_ids = [7]
            return [7]

    reply = MemoryReply("qwen38_27b")
    handle_responses.handle_responses(
        reply,
        Runtime(),
        {
            "model": "qwen38_27b",
            "input": "carrots",
            "reasoning": {"effort": "low"},
            "favlo:mtp": True,
            "favlo:mtp_depth": 3,
        },
        None,
        None,
        {},
    )
    assert reply.status == 200
    assert reply.body["object"] == "response"
    assert reply.body["status"] == "completed"
    assert reply.body["output"][-1]["type"] == "message"
    assert reply.body["output"][-1]["content"][0]["text"] == "six carrots"
    assert reply.body["output"][0]["type"] == "reasoning"
    assert "plan" in reply.body["output"][0]["content"][0]["text"]
    assert seen["effort"] == "low"
    assert rendered[0] == (True, "low")
    assert seen["mtp"] is True
    assert seen["depth"] == 3

    open_think = MemoryReply("qwen38_27b")
    monkeypatch.setattr("qwen38_27b.portable.chat.decode_text", lambda _root, _ids: "still planning")
    handle_responses.handle_responses(
        open_think,
        Runtime(),
        {"model": "qwen38_27b", "input": "carrots", "reasoning": {"effort": "low"}},
        None,
        None,
        {},
    )
    assert open_think.body["output"][-1]["content"][0]["text"] == ""
    assert open_think.body["output"][0]["content"][0]["text"] == "still planning"

    forced = MemoryReply("qwen38_27b")
    handle_responses.handle_responses(
        forced,
        Runtime(),
        {
            "model": "qwen38_27b",
            "input": "carrots",
            "reasoning": {"effort": "low"},
            "tools": [{"type": "function", "name": "grove", "parameters": {"type": "object"}}],
            "tool_choice": {"type": "function", "name": "grove"},
        },
        None,
        None,
        {},
    )
    assert rendered[-1][0] is False

    short = MemoryReply("qwen38_27b")
    handle_responses.handle_responses(
        short,
        Runtime(),
        {"model": "qwen38_27b", "input": "carrots", "max_output_tokens": 8},
        None,
        None,
        {},
    )
    assert short.status == 400

    quiet = MemoryReply("qwen38_27b")
    handle_responses.handle_responses(
        quiet,
        Runtime(),
        {
            "model": "qwen38_27b",
            "input": "Name one fruit.",
            "reasoning": {"effort": "none"},
            "tools": [{"type": "function", "name": "locker", "parameters": {"type": "object"}}],
            "tool_choice": "none",
        },
        None,
        None,
        {},
    )
    assert quiet.status == 200
    assert seen["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "locker",
                "description": "",
                "parameters": {"type": "object"},
            },
        }
    ]
    assert rendered[-1][0] is False
    assert not any(item.get("type") == "function_call" for item in quiet.body["output"])


def test_auto_truncation_drops_the_oldest_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    from favlo.responses import RequestError
    from qwen38_27b.portable.chat import _fit_prompt

    def render(_runtime, messages, _tools, _thinking, _effort, _keep):
        return [0] * (len(messages) * 10)

    monkeypatch.setattr("qwen38_27b.portable.chat._render", render)

    class Runtime:
        _limit = 25

    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "old"},
        {"role": "user", "content": "new"},
    ]
    prompt = _fit_prompt(
        Runtime(),
        {"truncation": "auto"},
        messages,
        [],
        False,
        None,
        True,
        [0] * 30,
    )
    assert prompt == [0] * 20
    assert [item["content"] for item in messages] == ["s", "new"]

    blocked = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "old"},
        {"role": "user", "content": "new"},
    ]
    with pytest.raises(RequestError, match="input does not fit"):
        _fit_prompt(Runtime(), {}, blocked, [], False, None, True, [0] * 30)


def test_ffn_percentage_selects_whole_layers() -> None:
    assert ffn_promote_count(0, 64) == 0
    assert ffn_promote_count(10, 64) == 6
    assert ffn_promote_count(20, 64) == 12
    assert ffn_promote_count(100, 64) == 64
    assert record_name(0, 64) == "Qwen3.8-27B-fp4"
    assert record_name(20, 64) == "Qwen3.8-27B-fp8-e20"
    assert record_name(10, 64) == "Qwen3.8-27B-fp8-e10"
    assert record_name(100, 64) == "Qwen3.8-27B-fp8"
    scores = {0: 0.2, 1: 0.2, 2: 0.9}
    assert promoted_layer_ids(scores, 2) == [0, 2]
    row = np.zeros((1, 32), dtype=np.float32)
    row[0, 0] = 448.0
    packed, scales = quantize_fp8(row)
    restored = dequant_fp8(packed, scales, 1, 32)
    assert restored[0, 0] == np.float32(448.0)
    assert relative_error(np.zeros((1, 32), dtype=np.float32)) == 0.0


def test_wired_spans_are_read_in_file_order(tmp_path: Path) -> None:
    from qwen38_27b.metal41.resident import _fill

    raw = bytearray(64)
    raw[10:14] = b"ABCD"
    raw[40:44] = b"WXYZ"
    path = tmp_path / "resident.bin"
    path.write_bytes(raw)
    view = bytearray(8)
    copies = [("late", 40, 0, 4), ("early", 10, 4, 4)]
    noted: list[int] = []
    with path.open("rb") as handle:
        _fill(handle, memoryview(view), copies, noted.append)
    assert bytes(view) == b"WXYZABCD"
    assert noted == [4, 4]
    with path.open("rb") as handle:
        with pytest.raises(RuntimeError, match="overlaps"):
            _fill(handle, memoryview(bytearray(16)), [("a", 10, 0, 8), ("b", 12, 4, 4)], None)


def test_a_retokenized_split_is_not_kept() -> None:
    root = installed_record()
    if root is None or not (root / "tokenizer.json").is_file():
        pytest.skip("quantized record is not installed")
    tokenizer = load_tokenizer(root)
    prefix = encode_text(root, "The file uses conv")
    slash_p = encode_text(root, "conv/P")[-1]
    ell = encode_text(root, "LE")[0]
    assert keeps_token_ids(tokenizer, prefix, slash_p)
    assert not keeps_token_ids(tokenizer, prefix + [slash_p], ell)
    produced: list[int] = []
    for token in encode_text(root, "The file uses conv/PLE history, KV caches."):
        assert keeps_token_ids(tokenizer, produced, token)
        produced.append(token)


def test_the_tokenizer_and_template_load_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from qwen38_27b.portable import chat

    root = tmp_path / "example-model"
    root.mkdir()
    (root / "chat_template.jinja").write_text(
        "{# " + chat._CHECKOUT_EMPTY_THINK + " #}\n{{ messages[0].content }}"
    )
    opens = {"n": 0}
    reads = {"n": 0}
    real_read = Path.read_text

    def counted_read(self: Path, *args: object, **kwargs: object) -> str:
        if self.name == "chat_template.jinja":
            reads["n"] += 1
        return real_read(self, *args, **kwargs)

    class _Codec:
        @staticmethod
        def from_file(path: str) -> "_Codec":
            del path
            opens["n"] += 1
            return _Codec()

        def encode(self, text: str) -> SimpleNamespace:
            return SimpleNamespace(ids=[len(text)])

    monkeypatch.setattr(Path, "read_text", counted_read)
    monkeypatch.setattr(chat, "Tokenizer", _Codec)
    key = str(root)
    chat._TOKENIZERS.pop(key, None)
    chat._TEMPLATES.pop(key, None)
    messages = [{"role": "user", "content": "hi"}]
    first = chat.encode_chat(root, messages, None, False)
    second = chat.encode_chat(root, messages, None, True)
    assert first == second
    assert opens["n"] == 1
    assert reads["n"] == 1


def test_a_template_without_the_empty_think_block_is_not_cached(tmp_path: Path) -> None:
    from qwen38_27b.portable import chat

    root = tmp_path / "example-model"
    root.mkdir()
    (root / "chat_template.jinja").write_text("{{ messages[0].content }}")
    chat._TEMPLATES.pop(str(root), None)
    messages = [{"role": "user", "content": "hi"}]
    with pytest.raises(ValueError, match="empty think"):
        chat.encode_chat(root, messages, None, False)
    assert str(root) not in chat._TEMPLATES


def test_think_closes_are_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    from qwen38_27b.portable import chat

    root = Path("example-model")
    chat._MARKERS.pop(str(root), None)
    calls: list[str] = []

    def fake(_root: Path, text: str) -> list[int]:
        calls.append(text)
        if text == "<tool_call>":
            return [7]
        if text == "</think>\n\n":
            return [1, 2]
        return [3, 4, 5]

    monkeypatch.setattr(chat, "encode_text", fake)
    assert chat.think_closes(root) == ([1, 2], [3, 4, 5], 7)
    assert chat.think_closes(root) == ([1, 2], [3, 4, 5], 7)
    assert calls == ["<tool_call>", "</think>\n\n", "\n</think>\n\n"]


def test_the_draw_tokenizer_is_not_the_lookup_method(monkeypatch: pytest.MonkeyPatch) -> None:
    from qwen38_27b.metal41.forward import Qwen38Runtime

    class _Codec:
        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            del ids, skip_special_tokens
            return "ok"

        def encode(self, text: str) -> SimpleNamespace:
            del text
            return SimpleNamespace(ids=[1])

    codec = _Codec()
    monkeypatch.setattr("qwen38_27b.portable.chat.load_tokenizer", lambda root: codec)
    runtime = object.__new__(Qwen38Runtime)
    runtime.root = Path(".")
    assert runtime._tokenizer() is codec
    assert runtime._tokenizer().decode([1]) == "ok"


def test_preserve_thinking_defaults_off_and_either_field_overrides() -> None:
    from qwen38_27b.portable.chat import preserve_thinking

    assert preserve_thinking({}) is False
    assert preserve_thinking({"preserve_thinking": True}) is True
    assert preserve_thinking({"preserve_thinking": False}) is False
    assert preserve_thinking({"chat_template_kwargs": {"preserve_thinking": False}}) is False
    assert preserve_thinking({"chat_template_kwargs": {"preserve_thinking": True}}) is True
    assert (
        preserve_thinking(
            {
                "preserve_thinking": False,
                "chat_template_kwargs": {"preserve_thinking": True},
            }
        )
        is False
    )
    assert preserve_thinking({"preserve_thinking": None, "chat_template_kwargs": {"preserve_thinking": False}}) is False
    assert preserve_thinking({}, None) is False
    assert preserve_thinking({}, True) is True
    assert preserve_thinking({}, False) is False
    assert preserve_thinking({"chat_template_kwargs": {"preserve_thinking": False}}, True) is False
    assert preserve_thinking({"preserve_thinking": True}, False) is True
    assert preserve_thinking({"preserve_thinking": False}, True) is False
    with pytest.raises(RuntimeError):
        preserve_thinking({"preserve_thinking": "false"})


def test_preserve_thinking_false_reaches_the_template(monkeypatch: pytest.MonkeyPatch) -> None:
    from pathlib import Path

    from favlo.reply import MemoryReply
    from qwen38_27b.portable.chat import handle_responses

    seen: dict[str, object] = {}

    def encode(*_args, **kwargs):
        seen["preserve"] = kwargs.get("preserve_thinking")
        return [1, 2]

    monkeypatch.setattr("qwen38_27b.portable.chat.encode_chat", encode)
    monkeypatch.setattr("qwen38_27b.portable.chat.decode_text", lambda _root, _ids: "apple")
    monkeypatch.setattr("qwen38_27b.metal41.vision.collect_images", lambda *_args, **_kwargs: [])
    monkeypatch.setattr("qwen38_27b.portable.chat._forced_call", lambda *_args, **_kwargs: ([], False))

    class Runtime:
        root = Path(".")
        _hit_limit = False
        _limit = 131072
        _cached_tokens = 0
        _prefill_seconds = 0.0
        _decode_seconds = 0.0
        _output_ids: list[int] = []

        def generate(self, prompt, limit, stop, **kwargs):
            del prompt, limit, stop, kwargs
            self._output_ids = [7]
            return [7]

    reply = MemoryReply("qwen38_27b")
    handle_responses.handle_responses(
        reply,
        Runtime(),
        {
            "model": "qwen38_27b",
            "input": [
                {"type": "message", "role": "user", "content": "one"},
                {
                    "type": "reasoning",
                    "content": [{"type": "reasoning_text", "text": "old"}],
                },
                {"type": "message", "role": "assistant", "content": "a"},
                {"type": "message", "role": "user", "content": "two"},
            ],
            "reasoning": {"effort": "none"},
            "preserve_thinking": False,
        },
        None,
        None,
        {},
    )
    assert reply.status == 200
    assert seen["preserve"] is False

    kept = MemoryReply("qwen38_27b")
    handle_responses.handle_responses(
        kept,
        Runtime(),
        {
            "model": "qwen38_27b",
            "input": "two",
            "reasoning": {"effort": "none"},
            "preserve_thinking": True,
        },
        None,
        None,
        {},
    )
    assert kept.status == 200
    assert seen["preserve"] is True


def test_false_preserve_thinking_drops_reasoning_before_the_latest_user() -> None:
    root = installed_record()
    if root is None or not (root / "chat_template.jinja").is_file():
        pytest.skip("quantized record is not installed")
    history = [
        {"role": "user", "content": "Read notes.txt"},
        {"role": "assistant", "content": "First.", "reasoning_content": "old thought"},
        {"role": "user", "content": "Read it again"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "new thought",
            "tool_calls": [
                {"function": {"name": "read_file", "arguments": {"path": "notes.txt"}}}
            ],
        },
        {"role": "tool", "content": "ok"},
    ]
    kept = decode_text(root, encode_chat(root, history, None, True, preserve_thinking=True))
    dropped = decode_text(root, encode_chat(root, history, None, True, preserve_thinking=False))
    assert "old thought" in kept
    assert "new thought" in kept
    assert "old thought" not in dropped
    assert "new thought" in dropped


def test_empty_think_turn_stays_a_prefix_of_the_next_prompt() -> None:
    root = installed_record()
    if root is None or not (root / "chat_template.jinja").is_file():
        pytest.skip("quantized record is not installed")
    user = [{"role": "user", "content": "Read notes.txt"}]
    first = encode_chat(root, user, None, True)
    assert decode_text(root, first).endswith("<think>\n")
    prose = encode_text(root, decode_text(root, first) + "</think>\n\nThe notes are short.")
    follow_prose = user + [
        {"role": "assistant", "content": "The notes are short.", "reasoning_content": ""}
    ]
    second_prose = encode_chat(root, follow_prose, None, True)
    assert second_prose[: len(prose)] == prose
    reasoned = encode_text(
        root, decode_text(root, first) + "Look at the file.\n</think>\n\nIt is empty."
    )
    follow_reasoned = user + [
        {
            "role": "assistant",
            "content": "It is empty.",
            "reasoning_content": "Look at the file.",
        }
    ]
    second_reasoned = encode_chat(root, follow_reasoned, None, True)
    assert second_reasoned[: len(reasoned)] == reasoned
    first_off = encode_chat(root, user, None, False)
    assert decode_text(root, first_off).endswith("<think>\n\n</think>\n\n")
    applied_off = encode_text(root, decode_text(root, first_off) + "done")
    follow_off = user + [{"role": "assistant", "content": "done"}]
    second_off = encode_chat(root, follow_off, None, False)
    assert second_off[: len(applied_off)] == applied_off
    closed = encode_chat(root, user, None, False)
    assert decode_text(root, closed).endswith("<think>\n\n</think>\n\n")
    call = (
        "<tool_call>\n<function=read_file>\n"
        "<parameter=path>\nnotes.txt\n</parameter>\n</function>\n</tool_call>"
    )
    applied_call = encode_text(root, decode_text(root, closed) + call)
    follow_call = user + [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"function": {"name": "read_file", "arguments": {"path": "notes.txt"}}}
            ],
        },
        {"role": "tool", "content": "ok"},
    ]
    second_call = encode_chat(root, follow_call, None, True, "medium")
    assert second_call[: len(applied_call)] == applied_call


def test_an_open_think_tool_call_is_stored_as_the_template_close() -> None:
    root = installed_record()
    if root is None or not (root / "chat_template.jinja").is_file():
        pytest.skip("quantized record is not installed")
    empty, text, opener = think_closes(root)
    assert decode_text(root, empty) == "</think>\n\n"
    assert decode_text(root, text) == "\n</think>\n\n"
    assert redirect_open_think(
        opener, [], closed=False, end=empty[0], tool_open=opener,
        empty_close=empty, text_close=text,
    ) == empty
    assert redirect_open_think(
        opener, [11, 22], closed=False, end=empty[0], tool_open=opener,
        empty_close=empty, text_close=text,
    ) == text
    assert redirect_open_think(
        opener, [text[0]], closed=False, end=empty[0], tool_open=opener,
        empty_close=empty, text_close=text,
    ) == text[1:]
    assert redirect_open_think(
        empty[0], [], closed=False, end=empty[0], tool_open=opener,
        empty_close=empty, text_close=text,
    ) == empty
    assert redirect_open_think(
        opener, [], closed=True, end=empty[0], tool_open=opener,
        empty_close=empty, text_close=text,
    ) is None
    assert redirect_open_think(
        11, [], closed=False, end=empty[0], tool_open=opener,
        empty_close=empty, text_close=text,
    ) is None
    user = [{"role": "user", "content": "Read notes.txt"}]
    first = encode_chat(root, user, None, False)
    call = (
        "<tool_call>\n<function=read_file>\n"
        "<parameter=path>\nnotes.txt\n</parameter>\n</function>\n</tool_call>"
    )
    stored = encode_text(root, decode_text(root, first) + call)
    follow = user + [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"function": {"name": "read_file", "arguments": {"path": "notes.txt"}}}
            ],
        },
        {"role": "tool", "content": "ok"},
    ]
    second = encode_chat(root, follow, None, True, "medium")
    assert second[: len(stored)] == stored


def test_a_forced_tool_opener_keeps_the_empty_close() -> None:
    root = installed_record()
    if root is None or not (root / "chat_template.jinja").is_file():
        pytest.skip("quantized record is not installed")
    user = [{"role": "user", "content": "Read notes.txt"}]
    first = encode_chat(root, user, None, False)
    opener = encode_text(root, "<tool_call>\n<function=read_file>\n")
    stored = [*first, *opener]
    follow = user + [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"function": {"name": "read_file", "arguments": {"path": "notes.txt"}}}
            ],
        },
        {"role": "tool", "content": "ok"},
    ]
    second = encode_chat(root, follow, None, True, "medium")
    assert second[: len(stored)] == stored


def test_a_dropped_think_shares_the_prompt_before_the_generation_suffix() -> None:
    root = installed_record()
    if root is None or not (root / "chat_template.jinja").is_file():
        pytest.skip("quantized record is not installed")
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


def test_a_later_turn_shares_the_user_turn_not_the_open_think() -> None:
    root = installed_record()
    if root is None or not (root / "chat_template.jinja").is_file():
        pytest.skip("quantized record is not installed")
    from qwen38_27b.portable.chat import encode_chat, generation_cut, user_turn_cut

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


def test_an_omitted_assistant_turn_stays_a_prefix_of_the_next_prompt() -> None:
    root = installed_record()
    if root is None or not (root / "chat_template.jinja").is_file():
        pytest.skip("quantized record is not installed")
    from qwen38_27b.portable.chat import encode_chat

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


def test_an_image_pad_before_the_cut_shifts_the_expanded_index() -> None:
    from qwen38_27b.metal41.vision import IMAGE_PAD
    from qwen38_27b.portable.chat import _expanded_cut

    text = [1, IMAGE_PAD, 2, 3]
    assert _expanded_cut(text, 3, [4]) == 6
    assert _expanded_cut(text, 1, [4]) == 1
    assert _expanded_cut(text, None, [4]) is None


def test_prefill_progress_counts_finished_tokens() -> None:
    runtime = Qwen38Runtime.__new__(Qwen38Runtime)
    runtime.console = None
    progress = SimpleNamespace(total=100, done=0)
    runtime._prefill_progress = progress
    runtime._note_prefill(40)
    assert progress.done == 40
    runtime._note_prefill(10)
    assert progress.done == 40
    runtime._note_prefill(500)
    assert progress.done == 100
    runtime._prefill_progress = None
    runtime._note_prefill(1)
    assert progress.done == 100


def test_prefill_ids_notes_each_finished_chunk(monkeypatch) -> None:
    noted: list[int] = []
    monkeypatch.setattr("qwen38_27b.metal41.prefill._chunk", lambda *_args: None)
    runtime = SimpleNamespace(
        max_pos=100_000,
        _prefill=object(),
        _check_stop=lambda: None,
        _note_prefill=noted.append,
    )
    prefill_ids(runtime, list(range(5000)), 10)
    assert noted == [2048, 4096, 5000]


def test_discard_returns_a_shared_buffer() -> None:
    from qwen38_27b.metal41.session import discard

    seen: list[int] = []

    class _Buffer:
        def setPurgeableState_(self, state: int) -> None:
            seen.append(state)

        def length(self) -> int:
            return 32

        def contents(self) -> None:
            message = "no mapping"
            raise BufferError(message)

    discard(_Buffer())
    discard(object())
    assert seen == [4]


def test_close_drops_the_device_before_another_pipeline_loads() -> None:
    runtime = Qwen38Runtime.__new__(Qwen38Runtime)
    weights = object()
    cache = object()
    scratch = object()
    seen: list[object] = []
    flushed: list[bool] = []
    purged: list[int] = []

    class _Buffer:
        def setPurgeableState_(self, state: int) -> None:
            purged.append(state)

        def length(self) -> int:
            return 32

        def contents(self) -> None:
            message = "no mapping"
            raise BufferError(message)

    class _Session:
        def close(self) -> None:
            seen.append(runtime.resident)

    class _Prefix:
        def __init__(self) -> None:
            self.adapter = SimpleNamespace(runtime=runtime)

        def flush(self) -> None:
            flushed.append(runtime.resident is not None and runtime.k_cache == [cache])

    runtime.session = _Session()
    runtime.prefix = _Prefix()
    runtime.resident = _Buffer()
    runtime.k_cache = [cache]
    runtime.v_cache = [cache]
    runtime._held = [weights]
    runtime._prefill = object()
    runtime.plane_probs = scratch
    runtime.console = None
    runtime.close()
    runtime.close()
    assert flushed == [True]
    assert seen == [None]
    assert runtime.session is None
    assert runtime.resident is None
    assert runtime.k_cache == []
    assert runtime.v_cache == []
    assert runtime._held == []
    assert runtime._prefill is None
    assert runtime.plane_probs is None
    assert runtime.prefix is None
    assert purged == [4]


def test_close_marks_a_span_reusable_before_releasing_it() -> None:
    runtime = Qwen38Runtime.__new__(Qwen38Runtime)
    order: list[str] = []

    class _Buffer:
        def setPurgeableState_(self, state: int) -> None:
            order.append(f"purge:{state}")

        def release(self) -> None:
            order.append("release")

        def length(self) -> int:
            return 32

        def contents(self) -> None:
            message = "no mapping"
            raise BufferError(message)

    class _Session:
        def finish(self) -> None:
            order.append("finish")

        def close(self) -> None:
            order.append("sweep")

    runtime.session = _Session()
    runtime.prefix = None
    runtime.resident = _Buffer()
    runtime.console = None
    runtime.close()
    assert order == ["finish", "purge:4", "release", "sweep"]


def test_extend_cache_releases_the_planes_it_replaces() -> None:
    released: list[str] = []

    class _Buf:
        def __init__(self, name: str) -> None:
            self.name = name

        def release(self) -> None:
            released.append(self.name)

    class _Session:
        def zeros(self, _nbytes: int) -> _Buf:
            return _Buf("new")

    runtime = Qwen38Runtime.__new__(Qwen38Runtime)
    old_k = _Buf("k")
    old_v = _Buf("v")
    old_parts = _Buf("parts")
    runtime.session = _Session()
    runtime.k_cache = [old_k]
    runtime.v_cache = [old_v]
    runtime.plane_parts = old_parts
    runtime.resident = None
    runtime.history = None
    runtime.state = None
    runtime.kv_cache = "half"
    runtime._restore_planes = lambda count, saved: None
    plan = SimpleNamespace(positions=4096, slots=1)
    runtime._extend_cache(plan, 0, [])
    assert released == ["parts", "k", "v"]
    assert runtime.k_cache[0].name == "new"
    assert runtime.max_pos == 4096


def test_extend_cache_keeps_the_old_planes_when_the_device_refuses() -> None:
    released: list[str] = []

    class _Buf:
        def __init__(self, name: str) -> None:
            self.name = name

        def release(self) -> None:
            released.append(self.name)

    class _Session:
        def zeros(self, _nbytes: int) -> _Buf:
            made = _Buf("partial")
            released.append("allocated")
            if released.count("allocated") > 1:
                message = "device refused a longer cache"
                raise RuntimeError(message)
            return made

    runtime = Qwen38Runtime.__new__(Qwen38Runtime)
    old = _Buf("old")
    runtime.session = _Session()
    runtime.k_cache = [old]
    runtime.v_cache = [old]
    runtime.plane_parts = old
    runtime.kv_cache = "half"
    plan = SimpleNamespace(positions=4096, slots=1)
    with pytest.raises(RuntimeError, match="device refused"):
        runtime._extend_cache(plan, 0, [])
    assert runtime.k_cache == [old]
    assert "old" not in released
    assert "partial" in released


def test_release_elastic_returns_the_weight_image() -> None:
    released: list[str] = []

    class _Buf:
        def __init__(self, name: str) -> None:
            self.name = name

        def release(self) -> None:
            released.append(self.name)

    class _Weights:
        def __init__(self) -> None:
            self.buffer = _Buf("image")

        def close(self) -> None:
            self.buffer = None

    runtime = Qwen38Runtime.__new__(Qwen38Runtime)
    runtime.weights = _Weights()
    runtime.resident = runtime.weights.buffer
    plane = _Buf("plane")
    runtime.k_cache = [plane]
    runtime.v_cache = []
    runtime.hold = None
    runtime.plane_q = _Buf("scratch")
    runtime._prefill = SimpleNamespace(mix=None)
    runtime._held = [plane]
    runtime._release_elastic()
    assert released == ["image", "plane", "scratch"]
    assert runtime.weights is None
    assert runtime.k_cache == []
    assert runtime.plane_q is None


def test_image_close_drops_the_weight_file_mapping(tmp_path: Path) -> None:
    import mmap

    from qwen38_27b.metal41.resident import DeviceImage

    path = tmp_path / "resident.bin"
    path.write_bytes(b"x" * 8192)
    handle = path.open("rb")
    mapping = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
    image = DeviceImage.__new__(DeviceImage)
    image._map = mapping
    image._view = None
    image.buffer = None
    image.offsets = {}
    image._staged_offsets = {}
    image.close()
    assert mapping.closed
    handle.close()


def test_session_close_finishes_an_open_pass() -> None:
    from qwen38_27b.metal41.session import Session

    session = Session.__new__(Session)
    ended: list[str] = []

    class _Encoder:
        def endEncoding(self) -> None:
            ended.append("end")

    class _Command:
        def commit(self) -> None:
            ended.append("commit")

        def waitUntilCompleted(self) -> None:
            ended.append("wait")

    session._pass_encoder = _Encoder()
    session._pass_command = _Command()
    session._pass_held = [object()]
    session._held = [object()]
    session.pipes = {"gemv_fp4": object()}
    session.queue = object()
    session.device = object()
    session.metal = object()
    session.close()
    assert ended == ["end", "commit", "wait"]
    assert session._pass_encoder is None
    assert session._pass_command is None
    assert session._pass_held == []
    assert session._held == []
    assert session.pipes == {}
    assert session.queue is None
    assert session.device is None
    assert session.metal is None


def test_startup_bytes_cover_the_record_and_the_cache() -> None:
    resident = 1000
    total = startup_bytes(resident, 4096)
    assert total > resident + cache_bytes(4096)
    assert total > resident + plane_bytes(4096) * FULL_LAYERS * 2


def test_phase_close_uses_format_rate_and_notes() -> None:
    from favlo.console import format_note, format_rate

    notes: list[str] = []
    ended: list[str] = []
    logged: list[str] = []

    class _Console:
        shows_bars = True
        live_decode = False

        def note(self, topic: str, **fields: object) -> None:
            notes.append(format_note(topic, **fields))

        def begin(self, phase: str, **kwargs: object) -> SimpleNamespace:
            return SimpleNamespace(
                phase=phase,
                total=kwargs["total"],
                done=0,
                closed=False,
                unit=kwargs["unit"],
            )

        def end(self, progress: SimpleNamespace, summary: str) -> None:
            progress.closed = True
            ended.append(summary)

        def log(self, line: str) -> None:
            logged.append(line)

    runtime = Qwen38Runtime.__new__(Qwen38Runtime)
    runtime.console = _Console()
    runtime._request_id = 0
    runtime._note("prompt", tokens=12)
    runtime._note("cache", hit=0)
    runtime._note("prefix_store", tokens=4)
    runtime._note("mtp_depth", depth=3)
    runtime._note("mtp", accepts=2, tries=5)
    runtime._note("context", tokens=4096)
    row = runtime._begin_phase("prefill", 8)
    runtime._end_phase(row, format_rate("prefill", 8, 2.0))
    runtime._end_phase(row, "prefill again")
    runtime._end_phase(None, format_rate("decode", 0, 0.0))
    assert notes == [
        "prompt tokens 12",
        "cache miss",
        "prefix store 4 tokens",
        "mtp depth 3",
        "mtp 2/5",
        "context 4096",
    ]
    assert ended == ["prefill 4.00 tok/s (8 tok in 2.00s)"]
    assert logged == ["decode 0 tok/s"]
    assert runtime._begin_phase("decode", 32, live=True) is None


def test_load_row_counts_bytes_and_decode_has_no_bar() -> None:
    begun: list[dict] = []

    class _Console:
        shows_bars = True
        live_decode = True
        load_detail = "qwen38_27b"

        def begin(self, phase: str, **kwargs: object) -> SimpleNamespace:
            begun.append({"phase": phase, **kwargs})
            return SimpleNamespace(
                phase=phase,
                total=kwargs["total"],
                done=0,
                closed=False,
                unit=kwargs["unit"],
            )

    runtime = Qwen38Runtime.__new__(Qwen38Runtime)
    runtime.console = _Console()
    runtime.root = SimpleNamespace(name="record")
    runtime._request_id = 3
    runtime._load_progress = runtime._begin_load(100)
    runtime._note_load(40)
    runtime._note_load(80)
    assert runtime._load_progress.done == 100
    assert begun[0]["phase"] == "load"
    assert begun[0]["unit"] == "bytes"
    decode = runtime._begin_phase("decode", 2048, live=True)
    assert decode.total == 0
    prefill = runtime._begin_phase("prefill", 50)
    assert prefill.total == 50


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


def test_stream_sends_an_empty_delta_when_a_prefill_chunk_finishes() -> None:
    import threading

    sample = threading.current_thread()
    writers: list[threading.Thread] = []

    class _Runtime:
        _hit_limit = False
        _cached_tokens = 0
        _prefill_seconds = 0.0
        _decode_seconds = 0.0
        _output_ids: list[int] = []

        def decode(self, ids: list[int]) -> str:
            return "a" * len(ids)

        def generate(self, prompt, limit, stop, **kwargs):
            del prompt, limit, stop
            kwargs["on_prefill"](2048)
            assert threading.current_thread() is sample
            kwargs["on_token"](1)
            self._output_ids = [1]
            return [1]

    from favlo.reply import MemoryReply

    class _Reply(MemoryReply):
        def event(self, payload: dict) -> None:
            if payload.get("type") == "response.output_text.delta" and payload.get("delta") == "":
                writers.append(threading.current_thread())
            super().event(payload)

    reply = _Reply("qwen38_27b")
    _stream(reply, _Runtime(), [9], [], False, 8, False)
    assert writers
    assert writers[0] is not sample
    assert writers[0].name == "favlo-stream"
    empty_at = next(
        index
        for index, payload in enumerate(reply.events)
        if isinstance(payload, dict)
        and payload.get("type") == "response.output_text.delta"
        and payload.get("delta") == ""
    )
    added = [
        payload
        for payload in reply.events
        if isinstance(payload, dict)
        and payload.get("type") == "response.output_item.added"
        and payload.get("output_index") == 1
    ]
    assert len(added) == 1
    assert isinstance(added[0].get("item"), dict)
    assert added[0]["item"].get("type") == "message"
    assert reply.events.index(added[0]) < empty_at
    from openai._models import construct_type_unchecked
    from openai._types import omit
    from openai.lib.streaming.responses._responses import ResponseStreamState
    from openai.types.responses import ResponseStreamEvent as RawResponseStreamEvent

    state = ResponseStreamState(input_tools=omit, text_format=omit)
    for payload in reply.events:
        event = construct_type_unchecked(type_=RawResponseStreamEvent, value=payload)
        state.handle_event(event)


def test_stream_decodes_off_the_sample_thread() -> None:
    import threading

    sample = threading.current_thread()
    decoded_on: list[threading.Thread] = []

    class _Runtime:
        _hit_limit = False
        _cached_tokens = 0
        _prefill_seconds = 0.0
        _decode_seconds = 0.0
        _output_ids: list[int] = []

        def decode(self, ids: list[int]) -> str:
            decoded_on.append(threading.current_thread())
            return "a" * len(ids)

        def generate(self, prompt, limit, stop, **kwargs):
            del prompt, limit, stop
            kwargs["on_token"](1)
            assert threading.current_thread() is sample
            self._output_ids = [1]
            return [1]

    from favlo.reply import MemoryReply

    reply = MemoryReply("qwen38_27b")
    _stream(reply, _Runtime(), [9], [], False, 8, False)
    assert decoded_on
    assert decoded_on[0] is not sample
    assert decoded_on[0].name == "favlo-stream"
    assert any(
        isinstance(payload, dict)
        and payload.get("type") == "response.output_text.delta"
        and payload.get("delta") == "a"
        for payload in reply.events
    )


def test_openai_chunk_streams_one_delta_per_token() -> None:
    openai = pytest.importorskip("openai")
    from openai.types.chat.chat_completion_chunk import ChatCompletionChunk

    from favlo.responses import ChatWire

    class _Runtime:
        _hit_limit = False
        _limit = 131072
        max_pos = 4096
        _cached_tokens = 1
        _prefill_seconds = 2.0
        _decode_seconds = 4.0
        _output_ids: list[int] = []

        def decode(self, ids: list[int]) -> str:
            words = {1: "Need", 2: " to", 3: "</think>", 4: "4"}
            return "".join(words[token] for token in ids)

        def generate(self, prompt, limit, stop, **kwargs):
            del prompt, limit, stop
            ids = [1, 2, 3, 4]
            on_token = kwargs["on_token"]
            for token in ids:
                on_token(token)
            self._output_ids = ids
            return ids

    from favlo.reply import MemoryReply

    inner = MemoryReply("qwen38_27b")
    reply = ChatWire(inner)
    _stream(reply, _Runtime(), [9, 9], [], False, 8, True)
    assert b"data: [DONE]\n\n" in inner.sent
    seen: list[tuple[str, object]] = []
    for payload in inner.events:
        chunk = ChatCompletionChunk.model_validate(payload)
        assert chunk.id == "chatcmpl-favlo"
        assert chunk.object == "chat.completion.chunk"
        assert chunk.model == "qwen38_27b"
        assert isinstance(chunk.created, int)
        if not chunk.choices:
            seen.append(("usage", payload["usage"]["timings"]["predicted_n"]))
            assert payload["usage"]["context_length"] == 131072
            assert payload["usage"]["prompt_tokens_details"]["cached_tokens"] == 1
            assert payload["usage"]["timings"]["prompt_n"] == 1
            assert payload["usage"]["timings"]["predicted_per_second"] == 1.0
            continue
        delta = chunk.choices[0].delta
        extra = delta.model_extra if isinstance(delta.model_extra, dict) else {}
        if extra.get("reasoning_content"):
            seen.append(("reasoning", extra["reasoning_content"]))
        elif delta.content:
            seen.append(("content", delta.content))
        elif chunk.choices[0].finish_reason:
            seen.append(("finish", chunk.choices[0].finish_reason))
    assert seen == [
        ("reasoning", "Need"),
        ("reasoning", " to"),
        ("content", "4"),
        ("finish", "stop"),
        ("usage", 4),
    ]
    del openai


def test_completion_usage_reports_the_served_window() -> None:
    from qwen38_27b.portable.chat import _usage

    runtime = SimpleNamespace(
        _limit=131072,
        max_pos=65536,
        _cached_tokens=12,
        _prefill_seconds=2.0,
        _decode_seconds=4.0,
    )
    usage = _usage(runtime, 100, 4)
    assert usage["prompt_tokens"] == 100
    assert usage["completion_tokens"] == 4
    assert usage["total_tokens"] == 104
    assert usage["context_length"] == 131072
    assert usage["prompt_tokens_details"] == {"cached_tokens": 12}
    assert usage["timings"]["prompt_n"] == 88
    assert usage["timings"]["prompt_per_second"] == 44.0
    assert usage["timings"]["predicted_n"] == 4
    assert usage["timings"]["predicted_per_second"] == 1.0


def test_usage_rate_is_zero_when_the_clock_is_zero() -> None:
    from qwen38_27b.portable.chat import _usage

    runtime = SimpleNamespace(
        _limit=131072,
        _cached_tokens=8,
        _prefill_seconds=0.0,
        _decode_seconds=0.0,
    )
    usage = _usage(runtime, 8, 1)
    assert usage["timings"]["prompt_n"] == 0
    assert usage["timings"]["prompt_per_second"] == 0.0
    assert usage["timings"]["predicted_n"] == 1
    assert usage["timings"]["predicted_per_second"] == 0.0


def test_generate_clock_ends_prefill_at_the_first_sample(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = object.__new__(Qwen38Runtime)
    runtime.console = None
    runtime.max_pos = 3
    runtime._limit = 128
    runtime.filled = 0
    runtime._record_mtp = False
    runtime.wire = SimpleNamespace(mtp=False)
    runtime.drafts = False
    runtime._mtp_wanted = False
    clock = {"t": 100.0}

    def now() -> float:
        return clock["t"]

    class Prefix:
        loaded = False
        tokens: list[int] = []
        dirty = False

        def align(self, prompt: list[int]) -> int:
            return 1

        def note(self, tokens: list[int]) -> None:
            self.tokens = list(tokens)
            clock["t"] += 3.0

        def flush(self) -> None:
            return None

    runtime.prefix = Prefix()

    def ensure(needed: int) -> bool:
        if needed == 4:
            clock["t"] += 7.0
            runtime.max_pos = 8
        return True

    runtime.ensure = ensure

    def step(token: int, pos: int, *, logits: bool, rope: tuple[int, int, int] | None = None) -> int | None:
        del rope
        runtime.filled = pos + 1
        clock["t"] += 2.0
        return 7 if logits else None

    runtime.step = step
    runtime._stable_draw = lambda produced, chosen: int(chosen)
    runtime._stabilize_output = lambda prompt, out: list(out)
    runtime._check_stop = lambda: None
    runtime._note = lambda *args, **kwargs: None
    runtime._note_prefill = lambda *args, **kwargs: None
    runtime._store_prefix = lambda: None
    runtime._begin_phase = lambda *args, **kwargs: None
    runtime._end_phase = lambda *args, **kwargs: None
    monkeypatch.setattr("qwen38_27b.metal41.forward.time.perf_counter", now)

    def on_token(_token: int) -> None:
        clock["t"] += 0.5

    out = runtime.generate([9, 10], 2, set(), on_token=on_token)
    assert out == [7, 7]
    assert runtime._prefill_seconds == pytest.approx(2.0)
    assert runtime._decode_seconds == pytest.approx(12.5)

    clock["t"] = 100.0
    runtime.filled = 0
    runtime.max_pos = 3
    one = runtime.generate([9, 10], 1, set(), on_token=on_token)
    assert one == [7]
    assert runtime._prefill_seconds == pytest.approx(2.0)
    assert runtime._decode_seconds == 0.0


def test_openai_tool_call_delta_carries_an_index() -> None:
    pytest.importorskip("openai")
    from openai.types.chat.chat_completion_chunk import ChatCompletionChunk

    from favlo.responses import ChatWire

    class _Runtime:
        _hit_limit = False
        _cached_tokens = 0
        _prefill_seconds = 0.0
        _decode_seconds = 1.0
        _output_ids: list[int] = []

        def decode(self, ids: list[int]) -> str:
            text = "<tool_call>\n<function=grove>\n</function>\n</tool_call>"
            return text if ids else ""

        def generate(self, prompt, limit, stop, **kwargs):
            del prompt, limit, stop
            kwargs["on_token"](1)
            self._output_ids = [1]
            return [1]

    from favlo.reply import MemoryReply

    inner = MemoryReply("qwen38_27b")
    reply = ChatWire(inner)
    _stream(reply, _Runtime(), [9], [], False, 8, False)
    calls = [
        chunk.choices[0].delta.tool_calls
        for payload in inner.events
        if (chunk := ChatCompletionChunk.model_validate(payload)).choices
        and chunk.choices[0].delta.tool_calls
    ]
    assert calls and calls[0][0].index == 0
    assert calls[0][0].function is not None
    assert calls[0][0].function.name == "grove"
    arguments = "".join(
        call.function.arguments
        for group in calls
        for call in group
        if call.function is not None and call.function.arguments
    )
    assert arguments == "{}"


def test_tool_call_argument_deltas_arrive_in_pieces() -> None:
    import json

    pytest.importorskip("openai")
    from openai.types.chat.chat_completion_chunk import ChatCompletionChunk

    from favlo.responses import ChatWire

    text = "<tool_call>\n<function=locker>\n<parameter=code>\npebble-7</parameter>\n</tool_call>"

    class _Runtime:
        _hit_limit = False
        _cached_tokens = 0
        _prefill_seconds = 0.0
        _decode_seconds = 1.0
        _output_ids: list[int] = []

        def decode(self, ids: list[int]) -> str:
            return text[: len(ids)]

        def generate(self, prompt, limit, stop, **kwargs):
            del prompt, limit, stop
            on_token = kwargs["on_token"]
            for index in range(1, len(text) + 1):
                on_token(index)
            self._output_ids = list(range(1, len(text) + 1))
            return self._output_ids

    from favlo.reply import MemoryReply

    inner = MemoryReply("qwen38_27b")
    reply = ChatWire(inner)
    _stream(reply, _Runtime(), [9], [], False, 8, False)
    pieces = [
        call.function.arguments
        for payload in inner.events
        if (chunk := ChatCompletionChunk.model_validate(payload)).choices
        and chunk.choices[0].delta.tool_calls
        for call in chunk.choices[0].delta.tool_calls
        if call.function is not None and call.function.arguments
    ]
    assert len(pieces) >= 2
    try:
        opened = json.loads(pieces[0])
    except json.JSONDecodeError:
        opened = None
    assert not isinstance(opened, dict)
    assert "".join(pieces) == '{"code": "pebble-7"}'


def test_tool_call_arguments_join_as_json() -> None:
    text = "<tool_call>\n<function=grove>\n<parameter=count>\n6</parameter>\n</tool_call>"
    gate = StreamText(False)
    events: list[tuple[str, object]] = []
    for index in range(0, len(text), 3):
        events.extend(gate.push(text[index : index + 3]))
    events.extend(gate.finish())
    arguments = "".join(
        payload["arguments"] for kind, payload in events if kind == "tool_args"
    )
    assert arguments == '{"count": "6"}'
    assert events[0] == ("tool_start", {"index": 0, "id": "call_0", "name": "grove"})
    plain = StreamText(False, tools=False)
    pieces: list[tuple[str, object]] = []
    pieces.extend(plain.push(text))
    pieces.extend(plain.finish())
    assert pieces == [("content", text)]


def _span_entry(span: int) -> dict:
    return {
        "dtype": "fp4",
        "data_nbytes": span,
        "scale_nbytes": 0,
        "scale_pad": 0,
        "offset": 0,
        "stored_shape": [1, 32],
    }


def _sample_group(*, layer_span: int = 3000, mtp_span: int = 5000, vision: int = 0):
    tensors = {
        "model.language_model.embed_tokens.weight": _span_entry(8000),
        "lm_head.weight": _span_entry(8000),
        "mtp.fc.weight": _span_entry(mtp_span),
    }
    if vision:
        tensors["model.visual.blocks.0.attn.proj.weight"] = _span_entry(vision)
    for layer in range(64):
        tensors[f"model.language_model.layers.{layer}.mlp.gate_proj.weight"] = _span_entry(layer_span)
        tensors[f"model.language_model.layers.{layer}.mlp.up_proj.weight"] = _span_entry(0)
        tensors[f"model.language_model.layers.{layer}.mlp.down_proj.weight"] = _span_entry(0)
    return group_tensors(tensors)


def test_half_tensor_span_is_two_bytes_per_element() -> None:
    assert tensor_span({"dtype": "half", "stored_shape": [5120], "offset": 0}) == 10240
    assert tensor_span({"dtype": "f16", "stored_shape": [5120], "offset": 0}) == 10240


def test_fit_omits_mtp_weights_when_the_flag_is_off() -> None:
    group = _sample_group()
    full = choose_wire(10**18, 4096, group, 131072)
    off = choose_wire(10**18, 4096, group, 131072, mtp_available=False)
    copies, _stage, total = layout_copies(group, mtp=False, wired=off.wired)
    assert full.mtp is True
    assert off.mtp is False
    assert off.slots == full.slots - 1
    assert off.wired == tuple(range(64))
    assert off.weights == total
    assert full.weights - off.weights == 5000
    assert all(not name.startswith("mtp.") for name, _file, _device, _span in copies)
    assert startup_bytes(off.weights, 4096, slots=off.slots, drafts=False) < startup_bytes(
        full.weights, 4096, slots=full.slots, drafts=True
    )


def test_fit_drops_the_mtp_head_before_a_language_layer() -> None:
    group = _sample_group()
    full = choose_wire(10**18, 4096, group, 131072)
    assert full.mtp is True
    assert full.wired == tuple(range(64))
    assert full.stage == 0
    cost = startup_bytes(full.weights, 4096, slots=full.slots, drafts=True)
    wire = choose_wire(cost - 1, 4096, group, 131072)
    assert wire.positions == 4096
    assert wire.mtp is False
    assert wire.wired == tuple(range(64))
    assert wire.stage == 0


def test_fit_unwires_language_layers_from_the_end() -> None:
    group = _sample_group()
    off = choose_wire(10**18, 4096, group, 131072, extra_unwire=1)
    assert off.mtp is False
    assert off.wired == tuple(range(64))
    cost = startup_bytes(off.weights, 4096, slots=off.slots, drafts=False)
    wire = choose_wire(cost - 1, 4096, group, 131072)
    assert wire.mtp is False
    assert wire.wired == tuple(range(62))
    assert wire.stage == 3000
    assert wire.positions == 4096


def test_fit_covers_a_prompt_on_the_next_2048_boundary() -> None:
    group = _sample_group()
    full = choose_wire(10**18, 79872, group, 131072)
    budget = startup_bytes(full.weights, 79872, slots=full.slots, drafts=True)
    wire = choose_wire(budget, 79131, group, 131072)
    assert wire.positions == 79872
    assert wire.mtp is True


def test_fit_stops_at_the_longest_length_when_the_prompt_does_not_fit() -> None:
    group = _sample_group()
    bare = choose_wire(10**18, 2048, group, 131072, extra_unwire=65)
    assert bare.mtp is False
    assert bare.wired == ()
    cost = startup_bytes(bare.weights, 2048, slots=bare.slots, drafts=False)
    wire = choose_wire(cost, 90_000, group, 131072)
    assert wire.positions == 2048
    assert wire.mtp is False
    assert wire.wired == ()


def test_same_weight_image_keeps_the_resident_weights_when_the_cache_grows() -> None:
    group = _sample_group()
    current = choose_wire(10**18, 2048, group, 131072)
    nxt = choose_wire(10**18, 4096, group, 131072)
    assert nxt.positions == 4096
    assert same_weight_image(current, nxt)
    dropped = choose_wire(10**18, 4096, group, 131072, extra_unwire=1)
    assert same_weight_image(current, dropped) is False


def test_growth_budget_keeps_the_live_length_when_the_host_copy_is_reserved() -> None:
    group = _sample_group()
    current = choose_wire(10**18, 2048, group, 131072)
    held = startup_bytes(current.weights, 2048, slots=current.slots, drafts=True)
    nxt = choose_wire(10**18, 4096, group, 131072)
    nxt_cost = startup_bytes(nxt.weights, 4096, slots=nxt.slots, drafts=True)
    packed = sequence_cache_bytes(2048, current.slots)
    reclaimable = nxt_cost - held
    open_wire = choose_wire(growth_budget(reclaimable, held, 0), 4096, group, 131072)
    assert open_wire.positions == 4096
    assert open_wire.mtp is True
    wire = choose_wire(growth_budget(reclaimable, held, packed), 4096, group, 131072)
    assert wire.positions < 4096 or wire.mtp is False


def test_vision_tensors_stay_out_of_the_device_image() -> None:
    plain = choose_wire(10**18, 2048, _sample_group(), 131072)
    visual = choose_wire(10**18, 2048, _sample_group(vision=10**9), 131072)
    assert plain.weights == visual.weights


def test_install_reads_one_prefix_region_at_a_time(monkeypatch) -> None:
    import gc
    from pathlib import Path

    from favlo.prefix import PrefixHeader, RegionRef
    from qwen38_27b.metal41.prefix import (
        _HISTORY_BYTES,
        _STATE_BYTES,
        CacheAdapter,
        _packed_length,
    )

    count = 4
    slots = 2
    names = ["history", "state"]
    for slot in range(slots):
        names.extend((f"k.{slot}", f"v.{slot}"))
    lengths = {"history": _HISTORY_BYTES, "state": _STATE_BYTES}
    for slot in range(slots):
        lengths[f"k.{slot}"] = _packed_length(count, "key", "fp8_e4m3")
        lengths[f"v.{slot}"] = _packed_length(count, "value", "fp8_e4m3")
    header = PrefixHeader(
        Path("example.bin"),
        "qwen38_27b",
        b"\x00" * 32,
        "fp8_e4m3",
        tuple(range(count)),
        tuple(RegionRef(name, 16384, lengths[name]) for name in names),
        16384,
    )

    class _Blob:
        def __init__(self, name: str) -> None:
            self.name = name

        def __del__(self) -> None:
            released.append(self.name)

    released: list[str] = []
    calls: list[list[str]] = []

    def read_regions(_header: PrefixHeader, asked: list[str]) -> dict[str, _Blob]:
        gc.collect()
        assert len(asked) == 1
        if calls:
            assert released[-1] == calls[-1][0]
        name = asked[0]
        calls.append(list(asked))
        return {name: _Blob(name)}

    monkeypatch.setattr("qwen38_27b.metal41.prefix.read_regions", read_regions)
    monkeypatch.setattr("qwen38_27b.metal41.prefix._unpack", lambda *_args, **_kwargs: None)
    monkeypatch.setattr("qwen38_27b.metal41.prefix._write", lambda *_args, **_kwargs: None)
    runtime = SimpleNamespace(
        kv_slots=slots,
        max_pos=32,
        kv_cache="fp8_e4m3",
        filled=0,
        history=object(),
        state=object(),
        k_cache=[object(), object()],
        v_cache=[object(), object()],
        reset=lambda: None,
    )
    assert CacheAdapter(runtime).install(header)
    gc.collect()
    assert calls == [[name] for name in names]
    assert released == names
    assert runtime.filled == count


def test_image_tokens_use_the_merged_grid() -> None:
    from qwen38_27b.metal41.vision import IMAGE_PAD, expand_image_tokens, language_positions, position_at

    prompt = expand_image_tokens([1, IMAGE_PAD, 2], [4])
    positions, nxt = language_positions(prompt, [(2, 2)])
    assert prompt == [1, IMAGE_PAD, IMAGE_PAD, IMAGE_PAD, IMAGE_PAD, 2]
    rows = [position_at(positions, index) for index in range(len(prompt))]
    assert rows == [
        (0, 0, 0),
        (1, 1, 1),
        (1, 1, 2),
        (1, 2, 1),
        (1, 2, 2),
        (3, 3, 3),
    ]
    assert nxt == 4


def test_a_draft_past_the_image_continues_the_text_id() -> None:
    from qwen38_27b.metal41.speculate import _extend_rope
    from qwen38_27b.metal41.vision import position_at

    class Runtime:
        _rope_ids = ((0, 1, 0, 0), (1, 4, 1, 2), (5, 1, 3, 0))
        _rope_next = 4

    runtime = Runtime()
    _extend_rope(runtime, 6, 2)
    assert position_at(runtime._rope_ids, 6) == (4, 4, 4)
    assert position_at(runtime._rope_ids, 7) == (5, 5, 5)
    assert runtime._rope_next == 4


def test_an_image_is_logged_before_its_bytes_are_read() -> None:
    import base64
    import struct
    import zlib

    from qwen38_27b.metal41.vision import IMAGE_PAD, collect_images, log_prepared

    def png_of(image: np.ndarray) -> bytes:
        height, width, _channels = image.shape
        raw = b"".join(b"\x00" + image[row].tobytes() for row in range(height))

        def chunk(kind: bytes, payload: bytes) -> bytes:
            check = zlib.crc32(kind + payload) & 0xFFFFFFFF
            return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", check)

        return b"".join(
            (
                b"\x89PNG\r\n\x1a\n",
                chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)),
                chunk(b"IDAT", zlib.compress(raw)),
                chunk(b"IEND", b""),
            )
        )

    lines: list[str] = []
    blob = png_of(np.zeros((8, 8, 3), dtype=np.uint8))
    encoded = base64.b64encode(blob).decode()
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}}
            ],
        }
    ]
    found = collect_images(messages, note=lines.append)
    assert lines == ["vision image 1"]
    assert found[0][0] == blob
    patches = np.zeros((16, 8), dtype=np.float32)
    runtime = SimpleNamespace(_status=lines.append)
    log_prepared(runtime, [(patches, (4, 4))])
    assert lines[-1] == "vision image 1 patches 16 grid 4x4 merged 4"

    from qwen38_27b.metal41.tower import bind_request

    cached: list[str] = []
    prompt = [IMAGE_PAD] * 4
    tower = SimpleNamespace(
        _status=cached.append,
        _vision_images=found,
        _vision_prepared=[(patches, (4, 4))],
    )
    bind_request(tower, prompt, 4)
    assert cached == ["vision cached 4"]
    assert tower._vision_rows is None


def test_a_repeated_still_past_the_hit_reuses_its_rows(tmp_path, monkeypatch) -> None:
    import hashlib

    from favlo.vision_cache import cache_path, store_cache
    from qwen38_27b.metal41 import tower
    from qwen38_27b.metal41.tower import bind_request
    from qwen38_27b.metal41.vision import IMAGE_PAD

    blob = b"still"
    rows = np.arange(32, dtype=np.float32).reshape(4, 8)
    notes: list[str] = []
    uploaded: list[np.ndarray] = []

    class Session:
        def upload(self, array: np.ndarray) -> np.ndarray:
            uploaded.append(np.array(array, copy=True))
            return array

    runtime = SimpleNamespace(
        _status=notes.append,
        root="example-model",
        session=Session(),
        _vision_images=[(blob, 1, 2), (blob, 1, 2)],
        _vision_prepared=[
            (np.zeros((16, 8), dtype=np.float32), (4, 4)),
            (np.zeros((16, 8), dtype=np.float32), (4, 4)),
        ],
    )
    monkeypatch.setattr("favlo.vision_cache.cache_dir", lambda _pipeline: tmp_path)
    digest = hashlib.sha256(blob).digest()
    store_cache(
        cache_path("qwen38_27b", "example-model", digest, 1, 2),
        {"embedded": rows, "grid_h": np.int32(4), "grid_w": np.int32(4)},
    )

    def fail(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("tower")

    monkeypatch.setattr(tower, "embed_image", fail)
    bind_request(runtime, [IMAGE_PAD] * 8, 4)
    assert notes == ["vision cached 4", "vision cache 4"]
    assert runtime._vision_map == {4: 0, 5: 1, 6: 2, 7: 3}
    assert uploaded and np.allclose(uploaded[0], rows)


def test_vision_disk_cache_round_trip(tmp_path, monkeypatch) -> None:
    from favlo.vision_cache import load_cache
    from qwen38_27b.metal41 import tower

    monkeypatch.setattr("favlo.vision_cache.cache_dir", lambda _pipeline: tmp_path)
    key = ("example-model", b"\x01\x02", 65536, 16777216)
    rows = np.arange(8, dtype=np.float32).reshape(2, 4)
    tower._store_vision_disk(key, rows, 4, 2)
    loaded = tower._load_vision_disk(key)
    assert loaded is not None
    assert loaded.shape == (2, 4)
    assert np.allclose(loaded, rows)
    body = load_cache(tower._vision_cache_path(key))
    assert body is not None
    assert int(body["grid_h"]) == 4
    assert int(body["grid_w"]) == 2
    from qwen38_27b.metal41 import vision
    from qwen38_27b.portable.chat import Pipeline

    assert callable(vision.embed_image)
    assert Pipeline().has_vision() is True


def test_png_round_trip_and_square_grid() -> None:
    import struct
    import zlib

    from favlo.still import decode_still
    from qwen38_27b.metal41.vision import merged_grid, prepare_image

    def _paeth(left: int, up: int, upper_left: int) -> int:
        estimate = left + up - upper_left
        nearest = min((abs(estimate - left), left), (abs(estimate - up), up), (abs(estimate - upper_left), upper_left))
        return nearest[1]

    def png_of(image: np.ndarray) -> bytes:
        height, width, _channels = image.shape
        raw = b"".join(b"\x00" + image[row].tobytes() for row in range(height))

        def chunk(kind: bytes, payload: bytes) -> bytes:
            check = zlib.crc32(kind + payload) & 0xFFFFFFFF
            return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", check)

        return b"".join(
            (
                b"\x89PNG\r\n\x1a\n",
                chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)),
                chunk(b"IDAT", zlib.compress(raw)),
                chunk(b"IEND", b""),
            )
        )

    small = np.zeros((8, 8, 3), dtype=np.uint8)
    small[:, :, 0] = 255
    assert decode_still(png_of(small)).shape == (8, 8, 3)

    def png_filtered(image: np.ndarray) -> bytes:
        height, width, channels = image.shape
        raw = image.reshape(height, width * channels)
        previous = np.zeros(width * channels, dtype=np.uint8)
        rows = bytearray()
        for row_index, source in enumerate(raw):
            kind = row_index % 5
            stored = source.astype(np.int16).copy()
            for index, value in enumerate(source.tolist()):
                left = int(source[index - channels]) if index >= channels else 0
                up = int(previous[index])
                upper_left = int(previous[index - channels]) if index >= channels else 0
                if kind == 1:
                    stored[index] = value - left
                elif kind == 2:
                    stored[index] = value - up
                elif kind == 3:
                    stored[index] = value - ((left + up) // 2)
                elif kind == 4:
                    stored[index] = value - _paeth(left, up, upper_left)
            rows.append(kind)
            rows.extend(np.asarray(stored, dtype=np.uint8).tobytes())
            previous = source
        color = 2 if channels == 3 else 6

        def chunk(kind: bytes, payload: bytes) -> bytes:
            check = zlib.crc32(kind + payload) & 0xFFFFFFFF
            return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", check)

        return b"".join(
            (
                b"\x89PNG\r\n\x1a\n",
                chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, color, 0, 0, 0)),
                chunk(b"IDAT", zlib.compress(bytes(rows))),
                chunk(b"IEND", b""),
            )
        )

    portrait = np.arange(6 * 5 * 3, dtype=np.uint8).reshape(6, 5, 3)
    assert np.array_equal(decode_still(png_filtered(portrait)), portrait)
    rgba = np.arange(6 * 5 * 4, dtype=np.uint8).reshape(6, 5, 4)
    assert np.array_equal(decode_still(png_filtered(rgba)), rgba)
    square = np.zeros((512, 512, 3), dtype=np.uint8)
    patches, grid = prepare_image(decode_still(png_of(square)))
    assert grid == (32, 32)
    assert merged_grid(grid) == (16, 16)
    assert patches.shape == (32 * 32, 3 * 2 * 16 * 16)


def test_chat_image_accepts_a_data_url_and_the_processor_budget() -> None:
    import base64
    import struct
    import zlib

    from AppKit import NSBitmapImageRep, NSColor, NSGIFFileType, NSJPEGFileType

    from favlo.still import decode_still
    from qwen38_27b.metal41.vision import (
        MAX_PIXELS,
        MIN_PIXELS,
        _image_bytes,
        _pixel_bounds,
        _smart_size,
    )

    assert _smart_size(256, 256) == (256, 256)
    assert _smart_size(512, 512) == (512, 512)
    assert _smart_size(32, 32) == (256, 256)
    assert _smart_size(8192, 8192) == (4096, 4096)
    assert _smart_size(1024, 1024, max_pixels=MIN_PIXELS) == (256, 256)
    with pytest.raises(RuntimeError, match="aspect"):
        _smart_size(1, 401)

    def png_of(image: np.ndarray) -> bytes:
        height, width, _channels = image.shape
        raw = b"".join(b"\x00" + image[row].tobytes() for row in range(height))

        def chunk(kind: bytes, payload: bytes) -> bytes:
            check = zlib.crc32(kind + payload) & 0xFFFFFFFF
            return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", check)

        return b"".join(
            (
                b"\x89PNG\r\n\x1a\n",
                chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)),
                chunk(b"IDAT", zlib.compress(raw)),
                chunk(b"IEND", b""),
            )
        )

    alloc = NSBitmapImageRep.alloc()
    name = (
        "initWithBitmapDataPlanes_pixelsWide_pixelsHigh_bitsPerSample_"
        "samplesPerPixel_hasAlpha_isPlanar_colorSpaceName_bytesPerRow_bitsPerPixel_"
    )
    rep = getattr(alloc, name)(
        None, 8, 8, 8, 3, False, False, "NSCalibratedRGBColorSpace", 24, 24
    )
    color = NSColor.colorWithCalibratedRed_green_blue_alpha_(1, 0, 0, 1)
    for y in range(8):
        for x in range(8):
            rep.setColor_atX_y_(color, x, y)

    def bitmap(kind: int) -> bytes:
        data = rep.representationUsingType_properties_(kind, None)
        assert data is not None
        return bytes(data)

    jpeg = bitmap(NSJPEGFileType)
    encoded = base64.b64encode(jpeg).decode()
    part = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + encoded}}
    decoded = decode_still(_image_bytes(part))
    assert decoded.shape == (8, 8, 3)
    assert int(decoded[:, :, 0].min()) > 200
    assert int(decoded[:, :, 1].max()) < 30
    assert decode_still(bitmap(NSGIFFileType)).shape[2] == 3
    blank = base64.b64encode(png_of(np.zeros((8, 8, 3), dtype=np.uint8))).decode()
    raw = {"type": "image_url", "image_url": {"url": blank}}
    assert decode_still(_image_bytes(raw)).shape == (8, 8, 3)
    low = {"type": "image_url", "image_url": {"url": "x", "detail": "low"}}
    assert _pixel_bounds(low) == (MIN_PIXELS, MIN_PIXELS)
    high = {"type": "image_url", "image_url": {"url": "x", "detail": "high"}}
    assert _pixel_bounds(high)[1] == MAX_PIXELS
    sized = {"type": "image", "min_pixels": 65536, "max_pixels": 262144}
    assert _pixel_bounds(sized) == (65536, 262144)
    with pytest.raises(RuntimeError, match="public address"):
        _image_bytes({"image_url": {"url": "http://127.0.0.1/still.png"}})
    with pytest.raises(RuntimeError, match="http or https"):
        _image_bytes({"image_url": {"url": "file:///still.png"}})
    with pytest.raises(RuntimeError, match="outside"):
        _pixel_bounds({"image_url": {"url": "x"}, "max_pixels": MAX_PIXELS + 1})


def test_shader_dispatches_match_the_host_formulas() -> None:
    report = run_checks()
    failed = [name for name, ok, _detail in report["rows"] if not ok]
    assert report["ok"], failed


def test_delete_removes_the_record_the_checkout_and_the_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    from favlo.prefix import checkpoint_digest
    from favlo.registry import register_quantized
    from qwen38_27b.metal41.commands import main

    def models_dir(root: Path | None = None) -> Path:
        del root
        return tmp_path / "models"

    prefix_root = tmp_path / "prefix"
    monkeypatch.setattr("qwen38_27b.metal41.commands.models_dir", models_dir)
    monkeypatch.setattr("favlo.registry.models_dir", models_dir)
    monkeypatch.setattr("qwen38_27b.metal41.commands.default_prefix_dir", lambda: prefix_root)
    packed = tmp_path / "models" / "Qwen3.8-27B-fp4"
    packed.mkdir(parents=True)
    (packed / "manifest.json").write_text(json.dumps({"complete": True}) + "\n")
    mixed = tmp_path / "models" / "Qwen3.8-27B-fp8-e20"
    mixed.mkdir()
    (mixed / "manifest.json").write_text(json.dumps({"complete": True, "mixed": True}) + "\n")
    checkout = tmp_path / "models" / "Qwen3.8-27B-bf16"
    checkout.mkdir()
    (checkout / "config.json").write_text("{}\n")
    kept = tmp_path / "models" / "kept-model"
    kept.mkdir()
    (kept / "manifest.json").write_text(json.dumps({"complete": True, "kept": True}) + "\n")
    outside = tmp_path / "outside-bf16"
    outside.mkdir()
    other = tmp_path / "models" / "other-model"
    other.mkdir()
    (other / "manifest.json").write_text("{}\n")
    register_quantized(
        "Qwen3.8-27B-fp4",
        source=checkout,
        alias="qwen38_27b",
        directory=packed,
        pipeline="qwen38_27b",
        runtime="metal41",
    )
    register_quantized(
        "Qwen3.8-27B-fp8-e20",
        source=checkout,
        alias=None,
        directory=mixed,
        pipeline="qwen38_27b",
        runtime="metal41",
    )
    register_quantized(
        "kept-model",
        source=outside,
        alias=None,
        directory=kept,
        pipeline="qwen38_27b",
        runtime="metal41",
    )
    register_quantized(
        "other-model",
        source=outside,
        alias=None,
        directory=other,
        pipeline="qwen36_35b_a3b",
        runtime="metal41",
    )
    digest = checkpoint_digest(packed).hex()
    partition = prefix_root / "qwen38_27b" / digest
    partition.mkdir(parents=True)
    (partition / "cache.bin").write_bytes(b"x")
    assert main(["delete", "other-model"]) == 1
    assert other.is_dir()
    assert main(["delete", "qwen38_27b:instruct"]) == 0
    assert not packed.exists()
    assert checkout.is_dir()
    assert not partition.exists()
    assert mixed.is_dir()
    assert main(["delete", "Qwen3.8-27B-fp8-e20"]) == 0
    assert not mixed.exists()
    assert not checkout.exists()
    assert outside.is_dir()
    assert kept.is_dir()
    registry = json.loads((tmp_path / "models" / "registry.json").read_text())
    assert "Qwen3.8-27B-fp4" not in registry["models"]
    assert "Qwen3.8-27B-fp8-e20" not in registry["models"]
    assert "kept-model" in registry["models"]
    assert "other-model" in registry["models"]
    assert main(["delete", "kept-model"]) == 0
    assert not kept.exists()
    assert outside.is_dir()
    assert other.is_dir()


def test_draft_window_stops_before_feeding_a_stop_token() -> None:
    from qwen38_27b.metal41.speculate import draft_window

    feeds, expected = draft_window(9, [5, 6, 7], set(), 3)
    assert feeds == [9, 5, 6]
    assert expected == [5, 6, 7]
    feeds, expected = draft_window(9, [5, 99, 7], {99}, 3)
    assert feeds == [9, 5]
    assert expected == [5, 99]
    feeds, expected = draft_window(9, [5, 6, 7], set(), 1)
    assert feeds == [9]
    assert expected == [5]
    feeds, expected = draft_window(9, [], set(), 3)
    assert feeds == [9]
    assert expected == []


def test_mtp_flag_defaults_off(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from qwen38_27b.portable.chat import _mtp_depth, _mtp_flag

    assert _mtp_flag({}) is False
    assert _mtp_flag({"mtp": False}) is False
    assert _mtp_flag({"mtp": True}) is True
    monkeypatch.setattr("favlo.registry.model_mtp", lambda folder, root=None: (True, 4))
    row = SimpleNamespace(folder="example-model")
    assert _mtp_flag({}, row) is True
    assert _mtp_depth({}, row) == 4
    assert _mtp_flag({"mtp": False}, row) is False
    assert _mtp_depth({"mtp_depth": 2}, row) == 2
    with pytest.raises(RuntimeError):
        _mtp_flag({"mtp": "yes"})
    assert _mtp_depth({}) == 3
    assert _mtp_depth({"mtp_depth": 4}) == 4
    with pytest.raises(RuntimeError):
        _mtp_depth({"mtp_depth": 0})
    with pytest.raises(RuntimeError):
        _mtp_depth({"mtp_depth": True})


def test_repack_mtp_replaces_fp4_bytes(tmp_path: Path) -> None:
    import json

    from qwen38_27b.metal41.budget import tensor_span
    from qwen38_27b.metal41.convert import _fp4_entry, repack_mtp_half

    weight = np.linspace(-1.0, 1.0, 64 * 256, dtype=np.float32).reshape(64, 256)
    blob, body = _fp4_entry(weight)
    neighbor = np.arange(8, dtype=np.float16).tobytes()
    record = tmp_path / "record"
    source = tmp_path / "bf16"
    record.mkdir()
    source.mkdir()
    resident = record / "resident.bin"
    with resident.open("wb") as handle:
        handle.write(neighbor)
        pad = (128 - (len(neighbor) % 128)) % 128
        handle.write(b"\x00" * pad)
        offset = handle.tell()
        handle.write(blob)
    manifest = {
        "complete": True,
        "tensors": {
            "model.norm.weight": {
                "dtype": "half",
                "shape": [8],
                "stored_shape": [8],
                "file": "resident.bin",
                "offset": 0,
            },
            "mtp.fc.weight": {**body, "file": "resident.bin", "offset": offset},
        },
    }
    (record / "manifest.json").write_text(json.dumps(manifest))
    raw = (np.ascontiguousarray(weight).view(np.uint32) >> np.uint32(16)).astype(np.uint16).tobytes()
    header = {
        "mtp.fc.weight": {"dtype": "BF16", "shape": [64, 256], "data_offsets": [0, len(raw)]}
    }
    encoded = json.dumps(header).encode()
    with (source / "model.safetensors").open("wb") as handle:
        handle.write(len(encoded).to_bytes(8, "little"))
        handle.write(encoded)
        handle.write(raw)
    (source / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"mtp.fc.weight": "model.safetensors"}})
    )
    repack_mtp_half(record, source)
    packed = json.loads((record / "manifest.json").read_text())
    assert packed["mtp_weight"] == "half"
    assert packed["tensors"]["mtp.fc.weight"]["dtype"] == "half"
    assert packed["tensors"]["mtp.fc.weight"]["file"] == "mtp.bin"
    assert packed["tensors"]["mtp.fc.weight"]["stored_shape"] == [64, 256]
    assert packed["tensors"]["model.norm.weight"]["dtype"] == "half"
    rewritten = (record / "resident.bin").read_bytes()
    norm = packed["tensors"]["model.norm.weight"]
    start = int(norm["offset"])
    assert rewritten[start : start + tensor_span(norm)] == neighbor
    assert packed["tensors"]["mtp.fc.weight"]["offset"] == 0
    assert "layout" not in packed
    assert blob not in rewritten
    mtp = packed["tensors"]["mtp.fc.weight"]
    assert tensor_span(mtp) == 64 * 256 * 2
    assert (record / "mtp.bin").read_bytes()[: tensor_span(mtp)]
    assert not (record / "resident.bin.bak").exists()
    repack_mtp_half(record, source)
    again = json.loads((record / "manifest.json").read_text())
    assert again["tensors"]["mtp.fc.weight"]["offset"] == packed["tensors"]["mtp.fc.weight"]["offset"]


def test_layout_version_is_two_or_scatter() -> None:
    from qwen38_27b.metal41.budget import LAYOUT_PREFIX, LAYOUT_SCATTER, layout_version

    assert layout_version({}) == LAYOUT_SCATTER
    assert layout_version({"layout": 1}) == LAYOUT_SCATTER
    assert layout_version({"layout": True}) == LAYOUT_SCATTER
    assert layout_version({"layout": 2.0}) == LAYOUT_SCATTER
    assert layout_version({"layout": 3}) == LAYOUT_SCATTER
    assert layout_version(None) == LAYOUT_SCATTER
    assert layout_version({"layout": LAYOUT_PREFIX}) == LAYOUT_PREFIX


def test_planned_span_matches_the_packed_blob() -> None:
    from qwen38_27b.metal41.convert import _pack_array, _planned_span

    cases = [
        ("model.norm.weight", np.arange(4, dtype=np.float32), False),
        ("mtp.fc.weight", np.linspace(-1.0, 1.0, 64 * 64, dtype=np.float32).reshape(64, 64), False),
        ("model.layers.0.mlp.gate_proj.weight", np.ones((1, 32), dtype=np.float32), False),
        ("model.layers.0.mlp.gate_proj.weight", np.ones((1, 32), dtype=np.float32), True),
        ("model.layers.0.linear_attn.conv1d.weight", np.ones((2, 3, 4), dtype=np.float32), False),
        ("model.visual.blocks.0.attn.proj.weight", np.ones((1, 32), dtype=np.float32), False),
        ("model.visual.blocks.0.norm1.bias", np.ones(4, dtype=np.float32), False),
    ]
    for name, array, fp8 in cases:
        chosen = {0} if fp8 else set()
        blob, body = _pack_array(name, array, chosen)
        assert len(blob) == _planned_span(name, list(array.shape), fp8=fp8)
        assert len(blob) == tensor_span({**body, "offset": 0})
        if name.endswith("attn.proj.weight") or name == "mtp.fc.weight":
            assert body["dtype"] == "fp8"
        if name.endswith("norm1.bias"):
            assert body["dtype"] == "half"


def _bf16_checkout(root: Path, arrays: dict[str, np.ndarray], *, layers: int = 1) -> None:
    import json

    root.mkdir(parents=True, exist_ok=True)
    header: dict[str, dict] = {}
    blobs: list[bytes] = []
    cursor = 0
    for name, array in arrays.items():
        flat = np.ascontiguousarray(array, dtype=np.float32).view(np.uint32)
        raw = (flat >> np.uint32(16)).astype(np.uint16).tobytes()
        header[name] = {
            "dtype": "BF16",
            "shape": list(array.shape),
            "data_offsets": [cursor, cursor + len(raw)],
        }
        blobs.append(raw)
        cursor += len(raw)
    encoded = json.dumps(header).encode()
    (root / "model.safetensors").write_bytes(len(encoded).to_bytes(8, "little") + encoded + b"".join(blobs))
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {name: "model.safetensors" for name in arrays}})
    )
    (root / "config.json").write_text(
        json.dumps(
            {
                "text_config": {
                    "num_hidden_layers": layers,
                    "hidden_size": 32,
                    "vocab_size": 32,
                    "layer_types": ["full_attention"],
                }
            }
        )
    )


def test_quantize_writes_layout_two_without_inter_tensor_gaps(tmp_path: Path) -> None:
    import json

    from qwen38_27b.metal41.budget import resident_names
    from qwen38_27b.metal41.convert import quantize

    arrays = {
        "model.visual.proj.bias": np.arange(2, dtype=np.float32),
        "model.layers.0.mlp.down_proj.weight": np.ones((1, 32), dtype=np.float32),
        "model.layers.0.mlp.up_proj.weight": np.full((1, 32), 2.0, dtype=np.float32),
        "model.layers.0.mlp.gate_proj.weight": np.full((1, 32), 3.0, dtype=np.float32),
        "mtp.fc.weight": np.linspace(-1.0, 1.0, 64 * 64, dtype=np.float32).reshape(64, 64),
        "model.language_model.norm.weight": np.arange(4, dtype=np.float32) + 10,
        "model.embed_tokens.bias": np.arange(4, dtype=np.float32),
    }
    source = tmp_path / "bf16"
    output = tmp_path / "packed"
    _bf16_checkout(source, arrays)
    quantize(source, output)
    packed = json.loads((output / "manifest.json").read_text())
    assert packed["layout"] == 2
    tensors = packed["tensors"]
    order = resident_names(tensors, 1)
    assert order == [
        "model.embed_tokens.bias",
        "model.language_model.norm.weight",
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.0.mlp.up_proj.weight",
        "model.layers.0.mlp.down_proj.weight",
    ]
    raw = (output / "resident.bin").read_bytes()
    cursor = 0
    for name in order:
        entry = tensors[name]
        span = tensor_span(entry)
        assert entry["offset"] == cursor
        assert len(raw[cursor : cursor + span]) == span
        cursor += span
    assert len(raw) == cursor
    assert tensors["model.language_model.norm.weight"]["offset"] == 8
    gate = tensors["model.layers.0.mlp.gate_proj.weight"]
    assert gate["dtype"] == "fp4"
    assert tensor_span(gate) == gate["data_nbytes"] + gate["scale_pad"] + gate["scale_nbytes"]
    group = group_tensors(tensors, layers=1)
    copies, stage_base, total = layout_copies(group, mtp=False, wired=(0,))
    assert total == stage_base
    assert all(file_offset == device for _name, file_offset, device, _span in copies)
    mtp = tensors["mtp.fc.weight"]
    assert mtp["file"] == "mtp.bin"
    assert mtp["dtype"] == "fp8"
    assert mtp["offset"] == 0
    assert packed["mtp_weight"] == "fp8"
    with_mtp, _stage, mtp_total = layout_copies(group, mtp=True, wired=(0,))
    assert mtp_total == total + tensor_span(mtp)
    assert with_mtp[2][0] == "mtp.fc.weight"
    assert with_mtp[2][1] == 0
    mtp_raw = (output / "mtp.bin").read_bytes()
    assert len(mtp_raw) == tensor_span(mtp)
    vision = tensors["model.visual.proj.bias"]
    assert vision["file"] == "vision.bin"
    assert vision["offset"] == 0
    assert (output / "vision.bin").read_bytes()[: tensor_span(vision)]
    progress = json.loads((output / "quantize_progress.json").read_text())
    assert progress["layout"] == 2
    vision_raw = (output / "vision.bin").read_bytes()
    (output / "manifest.json").unlink()
    quantize(source, output)
    assert (output / "resident.bin").read_bytes() == raw
    assert (output / "vision.bin").read_bytes() == vision_raw
    assert (output / "mtp.bin").read_bytes() == mtp_raw
    again = json.loads((output / "manifest.json").read_text())
    assert again["layout"] == 2
    assert again["tensors"]["model.embed_tokens.bias"]["offset"] == 0


def test_layout_two_rewrites_a_tensor_whose_bytes_do_not_match(tmp_path: Path) -> None:
    import json

    from qwen38_27b.metal41.convert import quantize

    arrays = {
        "model.visual.proj.bias": np.arange(2, dtype=np.float32),
        "model.layers.0.mlp.down_proj.weight": np.ones((1, 32), dtype=np.float32),
        "model.layers.0.mlp.up_proj.weight": np.full((1, 32), 2.0, dtype=np.float32),
        "model.layers.0.mlp.gate_proj.weight": np.full((1, 32), 3.0, dtype=np.float32),
        "mtp.fc.weight": np.linspace(-1.0, 1.0, 64 * 64, dtype=np.float32).reshape(64, 64),
        "model.language_model.norm.weight": np.arange(4, dtype=np.float32) + 10,
        "model.embed_tokens.bias": np.arange(4, dtype=np.float32),
    }
    source = tmp_path / "bf16"
    output = tmp_path / "packed"
    _bf16_checkout(source, arrays)
    quantize(source, output)
    good = (output / "resident.bin").read_bytes()
    progress = json.loads((output / "quantize_progress.json").read_text())
    entry = progress["tensors"]["model.language_model.norm.weight"]
    offset = int(entry["offset"])
    torn = bytearray(good)
    torn[offset] ^= 0xFF
    (output / "resident.bin").write_bytes(torn)
    (output / "manifest.json").unlink()
    quantize(source, output)
    assert (output / "resident.bin").read_bytes() == good
    progress = json.loads((output / "quantize_progress.json").read_text())
    del progress["tensors"]["model.language_model.norm.weight"]["sha256"]
    (output / "quantize_progress.json").write_text(json.dumps(progress))
    (output / "resident.bin").write_bytes(torn)
    (output / "manifest.json").unlink()
    quantize(source, output)
    assert (output / "resident.bin").read_bytes() == good


def test_finished_manifest_without_layout_is_not_rewritten(tmp_path: Path) -> None:
    import json

    from qwen38_27b.metal41.convert import quantize

    source = tmp_path / "bf16"
    source.mkdir()
    (source / "config.json").write_text(
        json.dumps(
            {
                "text_config": {
                    "num_hidden_layers": 1,
                    "hidden_size": 32,
                    "vocab_size": 32,
                    "layer_types": ["full_attention"],
                }
            }
        )
    )
    output = tmp_path / "packed"
    output.mkdir()
    sentinel = b"installed-resident"
    (output / "resident.bin").write_bytes(sentinel)
    (output / "manifest.json").write_text(json.dumps({"complete": True, "tensors": {}}))
    quantize(source, output)
    assert (output / "resident.bin").read_bytes() == sentinel
    assert "layout" not in json.loads((output / "manifest.json").read_text())


def test_old_progress_resumes_the_scatter_writer(tmp_path: Path) -> None:
    import json

    from qwen38_27b.metal41.convert import quantize

    names = [
        "model.embed_tokens.bias",
        "model.language_model.norm.weight",
        "mtp.fc.weight",
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.0.mlp.up_proj.weight",
        "model.layers.0.mlp.down_proj.weight",
        "model.visual.proj.bias",
    ]
    source = tmp_path / "bf16"
    source.mkdir()
    header = {name: {"dtype": "BF16", "shape": [4], "data_offsets": [0, 0]} for name in names}
    encoded = json.dumps(header).encode()
    (source / "model.safetensors").write_bytes(len(encoded).to_bytes(8, "little") + encoded)
    (source / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {name: "model.safetensors" for name in names}})
    )
    (source / "config.json").write_text(
        json.dumps(
            {
                "text_config": {
                    "num_hidden_layers": 1,
                    "hidden_size": 32,
                    "vocab_size": 32,
                    "layer_types": ["full_attention"],
                }
            }
        )
    )
    done = {}
    for index, name in enumerate(names):
        if "mlp." in name:
            done[name] = {
                "dtype": "fp4",
                "shape": [1, 32],
                "stored_shape": [64, 256],
                "data_nbytes": 4,
                "scale_pad": 0,
                "scale_nbytes": 0,
                "file": "resident.bin",
                "offset": index * 128,
            }
        elif name.startswith("model.visual."):
            done[name] = {
                "dtype": "half",
                "shape": [4],
                "stored_shape": [4],
                "file": "vision.bin",
                "offset": 0,
            }
        elif name.startswith("mtp."):
            done[name] = {
                "dtype": "fp8",
                "shape": [64, 64],
                "stored_shape": [64, 256],
                "data_nbytes": 4,
                "scale_pad": 0,
                "scale_nbytes": 0,
                "file": "mtp.bin",
                "offset": 0,
            }
        else:
            done[name] = {
                "dtype": "half",
                "shape": [4],
                "stored_shape": [4],
                "file": "resident.bin",
                "offset": index * 128,
            }
    output = tmp_path / "packed"
    output.mkdir()
    sentinel = b"scatter-resident"
    (output / "resident.bin").write_bytes(sentinel)
    (output / "quantize_progress.json").write_text(json.dumps({"tensors": done}))
    quantize(source, output)
    assert (output / "resident.bin").read_bytes() == sentinel
    packed = json.loads((output / "manifest.json").read_text())
    assert "layout" not in packed
    assert packed["tensors"]["model.embed_tokens.bias"]["offset"] == 0
    assert packed["tensors"]["model.language_model.norm.weight"]["offset"] == 128
    assert packed["tensors"]["model.visual.proj.bias"]["file"] == "vision.bin"
    assert packed["tensors"]["model.visual.proj.bias"]["offset"] == 0


def test_repack_layout_two_keeps_dense_order(tmp_path: Path) -> None:
    import json

    from qwen38_27b.metal41.budget import resident_names
    from qwen38_27b.metal41.convert import _fp4_entry, repack_mtp_half

    weight = np.linspace(-1.0, 1.0, 64 * 64, dtype=np.float32).reshape(64, 64)
    blob, body = _fp4_entry(weight)
    pieces = [
        ("model.layers.0.mlp.down_proj.weight", b"DDDD"),
        ("model.layers.0.mlp.up_proj.weight", b"UUUU"),
        ("model.layers.0.mlp.gate_proj.weight", b"GGGG"),
        ("zzz.weight", b"ZZZZZZZZ"),
        ("aaa.bias", b"AAAAAAAA"),
    ]
    raw = bytearray(blob)
    tensors = {"mtp.fc.weight": {**body, "file": "resident.bin", "offset": 0}}
    for name, payload in pieces:
        tensors[name] = {
            "dtype": "half",
            "shape": [len(payload) // 2],
            "stored_shape": [len(payload) // 2],
            "file": "resident.bin",
            "offset": len(raw),
        }
        raw += payload
    record = tmp_path / "record"
    source = tmp_path / "bf16"
    record.mkdir()
    source.mkdir()
    tensors["model.visual.proj.bias"] = {
        "dtype": "half",
        "shape": [4],
        "stored_shape": [4],
        "file": "vision.bin",
        "offset": 0,
    }
    (record / "vision.bin").write_bytes(b"VVVVVVVV")
    (record / "resident.bin").write_bytes(raw)
    (record / "manifest.json").write_text(
        json.dumps({"complete": True, "layout": 2, "layers": 1, "tensors": tensors})
    )
    coded = (np.ascontiguousarray(weight).view(np.uint32) >> np.uint32(16)).astype(np.uint16).tobytes()
    header = {"mtp.fc.weight": {"dtype": "BF16", "shape": [64, 64], "data_offsets": [0, len(coded)]}}
    encoded = json.dumps(header).encode()
    with (source / "model.safetensors").open("wb") as handle:
        handle.write(len(encoded).to_bytes(8, "little"))
        handle.write(encoded)
        handle.write(coded)
    (source / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"mtp.fc.weight": "model.safetensors"}})
    )
    repack_mtp_half(record, source)
    packed = json.loads((record / "manifest.json").read_text())
    assert packed["layout"] == 2
    assert packed["tensors"]["mtp.fc.weight"]["dtype"] == "half"
    assert packed["tensors"]["mtp.fc.weight"]["file"] == "mtp.bin"
    assert packed["tensors"]["mtp.fc.weight"]["offset"] == 0
    order = resident_names(packed["tensors"], 1)
    assert order[0] == "aaa.bias"
    assert order[1] == "zzz.weight"
    assert "mtp.fc.weight" not in order
    rewritten = (record / "resident.bin").read_bytes()
    assert rewritten.startswith(b"AAAAAAAAZZZZZZZZ")
    assert blob not in rewritten
    cursor = 0
    for name in order:
        entry = packed["tensors"][name]
        assert entry["offset"] == cursor
        cursor += tensor_span(entry)
    assert len(rewritten) == cursor
    assert (record / "mtp.bin").stat().st_size == 64 * 64 * 2
    gate = packed["tensors"]["model.layers.0.mlp.gate_proj.weight"]
    up = packed["tensors"]["model.layers.0.mlp.up_proj.weight"]
    down = packed["tensors"]["model.layers.0.mlp.down_proj.weight"]
    assert gate["offset"] < up["offset"] < down["offset"]
    assert rewritten[gate["offset"] : gate["offset"] + 4] == b"GGGG"
    assert rewritten.endswith(b"DDDD")
    assert (record / "vision.bin").read_bytes() == b"VVVVVVVV"
    assert packed["tensors"]["model.visual.proj.bias"]["file"] == "vision.bin"


class _Trace:
    def __init__(self, handle) -> None:
        self._handle = handle
        self.seeks: list[int] = []
        self.reads: list[tuple[int, int]] = []

    def fileno(self) -> int:
        return self._handle.fileno()

    def seek(self, offset: int, whence: int = 0) -> int:
        self.seeks.append(offset)
        return self._handle.seek(offset, whence)

    def read(self, n: int = -1) -> bytes:
        pos = self._handle.tell()
        data = self._handle.read(n)
        self.reads.append((pos, len(data)))
        return data


class _Contents:
    def __init__(self, raw: bytearray) -> None:
        self.raw = raw

    def as_buffer(self, _nbytes: int) -> bytearray:
        return self.raw


class _Buffer:
    def __init__(self, nbytes: int) -> None:
        self.raw = bytearray(nbytes)

    def contents(self) -> _Contents:
        return _Contents(self.raw)


class _Session:
    def __init__(self) -> None:
        self.made: list[_Buffer] = []

    def allocate(self, nbytes: int) -> _Buffer:
        buf = _Buffer(nbytes)
        self.made.append(buf)
        return buf


def _half_file(parts: list[tuple[str, bytes]]) -> tuple[dict[str, dict], bytes]:
    tensors: dict[str, dict] = {}
    blob = bytearray()
    for name, payload in parts:
        tensors[name] = {
            "dtype": "half",
            "shape": [len(payload) // 2],
            "stored_shape": [len(payload) // 2],
            "file": "resident.bin",
            "offset": len(blob),
        }
        blob += payload
    return tensors, bytes(blob)


def test_layout_two_reads_the_wired_prefix(tmp_path: Path, monkeypatch) -> None:
    from qwen38_27b.metal41.budget import LAYOUT_PREFIX, Wire
    from qwen38_27b.metal41.resident import DeviceImage

    parts = [
        ("model.norm.weight", b"TEXTTEXT"),
        ("model.layers.0.mlp.gate_proj.weight", b"GATE"),
        ("model.layers.0.mlp.up_proj.weight", b"UPUP"),
        ("model.layers.0.mlp.down_proj.weight", b"DOWN"),
        ("model.layers.1.mlp.gate_proj.weight", b"gggg"),
        ("model.layers.1.mlp.up_proj.weight", b"uuuu"),
        ("model.layers.1.mlp.down_proj.weight", b"dddd"),
    ]
    tensors, raw = _half_file(parts)
    path = tmp_path / "resident.bin"
    path.write_bytes(raw)
    monkeypatch.setattr("qwen38_27b.metal41.resident._CHUNK", 10)

    def scatter(*_args, **_kwargs) -> None:
        raise AssertionError("scatter fill")

    def copied(*_args, **_kwargs) -> None:
        raise AssertionError("mmap copy")

    monkeypatch.setattr("qwen38_27b.metal41.resident._fill", scatter)
    monkeypatch.setattr("qwen38_27b.metal41.resident._copy", copied)
    group = group_tensors(tensors, layers=2)
    handle = path.open("rb")
    trace = _Trace(handle)
    session = _Session()
    try:
        image = DeviceImage(
            session,
            trace,
            group,
            Wire(2048, False, (0,), 12, 0, 16),
            None,
            layout=LAYOUT_PREFIX,
        )
        assert trace.seeks == [0]
        assert trace.reads == [(0, 10), (10, 10)]
        assert bytes(image.buffer.raw[:20]) == b"TEXTTEXTGATEUPUPDOWN"
        assert bytes(image.buffer.raw[20:32]) == b"\x00" * 12
        image.load_layer(1)
        assert trace.seeks[-1:] == [20]
        assert trace.reads[-2:] == [(20, 10), (30, 2)]
        assert bytes(image.buffer.raw[20:32]) == b"gggguuuudddd"
        image.close()
    finally:
        handle.close()


def test_layout_two_reads_mtp_from_its_own_file(tmp_path: Path, monkeypatch) -> None:
    from qwen38_27b.metal41.budget import LAYOUT_PREFIX, Wire
    from qwen38_27b.metal41.resident import DeviceImage

    parts = [
        ("model.norm.weight", b"TEXTTEXT"),
        ("model.layers.0.mlp.gate_proj.weight", b"GATE"),
        ("model.layers.0.mlp.up_proj.weight", b"UPUP"),
        ("model.layers.0.mlp.down_proj.weight", b"DOWN"),
    ]
    tensors, raw = _half_file(parts)
    tensors["mtp.fc.weight"] = {
        "dtype": "half",
        "shape": [6],
        "stored_shape": [6],
        "file": "mtp.bin",
        "offset": 0,
    }
    path = tmp_path / "resident.bin"
    path.write_bytes(raw)
    mtp_path = tmp_path / "mtp.bin"
    mtp_path.write_bytes(b"MTPMTPMTPMTP")

    def scatter(*_args, **_kwargs) -> None:
        raise AssertionError("scatter fill")

    monkeypatch.setattr("qwen38_27b.metal41.resident._CHUNK", 10)
    monkeypatch.setattr("qwen38_27b.metal41.resident._fill", scatter)
    group = group_tensors(tensors, layers=1)
    handle = path.open("rb")
    mtp_handle = mtp_path.open("rb")
    trace = _Trace(handle)
    mtp_trace = _Trace(mtp_handle)
    try:
        image = DeviceImage(
            _Session(),
            trace,
            group,
            Wire(2048, True, (0,), 0, 0, 17),
            None,
            layout=LAYOUT_PREFIX,
            mtp=mtp_trace,
        )
        assert trace.seeks == [0, 8]
        assert trace.reads == [(0, 8), (8, 10), (18, 2)]
        assert mtp_trace.seeks == [0]
        assert mtp_trace.reads == [(0, 10), (10, 2)]
        assert bytes(image.buffer.raw[:32]) == b"TEXTTEXTMTPMTPMTPMTPGATEUPUPDOWN"
        image.close()
    finally:
        handle.close()
        mtp_handle.close()


def test_old_manifest_still_scatter_fills(tmp_path: Path, monkeypatch) -> None:
    from qwen38_27b.metal41.budget import LAYOUT_SCATTER, Wire
    from qwen38_27b.metal41.resident import DeviceImage

    raw = bytearray(80)
    raw[10:14] = b"BBBB"
    raw[40:44] = b"AAAA"
    raw[50:54] = b"GGGG"
    raw[60:64] = b"UUUU"
    raw[70:74] = b"DDDD"
    path = tmp_path / "resident.bin"
    path.write_bytes(raw)
    tensors = {
        "a.weight": {
            "dtype": "half",
            "shape": [2],
            "stored_shape": [2],
            "file": "resident.bin",
            "offset": 40,
        },
        "b.weight": {
            "dtype": "half",
            "shape": [2],
            "stored_shape": [2],
            "file": "resident.bin",
            "offset": 10,
        },
        "model.layers.0.mlp.gate_proj.weight": {
            "dtype": "half",
            "shape": [2],
            "stored_shape": [2],
            "file": "resident.bin",
            "offset": 50,
        },
        "model.layers.0.mlp.up_proj.weight": {
            "dtype": "half",
            "shape": [2],
            "stored_shape": [2],
            "file": "resident.bin",
            "offset": 60,
        },
        "model.layers.0.mlp.down_proj.weight": {
            "dtype": "half",
            "shape": [2],
            "stored_shape": [2],
            "file": "resident.bin",
            "offset": 70,
        },
    }
    def prefix_fill(*_args, **_kwargs) -> None:
        raise AssertionError("prefix fill")

    def prefix_read(*_args, **_kwargs) -> None:
        raise AssertionError("prefix read")

    monkeypatch.setattr("qwen38_27b.metal41.resident._CHUNK", 10)
    monkeypatch.setattr("qwen38_27b.metal41.resident._fill_prefix", prefix_fill)
    monkeypatch.setattr("qwen38_27b.metal41.resident._read_into", prefix_read)
    group = group_tensors(tensors, layers=1)
    handle = path.open("rb")
    trace = _Trace(handle)
    session = _Session()
    try:
        image = DeviceImage(
            session,
            trace,
            group,
            Wire(2048, False, (), 12, 0, 16),
            None,
            layout=LAYOUT_SCATTER,
        )
        assert bytes(image.buffer.raw[:8]) == b"AAAABBBB"
        assert trace.seeks == [10, 40]
        image.load_layer(0)
        assert bytes(image.buffer.raw[8:20]) == b"GGGGUUUUDDDD"
        assert trace.seeks == [10, 40]
        blob = image.load_span(session, 50, 4)
        assert bytes(blob.raw) == b"GGGG"
        image.close()
    finally:
        handle.close()


def test_prefix_runs_merge_and_reject_an_overlap() -> None:
    from qwen38_27b.metal41.resident import _runs

    assert _runs([("a", 0, 0, 4), ("b", 4, 4, 0), ("c", 4, 4, 4)]) == [(0, 0, 8)]
    with pytest.raises(RuntimeError, match="overlaps"):
        _runs([("a", 0, 0, 8), ("b", 4, 8, 8)])


def test_vision_record_reads_vision_bin(tmp_path: Path, monkeypatch) -> None:
    from qwen38_27b.metal41.tower import _record

    calls: list[tuple[str, int]] = []

    def fake(_session, path: Path, nbytes: int) -> str:
        calls.append((path.name, nbytes))
        return "blob"

    monkeypatch.setattr("qwen38_27b.metal41.tower.load_file", fake)
    tensors = {
        "model.norm.weight": {
            "dtype": "half",
            "stored_shape": [2],
            "file": "resident.bin",
            "offset": 0,
        },
        "model.visual.a": {
            "dtype": "half",
            "stored_shape": [2],
            "file": "vision.bin",
            "offset": 0,
        },
        "model.visual.b": {
            "dtype": "half",
            "stored_shape": [3],
            "file": "vision.bin",
            "offset": 4,
        },
    }
    runtime = SimpleNamespace(tensors=tensors, root=tmp_path, session=object())
    table = _record(runtime)
    assert calls == [("vision.bin", 10)]
    assert table["model.visual.a"][1] == 0
    assert table["model.visual.b"][1] == 4
