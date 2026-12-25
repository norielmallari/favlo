"""Responses generation shell."""

from __future__ import annotations

import json
import queue
import re
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from jinja2 import Environment, TemplateError
from tokenizers import Tokenizer

import qwen35_4b.portable.sampling as _sampling_mod
from favlo.language_pipeline import LanguagePipeline
from favlo.responses import (
    RequestError,
    format_instruction,
    function_tools,
    new_id,
    prepare_request,
    response_object,
    template_messages,
    usage_object,
    web_search_context,
)
from qwen35_4b.portable.closed import RequestClosed
from qwen35_4b.portable.sampling import CONTEXT_LENGTH, mode_card

# Same ids as layout.EOS and layout.IM_END. The shell does not import the device to read them.
EOS = 248_044
IM_END = 248_046
STOP = {EOS, IM_END}


def _device_packages() -> frozenset[str]:
    """Device directories shipped beside this entry. The host picks one."""
    root = Path(__file__).resolve().parent.parent
    return frozenset(
        name for name in ("metal41", "cuda") if (root / name / "__init__.py").is_file()
    )


def _chosen_device() -> str:
    from favlo.host import select_device

    return select_device(_device_packages())


def _device_vision() -> Any:
    if _chosen_device() == "cuda":
        from qwen35_4b.cuda import vision as module
    else:
        from qwen35_4b.metal41 import vision as module
    return module


_THINK_END = "</think>"
_TOOL_MARK = "<tool_call>"
_TOOL = re.compile(
    r"<tool_call>\s*<function=([^>\s]+)>\s*(.*?)\s*</function>\s*</tool_call>",
    re.DOTALL,
)
_PARAM = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.DOTALL)
_TOKENIZERS: dict[str, Tokenizer] = {}


def load_tokenizer(root: Path) -> Tokenizer:
    key = str(root)
    found = _TOKENIZERS.get(key)
    if found is not None:
        return found
    found = Tokenizer.from_file(str(root / "tokenizer.json"))
    _TOKENIZERS[key] = found
    return found


def _preserve_flag(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    message = "preserve_thinking must be true or false"
    raise RuntimeError(message)


def _chat_preserve(body: dict[str, Any]) -> bool | None:
    """``chat_template_kwargs.preserve_thinking``, or None when that key is absent."""
    kwargs = body.get("chat_template_kwargs")
    if not isinstance(kwargs, dict) or "preserve_thinking" not in kwargs:
        return None
    return _preserve_flag(kwargs.get("preserve_thinking"))


def preserve_thinking(body: dict[str, Any], registry: bool | None = None) -> bool:
    """Whether historical reasoning stays in the prompt.

    A top-level ``preserve_thinking`` wins over ``chat_template_kwargs``.
    Either wins over this pipeline's registry row. An omitted row is off.
    A string is an error. ``settings.json`` is not read. True keeps historical
    traces so a later prompt can extend the stored prefix.
    """
    requested = (
        _preserve_flag(body.get("preserve_thinking"))
        if "preserve_thinking" in body
        else None
    )
    if requested is None:
        requested = _chat_preserve(body)
    if requested is not None:
        return requested
    if registry is None:
        return False
    return bool(registry)


def _bridge_omitted_assistant(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Insert an empty assistant turn where a prior prompt already closed thinking."""
    bridged: list[dict[str, Any]] = []
    previous: str | None = None
    for message in messages:
        role = message.get("role") if isinstance(message, dict) else None
        if role == "user" and previous in {"user", "tool"}:
            bridged.append({"role": "assistant", "content": ""})
        bridged.append(message)
        previous = role if isinstance(role, str) else None
    return bridged


def encode_chat(
    root: Path,
    messages: list[dict[str, Any]],
    tools: Any,
    enable_thinking: bool,
    *,
    preserve_thinking: bool = False,
) -> list[int]:
    prepared = messages
    if preserve_thinking:
        prepared = _bridge_omitted_assistant(prepared)
    else:
        prepared = _without_historical_reasoning(prepared)
    template = (root / "chat_template.jinja").read_text(encoding="utf-8")
    if preserve_thinking:
        template = _preserve_template(template)
    env = Environment()
    env.filters["tojson"] = lambda value: json.dumps(value, ensure_ascii=False)
    env.globals["raise_exception"] = lambda message: (_ for _ in ()).throw(ValueError(message))
    rendered = env.from_string(template).render(
        messages=_template_messages(prepared),
        tools=tools or None,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
        add_vision_id=False,
        preserve_thinking=preserve_thinking,
    )
    return list(load_tokenizer(root).encode(rendered, add_special_tokens=False).ids)


def _without_historical_reasoning(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop thinking from assistant turns at or before the latest user message.

    The Qwen3.5-4B model card says a multi-turn history keeps the final output
    and leaves the thinking content out. The official template does the same:
    only an assistant turn after that user message keeps ``reasoning_content``.
    """
    merged = _merge_split_reasoning(messages)
    last_user = _last_user_index(merged)
    shaped: list[dict[str, Any]] = []
    for index, message in enumerate(merged):
        if not isinstance(message, dict) or message.get("role") != "assistant" or index > last_user:
            shaped.append(message)
            continue
        copied = dict(message)
        copied.pop("reasoning_content", None)
        content = copied.get("content")
        if isinstance(content, str) and "</think>" in content:
            copied["content"] = content.split("</think>")[-1].lstrip("\n")
        shaped.append(copied)
    return shaped


def _merge_split_reasoning(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Put a reasoning-only assistant turn onto the following assistant reply."""
    merged: list[dict[str, Any]] = []
    index = 0
    while index < len(messages):
        message = messages[index]
        nxt = messages[index + 1] if index + 1 < len(messages) else None
        if _reasoning_only(message) and isinstance(nxt, dict) and nxt.get("role") == "assistant":
            combined = dict(nxt)
            if not isinstance(combined.get("reasoning_content"), str):
                combined["reasoning_content"] = message.get("reasoning_content")
            if message.get("tool_calls") and not combined.get("tool_calls"):
                combined["tool_calls"] = message["tool_calls"]
            merged.append(combined)
            index += 2
            continue
        merged.append(message)
        index += 1
    return merged


def _reasoning_only(message: Any) -> bool:
    if not isinstance(message, dict) or message.get("role") != "assistant":
        return False
    if not isinstance(message.get("reasoning_content"), str):
        return False
    content = message.get("content")
    text = content.strip() if isinstance(content, str) else ""
    return text == ""


def _preserve_template(template: str) -> str:
    """Keep the think block on historical assistant turns.

    The official template drops that block at or before the latest user query.
    ``preserve_thinking`` keeps it so the next prompt stays a prefix of the
    tokens already applied.
    """
    needle = "{%- if loop.index0 > ns.last_query_index %}"
    held = "{%- if preserve_thinking or loop.index0 > ns.last_query_index %}"
    if needle not in template:
        return template
    return template.replace(needle, held, 1)


def _last_user_index(messages: list[dict[str, Any]]) -> int:
    """Index of the latest user message, matching the template's last query."""
    last = len(messages) - 1
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content")
        text = content.strip() if isinstance(content, str) else ""
        if text.startswith("<tool_response>") and text.endswith("</tool_response>"):
            continue
        return index
    return last


def _template_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Qwen3.5's template walks ``arguments`` with ``|items``, so keep a mapping."""
    shaped: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        copied = dict(message)
        calls = copied.get("tool_calls")
        if isinstance(calls, list):
            copied["tool_calls"] = [_template_tool_call(call) for call in calls if isinstance(call, dict)]
        content = copied.get("content")
        if isinstance(content, list):
            copied["content"] = [_template_part(item) for item in content]
        shaped.append(copied)
    return shaped


def _template_part(item: Any) -> Any:
    """The official template matches a video part on ``type == video``."""
    if not isinstance(item, dict):
        return item
    if item.get("type") not in {"input_video", "video_url", "video"} and "video_url" not in item:
        return item
    raw = item.get("video_url", item.get("video"))
    if isinstance(raw, dict):
        raw = raw.get("url")
    shaped: dict[str, Any] = {"type": "video", "video": raw}
    if item.get("fps") is not None:
        shaped["fps"] = item["fps"]
    return shaped


def _template_tool_call(call: dict[str, Any]) -> dict[str, Any]:
    function = call.get("function") if isinstance(call.get("function"), dict) else call
    arguments = function.get("arguments") if isinstance(function, dict) else {}
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) if arguments else {}
        except json.JSONDecodeError:
            arguments = {}
    if not isinstance(arguments, dict):
        arguments = {}
    return {
        "id": call.get("id"),
        "type": "function",
        "function": {
            "name": (function.get("name") if isinstance(function, dict) else "") or "",
            "arguments": arguments,
        },
    }


def encode_text(root: Path, text: str) -> list[int]:
    return list(load_tokenizer(root).encode(text, add_special_tokens=False).ids)


_GENERATION_SUFFIX: dict[Path, tuple[list[int], list[int]]] = {}


def user_turn_cut(
    root: Path,
    messages: list[dict[str, Any]],
    tools: Any,
    thinking: bool,
) -> int | None:
    """Tokens through the latest user message, before the generation suffix.

    Historical thinking is omitted on the next user message, including the
    traces this turn kept after that message. The file that stops here is the
    one that message still shares. A prompt that already ends on the user
    message uses ``generation_cut``.
    """
    last = None
    for index, message in enumerate(messages):
        if isinstance(message, dict) and message.get("role") == "user":
            last = index
    if last is None or last + 1 == len(messages):
        return None
    head = encode_chat(
        root,
        messages[: last + 1],
        tools,
        thinking,
        preserve_thinking=False,
    )
    return generation_cut(root, head)


def _expanded_cut(runtime: Any, text_prompt: list[int], cut: int | None) -> int | None:
    """Map a text-token cut through the image pads ``prepare_prompt`` expanded."""
    if cut is None:
        return None
    lengths = getattr(runtime, "_image_lengths", None)
    image_id = getattr(runtime, "_image_token", None)
    if not isinstance(lengths, list) or not lengths or not isinstance(image_id, int):
        return cut
    extra = 0
    seen = 0
    pads = {image_id, 248_057}
    for position, token in enumerate(text_prompt):
        if position >= cut:
            break
        if token not in pads:
            continue
        if seen >= len(lengths):
            break
        extra += int(lengths[seen]) - 1
        seen += 1
    return cut + extra


def generation_cut(root: Path, prompt: list[int]) -> int | None:
    """Index where the generation suffix starts, when this prompt ends with one.

    Thinking leaves ``<think>\\n``. Instruct leaves the closed empty block.
    A later prompt that omits historical thinking does not repeat that suffix,
    so the tokens before it are the prefix the follow-up still shares.
    """
    pair = _GENERATION_SUFFIX.get(root)
    if pair is None:
        pair = (
            encode_text(root, "<think>\n\n</think>\n\n"),
            encode_text(root, "<think>\n"),
        )
        _GENERATION_SUFFIX[root] = pair
    for suffix in pair:
        count = len(suffix)
        if count and len(prompt) > count and prompt[-count:] == suffix:
            return len(prompt) - count
    return None


def tool_close_id(root: Path) -> int:
    """Token id of ``</tool_call>``. A forced open stops when this lands."""
    closed = encode_text(root, "</tool_call>")
    if len(closed) != 1:
        raise RuntimeError("the tool call close is not one token")
    return closed[0]


def encode_prompt(root: Path, text: str, *, thinking: bool = False) -> list[int]:
    return encode_chat(root, [{"role": "user", "content": text}], None, thinking)


def function_has_parameters(tools: Any, name: str) -> bool:
    """True unless that function's schema lists no properties and no required names."""
    if not isinstance(tools, list):
        return True
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        function = tool.get("function") if isinstance(tool.get("function"), dict) else None
        if function is None and tool.get("name") == name:
            function = tool
        if not isinstance(function, dict) or function.get("name") != name:
            continue
        parameters = function.get("parameters")
        if not isinstance(parameters, dict):
            return False
        properties = parameters.get("properties")
        required = parameters.get("required")
        if isinstance(required, list) and required:
            return True
        if isinstance(properties, dict) and properties:
            return True
        return False
    return True


def required_function(tool_choice: Any) -> str | None:
    """The function named by an OpenAI or Responses ``tool_choice`` object."""
    if not isinstance(tool_choice, dict):
        return None
    if tool_choice.get("mode") == "required":
        name = tool_choice.get("required_function_name")
        if isinstance(name, str) and name:
            return name
    if tool_choice.get("type") == "function":
        function = tool_choice.get("function")
        if isinstance(function, dict):
            name = function.get("name")
            if isinstance(name, str) and name:
                return name
        name = tool_choice.get("name")
        if isinstance(name, str) and name:
            return name
    return None


def _forced_call(root: Path, tools: Any, required: str | None) -> tuple[list[int], bool]:
    """Opening of a named call, or the whole call when that function takes no arguments."""
    if not required:
        return [], False
    if function_has_parameters(tools, required):
        return encode_text(root, f"<tool_call>\n<function={required}>\n"), False
    text = f"<tool_call>\n<function={required}>\n</function>\n</tool_call>"
    return encode_text(root, text), True


def decode_text(root: Path, ids: list[int]) -> str:
    if not ids:
        return ""
    return load_tokenizer(root).decode(ids, skip_special_tokens=True)


def split_thinking(text: str, thinking: bool) -> tuple[str, str]:
    if not thinking:
        return "", text
    tool_at = text.find(_TOOL_MARK)
    end = text.find(_THINK_END)
    if tool_at >= 0 and (end < 0 or tool_at < end):
        reasoning = text[:tool_at]
        visible = text[tool_at:]
    elif end < 0:
        reasoning, visible = text, ""
    else:
        reasoning = text[:end]
        visible = text[end + len(_THINK_END) :]
    if reasoning.startswith("<think>"):
        reasoning = reasoning[len("<think>") :]
    return reasoning.lstrip("\n"), visible.lstrip("\n")


def parse_tool_calls(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Qwen3.5 markup: ``<tool_call><function=name><parameter=k>v</parameter></function></tool_call>``."""
    calls: list[dict[str, Any]] = []
    for match in _TOOL.finditer(text):
        name = match.group(1).strip()
        body = match.group(2)
        arguments: dict[str, Any] = {}
        for key, value in _PARAM.findall(body):
            arguments[key.strip()] = _coerce(value.strip())
        calls.append(
            {
                "id": f"call_{len(calls)}",
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(arguments, separators=(",", ":"), ensure_ascii=False),
                },
            }
        )
    visible = _TOOL.sub("", text).strip()
    return visible, calls


def _argument_fragments(arguments: str) -> tuple[str, ...]:
    """Split a finished call so the first streamed piece is not a JSON object."""
    if len(arguments) < 2:
        return (arguments,) if arguments else ()
    cut = len(arguments) // 2
    return arguments[:cut], arguments[cut:]


def _coerce(value: str) -> Any:
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


class Pipeline(LanguagePipeline):
    """One Responses generation for this package."""

    context_length = _sampling_mod.CONTEXT_LENGTH
    variants = _sampling_mod.VARIANTS
    default_variant = _sampling_mod.DEFAULT_VARIANT
    default_thinking = _sampling_mod.DEFAULT_THINKING

    def has_vision(self) -> bool:
        return True

    def on_open(self, runtime: Any, reply: Any, selection: Any) -> None:
        super().on_open(runtime, reply, selection)
        runtime._halted = False

    def on_finish(self, runtime: Any, selection: Any, *, complete: bool) -> None:
        _device_vision().release_vision(runtime)
        super().on_finish(runtime, selection, complete=complete)

    def client_closed(self, exc: OSError) -> bool:
        return str(exc) == "client closed"

    def handle_responses(
        self,
        reply: Any,
        runtime: Any,
        body: dict[str, Any],
        selection: Any,
        args: Any,
        state: dict[str, Any],
    ) -> None:
        del args
        _respond(reply, runtime, body, selection, state)



    def main(self, argv: Sequence[str]) -> int:
        if _chosen_device() == "cuda":
            from qwen35_4b.cuda.commands import main as cli_main
        else:
            from qwen35_4b.metal41.commands import main as cli_main
        return int(cli_main(argv))

    def open_runtime(self, path: Path, **kwargs: Any) -> Any:
        from favlo.pipelines import bind_open_runtime

        chosen = _chosen_device()
        if chosen == "cuda":
            from qwen35_4b.cuda.runtime import open_runtime as open_device
        elif chosen == "metal41":
            from qwen35_4b.metal41.runtime import open_device
        else:
            message = "this runtime cannot run here"
            raise RuntimeError(message)
        return bind_open_runtime(open_device, path, **kwargs)

pipeline = Pipeline()
handle_responses = pipeline
def _request_effort(body: dict[str, Any]) -> str | None:
    """``reasoning.effort`` after the Chat Completions translation.

    ``reasoning_effort`` and ``enable_thinking`` are already mapped onto that
    field. An omitted effort stays omitted so the selected variant can decide.
    """
    reasoning = body.get("reasoning")
    if not isinstance(reasoning, dict):
        return None
    effort = reasoning.get("effort")
    if not isinstance(effort, str) or not effort.strip():
        return None
    return effort.strip().lower()


def _request_sampler(body: dict[str, Any], card: dict[str, float | int]) -> dict[str, float | int]:
    """The registry card, with each sampling field the request set replaced."""
    drawn = dict(card)
    for key in ("temperature", "top_p", "presence_penalty"):
        if body.get(key) is not None:
            drawn[key] = float(body[key])
    if body.get("top_k") is not None:
        drawn["top_k"] = int(body["top_k"])
    return drawn


def _mtp_body(prepared: dict[str, Any]) -> dict[str, Any]:
    body: dict[str, Any] = {}
    if "favlo:mtp" in prepared:
        body["mtp"] = prepared["favlo:mtp"]
    if "favlo:mtp_depth" in prepared:
        body["mtp_depth"] = prepared["favlo:mtp_depth"]
    if "mtp" in prepared:
        body["mtp"] = prepared["mtp"]
    if "mtp_depth" in prepared:
        body["mtp_depth"] = prepared["mtp_depth"]
    return body


def _mtp_flag(body: dict[str, Any], selection: Any = None) -> bool:
    """Draft verify. A request field wins. Omitted registry row is off."""
    if "mtp" in body:
        flag = body["mtp"]
        if isinstance(flag, bool):
            return flag
        message = "mtp must be true or false"
        raise RuntimeError(message)
    folder = getattr(selection, "folder", None) if selection is not None else None
    if not isinstance(folder, str) or not folder:
        return False
    from favlo.registry import model_mtp

    enabled, _depth = model_mtp(folder)
    return enabled


def _mtp_depth(body: dict[str, Any], selection: Any = None) -> int:
    """Draft length. A request field wins. Omitted registry row is three."""
    if "mtp_depth" in body:
        raw = body["mtp_depth"]
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
            message = "mtp_depth must be a positive integer"
            raise RuntimeError(message)
        return raw
    folder = getattr(selection, "folder", None) if selection is not None else None
    if not isinstance(folder, str) or not folder:
        return 3
    from favlo.registry import model_mtp

    _enabled, depth = model_mtp(folder)
    return depth


def _output_limit(body: dict[str, Any], thinking: bool, prompt_len: int, context: int) -> int:
    """An omitted cap on a thinking turn runs to the last context position."""
    named = body.get("max_output_tokens")
    if named is not None:
        return int(named)
    if thinking:
        return max(1, context - prompt_len)
    return 2048


def _split_reply(text: str, thinking: bool) -> tuple[str, str, list[dict[str, Any]]]:
    reasoning, visible = split_thinking(text, True)
    visible, calls = parse_tool_calls(visible)
    if not thinking:
        if visible:
            reasoning = ""
        else:
            reasoning = ""
            visible = text.replace("<think>", "").replace("</think>", "").strip()
            visible, calls = parse_tool_calls(visible)
    return reasoning, visible, calls


def _respond(
    reply: Any,
    runtime: Any,
    body: dict[str, Any],
    selection: Any,
    state: dict[str, Any],
) -> None:
    # prepare_request rejects hosted tools; peel web_search off first.
    incoming = dict(body)
    tools_in = incoming.get("tools")
    search_tools: list[dict[str, Any]] = []
    if isinstance(tools_in, list):
        search_tools = [
            tool
            for tool in tools_in
            if isinstance(tool, dict) and tool.get("type") == "web_search"
        ]
        incoming["tools"] = [
            tool
            for tool in tools_in
            if not (isinstance(tool, dict) and tool.get("type") == "web_search")
        ]
    try:
        prepared = prepare_request(incoming, state)
    except RequestError as exc:
        reply.json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
        return
    search_body = dict(prepared)
    if search_tools:
        search_body["tools"] = list(prepared.get("tools") or []) + search_tools

    thinking, card = mode_card(selection, _request_effort(prepared))
    card = _request_sampler(prepared, card)
    mtp_fields = _mtp_body(prepared)
    try:
        mtp = _mtp_flag(mtp_fields, selection)
        mtp_depth = _mtp_depth(mtp_fields, selection)
    except RuntimeError as exc:
        reply.json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
        return
    emit_tools = prepared.get("tool_choice") != "none"
    required = required_function(prepared.get("tool_choice"))
    # A named call is the whole completion. Keep the template's empty reasoning
    # turn out of the way of the forced markup (35B / 27B same rule).
    if required:
        thinking = False
    try:
        messages, _saw = template_messages(prepared)
        extra = format_instruction(prepared)
        if extra:
            if messages and messages[0].get("role") == "system":
                messages[0]["content"] = (messages[0].get("content") or "") + "\n" + extra
            else:
                messages.insert(0, {"role": "system", "content": extra})
        search, note = web_search_context(search_body)
        if note:
            messages.append({"role": "user", "content": note})
        # Keep tools in the prompt under tool_choice none so a later turn that
        # re-enables tools still matches the stored prefix (35B same rule).
        tools = function_tools(prepared.get("tools"))
        row = getattr(selection, "preserve_thinking", None)
        keep_thinking = preserve_thinking(prepared, row if isinstance(row, bool) else None)
        prompt = encode_chat(
            runtime.root,
            messages,
            tools or None,
            thinking,
            preserve_thinking=keep_thinking,
        )
        text_cut = (
            None
            if keep_thinking
            else user_turn_cut(runtime.root, messages, tools or None, thinking)
        )
        text_prompt = prompt
        prompt = _device_vision().prepare_prompt(runtime, messages, prompt)
        runtime._stable_cut = _expanded_cut(runtime, text_prompt, text_cut)
        _prefix_run(runtime, prepared)
    except (RequestError, RuntimeError, TemplateError, OSError, ValueError) as exc:
        reply.json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
        return

    forced, stop_after_forced = _forced_call(runtime.root, tools, required)
    tool_close = None if stop_after_forced or not forced else tool_close_id(runtime.root)
    limit = _output_limit(prepared, thinking, len(prompt), int(runtime.max_pos))
    stop_strings = _stop_strings(prepared)
    stream = bool(prepared.get("stream"))
    if stream:
        _stream(
            reply,
            runtime,
            prepared,
            state,
            prompt,
            limit,
            card,
            thinking,
            emit_tools,
            search,
            stop_strings,
            mtp=mtp,
            mtp_depth=mtp_depth,
            forced=forced,
            stop_after_forced=stop_after_forced,
            tool_close=tool_close,
            required=bool(required),
        )
        return

    tokens = runtime.generate(
        prompt,
        limit,
        STOP,
        temperature=float(card["temperature"]),
        top_p=float(card["top_p"]),
        top_k=int(card["top_k"]),
        presence=float(card["presence_penalty"]),
        mtp=mtp,
        mtp_depth=mtp_depth,
        forced=forced,
        stop_after_forced=stop_after_forced,
        tool_close=tool_close,
    )
    text = decode_text(runtime.root, tokens)
    for stopper in stop_strings:
        at = text.find(stopper)
        if at >= 0:
            text = text[:at]
            break
    hit_limit = len(tokens) >= limit and not any(t in STOP for t in tokens[-1:])
    # More reliable: hit limit when we produced exactly limit tokens.
    hit_limit = len(tokens) >= limit
    reasoning, visible, calls = _split_reply(text, thinking)
    if not emit_tools:
        calls = []
    elif required and calls:
        calls = calls[:1]
    payload = _payload(
        reply,
        runtime,
        prepared,
        search,
        reasoning,
        visible,
        calls,
        len(prompt),
        len(tokens),
        hit_limit,
    )
    reply.json(200, payload)


def _prefix_run(runtime: Any, prepared: dict[str, Any]) -> None:
    """Copy a scratch prefix budget onto the runtime for this request.

    Absent fields clear a previous scratch run so the next chat uses the home
    partition again.
    """
    budget = prepared.get("favlo:prefix_budget")
    scratch = prepared.get("favlo:prefix_scratch")
    runtime._prefix_budget = (
        budget if isinstance(budget, int) and not isinstance(budget, bool) and budget > 0 else None
    )
    runtime._prefix_scratch = scratch if isinstance(scratch, str) and scratch else None


def _stop_strings(body: dict[str, Any]) -> list[str]:
    raw = body.get("stop")
    if isinstance(raw, str) and raw:
        return [raw]
    if isinstance(raw, list):
        return [s for s in raw if isinstance(s, str) and s]
    return []


def _payload(
    reply: Any,
    runtime: Any,
    body: dict[str, Any],
    search: dict[str, Any] | None,
    reasoning: str,
    visible: str,
    calls: list[dict[str, Any]],
    prompt_len: int,
    completion_len: int,
    hit_limit: bool,
    *,
    response_id: str | None = None,
    reasoning_id: str | None = None,
    message_id: str | None = None,
) -> dict[str, Any]:
    output: list[dict[str, Any]] = []
    if search is not None:
        output.append(search)
    if reasoning:
        item: dict[str, Any] = {
            "type": "reasoning",
            "id": reasoning_id or new_id("rs_"),
            "summary": [],
            "status": "completed",
            "content": [{"type": "reasoning_text", "text": reasoning}],
        }
        summary = body.get("reasoning")
        if isinstance(summary, dict) and summary.get("summary"):
            item["summary"] = [{"type": "summary_text", "text": reasoning}]
        item["encrypted_content"] = reasoning
        output.append(item)
    for call in calls:
        function = call.get("function") if isinstance(call.get("function"), dict) else {}
        output.append(
            {
                "type": "function_call",
                "id": new_id("fc_"),
                "call_id": call.get("id") or new_id("call_"),
                "name": function.get("name") or "",
                "arguments": function.get("arguments") or "{}",
                "status": "completed",
            }
        )
    if visible or not calls:
        output.append(
            {
                "type": "message",
                "id": message_id or new_id("msg_"),
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": visible, "annotations": []}],
            }
        )
    status = "incomplete" if hit_limit and not calls else "completed"
    incomplete = "max_output_tokens" if status == "incomplete" else None
    model = getattr(reply, "model_id", "") or body.get("model") or ""
    cached = int(getattr(runtime, "_cached_tokens", 0) or 0)
    usage = usage_object(prompt_len, completion_len, cached, 0)
    payload = response_object(
        model=model,
        output=output,
        usage=usage,
        body=body,
        status=status,
        incomplete=incomplete,
        response_id=response_id or new_id("resp_"),
    )
    payload["_chat_usage"] = _usage(runtime, prompt_len, completion_len)
    return payload


def _context_length(runtime: Any) -> int:
    """The opening capacity, capped by the registered window."""
    live = getattr(runtime, "max_pos", None)
    if isinstance(live, int) and live > 0:
        return min(live, CONTEXT_LENGTH)
    return CONTEXT_LENGTH


def _usage(runtime: Any, prompt_tokens: int, completion_tokens: int) -> dict[str, Any]:
    cached = int(getattr(runtime, "_cached_tokens", 0) or 0)
    prompt_n = max(0, prompt_tokens - cached)
    prefill_s = float(getattr(runtime, "_prefill_seconds", 0.0) or 0.0)
    decode_s = float(getattr(runtime, "_decode_seconds", 0.0) or 0.0)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "context_length": _context_length(runtime),
        "prompt_tokens_details": {"cached_tokens": cached},
        "timings": {
            "prompt_per_second": 0.0 if prefill_s <= 0 else prompt_n / prefill_s,
            "predicted_per_second": 0.0 if decode_s <= 0 else completion_tokens / decode_s,
            "prompt_n": prompt_n,
            "predicted_n": completion_tokens,
        },
    }


def _stream(
    reply: Any,
    runtime: Any,
    prepared: dict[str, Any],
    state: dict[str, Any],
    prompt: list[int],
    limit: int,
    card: dict[str, float],
    thinking: bool,
    emit_tools: bool,
    search: dict[str, Any] | None,
    stop_strings: list[str],
    *,
    mtp: bool = False,
    mtp_depth: int = 3,
    forced: list[int] | None = None,
    stop_after_forced: bool = False,
    tool_close: int | None = None,
    required: bool = False,
) -> None:
    try:
        reply.begin_events()
    except OSError as exc:
        raise RequestClosed() from exc
    sequence = 0

    def event(payload: dict[str, Any]) -> None:
        nonlocal sequence
        payload["sequence_number"] = sequence
        sequence += 1
        try:
            reply.event(payload)
        except OSError as err:
            raise RequestClosed() from err

    response_id = new_id("resp_")
    reasoning_id = new_id("rs_")
    message_id = new_id("msg_")
    shell = response_object(
        model=getattr(reply, "model_id", "") or prepared.get("model") or "",
        output=[],
        usage=usage_object(0, 0, 0, 0),
        body=prepared,
        status="in_progress",
        incomplete=None,
        response_id=response_id,
    )
    event({"type": "response.created", "response": shell})
    event({"type": "response.in_progress", "response": shell})

    pending: queue.Queue[int | None] = queue.Queue()
    failed: list[BaseException] = []
    produced: list[int] = []
    shown_reason = ""
    shown_content = ""
    opened: set[str] = set()

    def _open(channel: str) -> None:
        if channel in opened:
            return
        opened.add(channel)
        if channel == "reasoning":
            item: dict[str, Any] = {
                "type": "reasoning",
                "id": reasoning_id,
                "summary": [],
                "content": [],
                "status": "in_progress",
            }
            index = 0
        else:
            item = {
                "type": "message",
                "id": message_id,
                "role": "assistant",
                "status": "in_progress",
                "content": [{"type": "output_text", "text": "", "annotations": []}],
            }
            index = 1
        event({"type": "response.output_item.added", "output_index": index, "item": item})

    def write() -> None:
        nonlocal shown_reason, shown_content
        try:
            while True:
                token = pending.get()
                if token is None:
                    break
                produced.append(int(token))
                text = decode_text(runtime.root, produced)
                if text.endswith("\ufffd"):
                    text = text[:-1]
                for stopper in stop_strings:
                    at = text.find(stopper)
                    if at >= 0:
                        text = text[:at]
                reasoning, visible, _calls = _split_reply(text, thinking)
                if emit_tools:
                    mark = visible.find(_TOOL_MARK)
                    if mark >= 0:
                        visible = visible[:mark]
                if thinking and reasoning.startswith(shown_reason):
                    delta = reasoning[len(shown_reason) :]
                    shown_reason = reasoning
                    if delta:
                        _open("reasoning")
                        event(
                            {
                                "type": "response.reasoning_text.delta",
                                "item_id": reasoning_id,
                                "output_index": 0,
                                "delta": delta,
                            }
                        )
                if visible.startswith(shown_content):
                    delta = visible[len(shown_content) :]
                    shown_content = visible
                    if delta:
                        _open("message")
                        event(
                            {
                                "type": "response.output_text.delta",
                                "item_id": message_id,
                                "output_index": 1,
                                "content_index": 0,
                                "delta": delta,
                            }
                        )
        except BaseException as exc:
            failed.append(exc)

    writer = threading.Thread(target=write, name="favlo-qwen35-stream", daemon=True)
    writer.start()

    def enqueue(token: int) -> None:
        if failed:
            raise RequestClosed()
        pending.put(int(token))

    try:
        try:
            runtime.generate(
                prompt,
                limit,
                STOP,
                on_token=enqueue,
                temperature=float(card["temperature"]),
                top_p=float(card["top_p"]),
                top_k=int(card["top_k"]),
                presence=float(card["presence_penalty"]),
                mtp=mtp,
                mtp_depth=mtp_depth,
                forced=forced,
                stop_after_forced=stop_after_forced,
                tool_close=tool_close,
            )
        finally:
            pending.put(None)
            writer.join()
    except RequestClosed:
        if failed:
            raise failed[0] from None
        raise
    if failed:
        raise failed[0]

    text = decode_text(runtime.root, produced)
    for stopper in stop_strings:
        at = text.find(stopper)
        if at >= 0:
            text = text[:at]
            break
    reasoning, visible, calls = _split_reply(text, thinking)
    if not emit_tools:
        calls = []
    elif required and calls:
        calls = calls[:1]
    hit_limit = len(produced) >= limit
    payload = _payload(
        reply,
        runtime,
        prepared,
        search,
        reasoning,
        visible,
        calls,
        len(prompt),
        len(produced),
        hit_limit,
        response_id=response_id,
        reasoning_id=reasoning_id,
        message_id=message_id,
    )
    for index, item in enumerate(payload.get("output") or []):
        if not isinstance(item, dict):
            continue
        kind = item.get("type")
        if kind == "reasoning":
            event({"type": "response.output_item.done", "output_index": index, "item": item})
        elif kind == "function_call":
            arguments = item.get("arguments") or "{}"
            opened_call = dict(item)
            opened_call["arguments"] = ""
            event({"type": "response.output_item.added", "output_index": index, "item": opened_call})
            call_id = str(item.get("call_id") or "")
            item_id = str(item.get("id") or "")
            for fragment in _argument_fragments(arguments):
                event(
                    {
                        "type": "response.function_call_arguments.delta",
                        "delta": fragment,
                        "item_id": item_id,
                        "output_index": index,
                        "call_id": call_id,
                    }
                )
            event(
                {
                    "type": "response.function_call_arguments.done",
                    "arguments": arguments,
                    "item_id": item_id,
                    "output_index": index,
                }
            )
            event({"type": "response.output_item.done", "output_index": index, "item": item})
        elif kind == "message":
            event({"type": "response.output_item.done", "output_index": index, "item": item})
    event({"type": "response.completed", "response": payload})
    done = getattr(reply, "done", None)
    if callable(done):
        done()
