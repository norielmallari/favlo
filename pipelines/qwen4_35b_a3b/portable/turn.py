"""One Responses turn: encode, generate, stream, and record the prefix."""

from __future__ import annotations

import json
import re
import time

from favlo.console import format_rate
from favlo.prefix import (
    PrefixSession,
    PrefixStore,
    aim_session,
    checkpoint_digest,
    default_prefix_dir,
)
from favlo.registry import sampler_for
from favlo.responses import (
    function_tools,
    new_id,
    response_object,
    template_messages,
    usage_object,
    web_search_context,
)
from qwen4_35b_a3b.portable.chat import Chat, named_effort
from qwen4_35b_a3b.portable.context import CONTEXT_CAP
from qwen4_35b_a3b.portable.progress import begin_decode, end_phase, note_decode
from qwen4_35b_a3b.portable.stream import Live, growth, held_suffix, suppress_trace
from qwen4_35b_a3b.portable.vision import image_bytes, install, video_bytes

_STOP = {248044, 248046}


def run_turn(reply, runtime, body: dict, selection, args) -> None:
    console = getattr(args, "console_ui", None)
    effort = _effort(body, selection)
    preserve = _preserve(body, selection)
    chat = Chat(runtime.record.root)
    messages, tools, images, videos = _messages(body)
    search, note = web_search_context(body)
    if note:
        messages.append({"role": "user", "content": note})
    prompt = chat.encode(messages, tools, effort=str(effort), preserve_thinking=bool(preserve))
    runtime._foem_prompt = list(prompt)
    runtime._foem_images = list(images)
    runtime._foem_videos = list(videos)
    engine = _engine(runtime)
    vision: dict[int, bytes] = {}
    if images or videos:
        prompt, vision = install(
            engine,
            prompt,
            images,
            int(chat.ids["<|image_pad|>"]),
            console,
            videos=videos,
            video_id=int(chat.ids["<|video_pad|>"]),
            vision_start=int(chat.ids["<|vision_start|>"]),
            vision_end=int(chat.ids["<|vision_end|>"]),
            encode_text=lambda text: chat.piece(text, False),
        )
    tag = getattr(runtime, "kv_cache", None)
    store = PrefixStore(
        default_prefix_dir(),
        model="qwen4_35b_a3b",
        digest=checkpoint_digest(runtime.record.root),
        tag=tag if isinstance(tag, str) and tag else "half",
    )
    session = PrefixSession(store, _adapter(engine))
    aim_session(session, budget=_budget(body), scratch=_scratch(body))
    cached = session.align(prompt)
    loaded = bool(session.loaded)
    if console is not None:
        console.note("cache", hit=cached)
        if loaded:
            console.note("prefix_load", tokens=cached)
    sampler = _sampler(selection, body)
    if console is not None:
        console.note("prompt", tokens=len(prompt))
    started = time.perf_counter()
    suffix = prompt[cached:]
    fresh = max(len(suffix), 1)
    progress = None if console is None else console.begin("prefill", total=fresh)
    engine.prefill(
        suffix,
        vision,
        progress=None if progress is None else lambda done: console.count(progress, done),
        start=cached,
    )
    prefill_seconds = max(time.perf_counter() - started, 1e-3)
    if progress is not None:
        console.end(progress, format_rate("prefill", fresh, prefill_seconds))
    _keep_boundary(session, console, prompt)
    repetition = float(sampler.get("repetition_penalty") or 1.0)
    if repetition > 0.0 and repetition != 1.0:
        engine.mark_repeat(prompt)
    if console is not None:
        console.note("context", tokens=int(engine.ctx))
    named = _limit(body, selection)
    room = max(0, CONTEXT_CAP - int(engine.kv_len))
    limit = room if named is None else max(0, min(named, room))
    hit_cap = named is not None and named <= room
    stops = _stops(body)
    fill = bool(body.get("favlo:fill_decode"))
    model = str(getattr(selection, "requested_id", "") or "qwen4_35b_a3b")
    live = None
    if body.get("stream") and hasattr(reply, "begin_events"):
        live = Live(
            reply,
            model=model,
            body=body,
            search=search,
            thinking=effort != "off",
            tools=_tools_enabled(body),
        )
        live.cached = cached
        live.loaded = loaded
        live.open()
    thinking = effort != "off"
    use_mtp = _mtp_enabled(body, selection)
    depth = _mtp_depth(body, selection)
    engine.mtp_depth = depth if use_mtp else 0
    engine.drafts = []
    if console is not None and use_mtp:
        console.note("mtp_depth", depth=depth)
    decode_row = begin_decode(console)
    started = time.perf_counter()
    _arm_trace(sampler, chat, thinking, "", 0)
    produced: list[int] = []
    capped = False
    shown = ""
    draft: list[int] = []
    accepts = 0
    tries = 0
    disconnected = False
    try:
        token = next(iter(_STOP)) if limit < 1 else engine.first(sampler, follow=fill and limit > 1)
        draft = list(engine.drafts) if use_mtp else []
        tries = 1 if use_mtp and limit >= 1 else 0
        while (fill or token not in _STOP) and len(produced) < limit:
            produced.append(token)
            note_decode(console, decode_row, len(produced))
            room = len(produced) < limit
            if room and fill:
                engine.begin_staged()
            decoded = chat.decode(produced)
            if decoded.endswith("\ufffd"):
                decoded = decoded[:-1]
            safe = _visible(decoded, stops)
            piece = growth(shown, safe)
            if live is not None and piece:
                try:
                    live.push(piece)
                except OSError:
                    disconnected = True
                    break
            shown = safe
            if not fill and _hit_stop(decoded, stops):
                break
            if not room:
                capped = hit_cap
                break
            _arm_trace(sampler, chat, thinking, shown, len(produced))
            token = engine.decode(token, sampler, follow=fill and len(produced) + 1 < limit)
            if draft and token == draft[0]:
                accepts += 1
            if use_mtp and (fill or token not in _STOP) and len(produced) < limit:
                draft = list(engine.drafts)
                tries += 1
            else:
                draft = []
    finally:
        decode_seconds = max(time.perf_counter() - started, 1e-3)
        end_phase(console, decode_row, format_rate("decode", len(produced), decode_seconds))
        engine.finish_turn()
    if disconnected:
        return
    if console is not None and use_mtp:
        console.note("mtp", accepts=accepts, tries=tries, depth=depth)
    runtime._cached_tokens = int(cached)
    runtime._prefill_seconds = float(prefill_seconds)
    runtime._decode_seconds = float(decode_seconds)
    runtime._turn_done = True
    runtime._foem_decode = list(produced)
    tokens = produced
    text = _trim_stops(chat.decode(tokens), stops)
    reasoning, answer, calls = _split(text)
    if not _tools_enabled(body):
        calls = []
    if live is not None:
        try:
            live.finish(
                prompt_tokens=len(prompt),
                completion_tokens=max(len(tokens), 1),
                prefill_seconds=prefill_seconds,
                decode_seconds=decode_seconds,
                sampled_tokens=len(tokens),
                capped=capped,
            )
        except OSError:
            _keep_prefix(session, console, prompt, tokens)
            return
        _keep_prefix(session, console, prompt, tokens)
        return
    _write(
        reply,
        answer,
        reasoning,
        calls,
        model,
        body,
        prompt_tokens=len(prompt),
        completion_tokens=max(len(tokens), 1),
        prefill_seconds=prefill_seconds,
        decode_seconds=decode_seconds,
        sampled_tokens=len(tokens),
        capped=capped,
        stream=bool(body.get("stream")),
        search=search,
        cached=cached,
        loaded=loaded,
    )
    _keep_prefix(session, console, prompt, tokens)


def _arm_trace(sampler: dict, chat: Chat, thinking: bool, shown: str, count: int) -> None:
    """Block the think close until a thinking turn has reasoning text."""
    if not thinking or not suppress_trace(shown, count):
        sampler["suppress"] = ()
        return
    blocked: list[int] = []
    for name in ("</think>", "<tool_call>"):
        token = chat.ids.get(name)
        if isinstance(token, int):
            blocked.append(token)
    blocked.extend(sorted(_STOP))
    sampler["suppress"] = tuple(blocked)


def _device() -> str:
    from favlo.host import select_device

    return select_device(("metal41", "cuda"))


def _engine_cls():
    if _device() == "cuda":
        from qwen4_35b_a3b.cuda.runtime import Engine

        return Engine
    from qwen4_35b_a3b.metal41.engine import Engine

    return Engine


def _adapter(engine):
    if _device() == "cuda":
        from qwen4_35b_a3b.cuda.prefix import Adapter

        return Adapter(engine)
    from qwen4_35b_a3b.portable.prefix import Adapter

    return Adapter(engine)


def _engine(runtime):
    engine = getattr(runtime, "engine", None)
    if engine is None:
        engine = _engine_cls()(runtime.record, kv_cache=getattr(runtime, "kv_cache", None))
        runtime.engine = engine
    return engine


def _messages(body: dict) -> tuple[list[dict], list[dict] | None, list[bytes], list[tuple[bytes, float]]]:
    messages, _saw = template_messages(body)
    images: list[bytes] = []
    videos: list[tuple[bytes, float]] = []
    for message in messages:
        if not message.get("reasoning") and message.get("reasoning_content"):
            message["reasoning"] = message["reasoning_content"]
        images.extend(_image_parts(message.get("content")))
        videos.extend(_video_parts(message.get("content")))
    tools = function_tools(body.get("tools"))
    return messages, tools or None, images, videos


def _tools_enabled(body: dict) -> bool:
    choice = body.get("tool_choice")
    if choice == "none":
        return False
    if isinstance(choice, dict):
        mode = choice.get("mode") or choice.get("type")
        if mode == "none":
            return False
    return True


def _video_parts(content) -> list[tuple[bytes, float]]:
    if not isinstance(content, list):
        return []
    found: list[tuple[bytes, float]] = []
    for part in content:
        if not isinstance(part, dict):
            continue
        blob = video_bytes(part)
        if blob is not None:
            found.append(blob)
    return found


def _image_parts(content) -> list[bytes]:
    if not isinstance(content, list):
        return []
    found: list[bytes] = []
    for part in content:
        if not isinstance(part, dict):
            continue
        blob = image_bytes(part)
        if blob is not None:
            found.append(blob)
    return found


def _effort(body: dict, selection) -> str:
    reasoning = body.get("reasoning")
    if isinstance(reasoning, dict):
        named = reasoning.get("effort")
        if isinstance(named, str) and named.strip():
            return named_effort(named)
    stored = getattr(selection, "reasoning_effort", None)
    if isinstance(stored, str) and stored.strip():
        return named_effort(stored)
    if getattr(selection, "enable_thinking", None) is False:
        return "off"
    return "high"


def _preserve(body: dict, selection) -> bool:
    if "preserve_thinking" in body:
        return bool(body["preserve_thinking"])
    stored = getattr(selection, "preserve_thinking", None)
    if stored is None:
        return True
    return bool(stored)


def accepted_tokens(samples: list[int], drafts: list[int]) -> list[int]:
    """Drafts the target drew again, then the first draw that missed.

    ``samples[i]`` is the target draw after input ``i``. Input 0 is the token
    already emitted. A sample past the draft list is the bonus token.
    """
    if not samples:
        return []
    take = 0
    while take < len(drafts) and samples[take] == int(drafts[take]):
        take += 1
    if take < len(samples):
        return [int(item) for item in drafts[:take]] + [int(samples[take])]
    return [int(item) for item in drafts[:take]]


def _mtp_enabled(body: dict, selection) -> bool:
    raw = body.get("favlo:mtp", body.get("mtp"))
    if raw is None:
        return bool(getattr(selection, "mtp", False))
    if isinstance(raw, str):
        return raw.strip().lower() in {"1", "true", "on", "yes"}
    return bool(raw)


def _mtp_depth(body: dict, selection) -> int:
    raw = body.get("favlo:mtp_depth", body.get("mtp_depth"))
    if raw is None:
        raw = getattr(selection, "mtp_depth", 1)
    try:
        depth = int(raw)
    except (TypeError, ValueError):
        return 1
    return depth if depth > 0 else 1


def _sampler(selection, body: dict) -> dict:
    card = dict(sampler_for(selection))
    for field in (
        "temperature",
        "top_p",
        "top_k",
        "presence_penalty",
        "min_p",
        "repetition_penalty",
    ):
        if body.get(field) is not None:
            card[field] = body[field]

    def pick(field: str, cast, default=None):
        if field in card and card[field] is not None:
            return cast(card[field])
        return default

    drawn = {
        "temperature": pick("temperature", float),
        "presence": pick("presence_penalty", float),
        "top_k": pick("top_k", int),
        "top_p": pick("top_p", float),
        "min_p": pick("min_p", float, 0.0),
        "repetition_penalty": pick("repetition_penalty", float, 1.0),
    }
    return drawn


def _limit(body: dict, selection) -> int | None:
    """Request cap, otherwise the registry. None does not cap the completion."""
    for key in ("max_output_tokens", "max_tokens"):
        if key not in body or body[key] is None:
            continue
        counted = _count(body[key])
        if counted is not None:
            return counted
    return _count(getattr(selection, "max_tokens", None))


def _count(raw) -> int | None:
    if isinstance(raw, bool) or raw is None:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _stops(body: dict) -> list[str]:
    raw = body.get("stop") or []
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list):
        return []
    return [item for item in raw if isinstance(item, str) and item]


def _hit_stop(text: str, stops: list[str]) -> bool:
    return any(word in text for word in stops)


def _pieces(text: str) -> list[str]:
    if len(text) < 2:
        return [text] if text else []
    cut = len(text) // 2
    return [text[:cut], text[cut:]]


def _visible(text: str, stops: list[str]) -> str:
    """Reply text that can be sent. A partial stop word stays held back."""
    trimmed = _trim_stops(text, stops)
    if trimmed != text:
        return trimmed
    hold = 0
    for word in stops:
        if len(word) > 1:
            hold = max(hold, held_suffix(trimmed, word))
    return trimmed[:-hold] if hold else trimmed


def _trim_stops(text: str, stops: list[str]) -> str:
    cut = len(text)
    for word in stops:
        at = text.find(word)
        if at >= 0:
            cut = min(cut, at)
    return text[:cut]


_TOOL = re.compile(
    r"<tool_call>\s*<function=([^>\n]+)>\s*(.*?)</function>\s*</tool_call>",
    re.DOTALL,
)
_PARAM = re.compile(r"<parameter=([^>\n]+)>\s*(.*?)\s*</parameter>", re.DOTALL)


def _split(text: str) -> tuple[str, str, list[dict]]:
    reasoning = ""
    answer = text
    mark = "</think>"
    if mark in text:
        reasoning, _, answer = text.partition(mark)
        reasoning = reasoning.removeprefix("<think>").strip()
    calls: list[dict] = []
    visible = []
    cursor = 0
    for index, found in enumerate(_TOOL.finditer(answer)):
        visible.append(answer[cursor : found.start()])
        cursor = found.end()
        arguments = {
            key.strip(): value.strip()
            for key, value in _PARAM.findall(found.group(2))
        }
        call_id = f"call_{index}"
        calls.append(
            {
                "type": "function_call",
                "id": f"fc_{call_id}",
                "call_id": call_id,
                "name": found.group(1).strip(),
                "arguments": json.dumps(arguments, ensure_ascii=False),
                "status": "completed",
            }
        )
    visible.append(answer[cursor:])
    cleaned = "".join(visible).replace("<tool_call>", "").replace("</tool_call>", "").strip()
    return reasoning, cleaned, calls


def _write(
    reply,
    text: str,
    reasoning: str,
    calls: list[dict],
    model: str,
    body: dict,
    *,
    prompt_tokens: int,
    completion_tokens: int,
    prefill_seconds: float,
    decode_seconds: float,
    sampled_tokens: int,
    capped: bool,
    stream: bool,
    search: dict | None = None,
    cached: int = 0,
    loaded: bool = False,
) -> None:
    output: list[dict] = []
    if search is not None:
        output.append(search)
    reasoning_id = new_id("rs_")
    if reasoning:
        output.append(
            {
                "type": "reasoning",
                "id": reasoning_id,
                "status": "completed",
                "summary": [{"type": "summary_text", "text": reasoning}],
                "content": [{"type": "reasoning_text", "text": reasoning}],
                "encrypted_content": reasoning,
            }
        )
    for call in calls:
        output.append(call)
    if text or not calls:
        output.append(
            {
                "type": "message",
                "id": "msg_qwen4",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        )
    response = response_object(
        model=model,
        output=output,
        usage=_usage(prompt_tokens, completion_tokens, cached, loaded),
        body=body,
        status="incomplete" if capped else "completed",
        incomplete="max_output_tokens" if capped else None,
        response_id="resp_qwen4",
    )
    response["_chat_usage"] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "timings": {
            "prompt_n": max(prompt_tokens - cached, 0),
            "prompt_per_second": (
                max(prompt_tokens - cached, 0) / prefill_seconds if prefill_seconds > 0 else 0.0
            ),
            "predicted_n": sampled_tokens,
            "predicted_per_second": (
                sampled_tokens / decode_seconds if decode_seconds > 0 and sampled_tokens else 0.0
            ),
        },
    }
    if stream and hasattr(reply, "begin_events"):
        reply.begin_events()
        reply.event(
            {
                "type": "response.created",
                "response": {
                    "id": response["id"],
                    "object": "response",
                    "created_at": response["created_at"],
                    "status": "in_progress",
                    "model": model,
                    "output": [],
                },
            }
        )
        if reasoning:
            reasoning_index = 1 if search else 0
            reply.event(
                {
                    "type": "response.output_item.added",
                    "output_index": reasoning_index,
                    "item": {
                        "type": "reasoning",
                        "id": reasoning_id,
                        "status": "in_progress",
                        "summary": [],
                        "content": [],
                    },
                }
            )
            reply.event(
                {
                    "type": "response.reasoning_text.delta",
                    "content_index": 0,
                    "delta": reasoning,
                    "item_id": reasoning_id,
                    "output_index": reasoning_index,
                }
            )
            reply.event(
                {
                    "type": "response.output_item.done",
                    "output_index": reasoning_index,
                    "item": output[reasoning_index],
                }
            )
        message_index = len(calls) + (1 if reasoning else 0) + (1 if search else 0)
        if text and calls:
            for piece in _pieces(text):
                reply.event({"type": "response.output_text.delta", "delta": piece})
        elif text:
            reply.event(
                {
                    "type": "response.output_item.added",
                    "output_index": message_index,
                    "item": {
                        "type": "message",
                        "id": "msg_qwen4",
                        "role": "assistant",
                        "status": "in_progress",
                        "content": [],
                    },
                }
            )
            reply.event(
                {
                    "type": "response.content_part.added",
                    "content_index": 0,
                    "item_id": "msg_qwen4",
                    "output_index": message_index,
                    "part": {"type": "output_text", "text": "", "annotations": []},
                }
            )
            for piece in _pieces(text):
                reply.event(
                    {
                        "type": "response.output_text.delta",
                        "content_index": 0,
                        "delta": piece,
                        "item_id": "msg_qwen4",
                        "output_index": message_index,
                    }
                )
            reply.event(
                {
                    "type": "response.output_text.done",
                    "content_index": 0,
                    "item_id": "msg_qwen4",
                    "output_index": message_index,
                    "text": text,
                }
            )
            reply.event(
                {
                    "type": "response.content_part.done",
                    "content_index": 0,
                    "item_id": "msg_qwen4",
                    "output_index": message_index,
                    "part": {"type": "output_text", "text": text, "annotations": []},
                }
            )
            reply.event(
                {
                    "type": "response.output_item.done",
                    "output_index": message_index,
                    "item": output[-1],
                }
            )
        output_index = 1 if reasoning else 0
        for call in calls:
            opened = dict(call)
            opened["arguments"] = ""
            opened["status"] = "in_progress"
            reply.event(
                {"type": "response.output_item.added", "output_index": output_index, "item": opened}
            )
            arguments = str(call["arguments"])
            midpoint = max(len(arguments) // 2, 1)
            reply.event(
                {
                    "type": "response.function_call_arguments.delta",
                    "item_id": call["id"],
                    "output_index": output_index,
                    "call_id": call["call_id"],
                    "delta": arguments[:midpoint],
                }
            )
            reply.event(
                {
                    "type": "response.function_call_arguments.delta",
                    "item_id": call["id"],
                    "output_index": output_index,
                    "call_id": call["call_id"],
                    "delta": arguments[midpoint:],
                }
            )
            reply.event(
                {"type": "response.output_item.done", "output_index": output_index, "item": call}
            )
            output_index += 1
        reply.event({"type": "response.completed", "response": response})
        reply.done()
        return
    reply.json(200, response)


def _usage(prompt: int, completion: int, cached: int, loaded: bool) -> dict:
    usage = usage_object(prompt, completion, cached, 0)
    details = usage.get("input_tokens_details")
    if loaded and isinstance(details, dict) and not details.get("prefix_load_tokens"):
        details["prefix_load_tokens"] = cached
    return usage


def _keep_boundary(session, console, prompt: list[int]) -> None:
    """Store the prompt once its last token is on the device, and pin that file.

    A later turn that drops historical reasoning still matches this prefix.
    The pin keeps it when the reply file is written afterward.
    """
    session.note(list(prompt))
    path = _flush_prefix(session, console)
    if path is not None:
        session.store.pin(path)


def _keep_prefix(session, console, prompt: list[int], tokens: list[int]) -> None:
    """Write the applied tokens after the reply. Decode does not wait on the copy."""
    session.note(list(prompt) + list(tokens))
    _flush_prefix(session, console)


def _flush_prefix(session, console):
    try:
        path = session.flush()
    except OSError:
        if console is not None:
            console.note("prefix_store_failed", error="write failed")
        return None
    if path is not None and console is not None:
        console.note("prefix_store", tokens=len(session.tokens))
    return path


def _scratch(body: dict) -> str | None:
    raw = body.get("favlo:prefix_scratch")
    if isinstance(raw, str) and raw:
        return raw
    return None


def _budget(body: dict) -> int | None:
    raw = body.get("favlo:prefix_budget")
    if isinstance(raw, bool) or not isinstance(raw, int):
        return None
    return raw
