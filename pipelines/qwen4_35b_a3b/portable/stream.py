"""Deltas for one Responses stream, sent as the tokens are sampled."""

from __future__ import annotations

import json
import re
from typing import Any

from favlo.responses import new_id, response_object, usage_object

_TOOL_OPEN = "<tool_call>"
_TOOL_CLOSE = "</tool_call>"
_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"


def growth(shown: str, safe: str) -> str:
    """The suffix of ``safe`` that ``shown`` has not already sent.

    A decode that is not a prefix still sends the characters that changed,
    so one retokenized token does not hold the rest of the turn.
    """
    if safe.startswith(shown):
        return safe[len(shown) :]
    shared = 0
    limit = min(len(shown), len(safe))
    while shared < limit and shown[shared] == safe[shared]:
        shared += 1
    return safe[shared:]


_TRACE_FLOOR = 8


def trace_open(text: str) -> bool:
    """True when a thinking generation has no reasoning text yet."""
    body = text[len(_THINK_OPEN) :] if text.startswith(_THINK_OPEN) else text
    body = body.lstrip("\n")
    for marker in (_THINK_CLOSE, _TOOL_OPEN):
        keep = held_suffix(body, marker)
        if keep:
            body = body[:-keep]
    return not body.strip()


def suppress_trace(text: str, count: int) -> bool:
    """True while the think close and a tool call must stay out of the draw.

    The first tokens of a thinking turn are reasoning. The close, the tool
    call, and the stop tokens stay blocked until that floor is met and the
    text is not empty.
    """
    if count < _TRACE_FLOOR:
        return True
    return trace_open(text)


def held_suffix(text: str, marker: str) -> int:
    """Trailing characters of ``text`` that are a proper prefix of ``marker``."""
    limit = min(len(text), len(marker) - 1)
    for size in range(limit, 0, -1):
        if marker.startswith(text[-size:]):
            return size
    return 0


class Live:
    """One streamed response. Text and tool calls leave as soon as they are known."""

    def __init__(
        self,
        reply: Any,
        *,
        model: str,
        body: dict,
        search: dict | None,
        thinking: bool,
        tools: bool,
    ) -> None:
        self.reply = reply
        self.model = model
        self.body = body
        self.search = search
        self.thinking = thinking
        self.tools = tools
        self.cached = 0
        self.loaded = False
        self.reasoning_id = new_id("rs_")
        self.message_id = new_id("msg_")
        self.response_id = new_id("resp_")
        self._sequence = 0
        self._next = 1 if search is not None else 0
        self._mode = "reasoning" if thinking else "reply"
        self._held = ""
        self._in_call = False
        self._tool = ""
        self._phase = "seek_fn"
        self._index = 0
        self._json_open = False
        self._param = ""
        self._call_id = ""
        self._call_name = ""
        self._call_args = ""
        self._active_index = 0
        self.reasoning = ""
        self.answer = ""
        self.calls: list[dict] = []
        self._reasoning_index: int | None = None
        self._message_index: int | None = None
        self._reasoning_closed = False

    def open(self) -> None:
        self.reply.begin_events()
        shell = self._shell("in_progress", [])
        self._event({"type": "response.created", "response": shell})
        self._event({"type": "response.in_progress", "response": shell})
        if self.search is not None:
            added = {"type": "response.output_item.added", "output_index": 0, "item": self.search}
            done = {"type": "response.output_item.done", "output_index": 0, "item": self.search}
            self._event(added)
            self._event(done)

    def push(self, piece: str) -> None:
        if piece:
            self._emit_many(self._accept(piece))

    def finish(
        self,
        *,
        prompt_tokens: int,
        completion_tokens: int,
        prefill_seconds: float,
        decode_seconds: float,
        sampled_tokens: int,
        capped: bool,
    ) -> None:
        self._emit_many(self._flush())
        self._close_reasoning()
        self._close_message()
        output = self._output()
        response = self._shell(
            "incomplete" if capped else "completed",
            output,
            prompt_tokens,
            completion_tokens,
            cached=self.cached,
            loaded=self.loaded,
        )
        response["_chat_usage"] = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "timings": _timings(
                max(prompt_tokens - self.cached, 0),
                prefill_seconds,
                decode_seconds,
                sampled_tokens,
            ),
        }
        kind = "response.incomplete" if capped else "response.completed"
        self._event({"type": kind, "response": response})
        self.reply.done()

    def _shell(
        self,
        status: str,
        output: list[dict],
        prompt: int = 0,
        completion: int = 0,
        *,
        cached: int = 0,
        loaded: bool = False,
    ) -> dict:
        usage = usage_object(prompt, completion, cached, 0)
        details = usage.get("input_tokens_details")
        if loaded and isinstance(details, dict) and not details.get("prefix_load_tokens"):
            details["prefix_load_tokens"] = cached
        return response_object(
            model=self.model,
            output=output,
            usage=usage,
            body=self.body,
            status=status,
            incomplete="max_output_tokens" if status == "incomplete" else None,
            response_id=self.response_id,
        )

    def _output(self) -> list[dict]:
        output: list[dict] = []
        if self.search is not None:
            output.append(self.search)
        if self.reasoning:
            output.append(
                {
                    "type": "reasoning",
                    "id": self.reasoning_id,
                    "status": "completed",
                    "summary": [{"type": "summary_text", "text": self.reasoning}],
                    "content": [{"type": "reasoning_text", "text": self.reasoning}],
                    "encrypted_content": self.reasoning,
                }
            )
        output.extend(self.calls)
        if self.answer or not self.calls:
            output.append(
                {
                    "type": "message",
                    "id": self.message_id,
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": self.answer, "annotations": []}],
                }
            )
        return output

    def _event(self, payload: dict) -> None:
        payload["sequence_number"] = self._sequence
        self._sequence += 1
        self.reply.event(payload)

    def _emit_many(self, items: list[tuple[str, Any]]) -> None:
        for kind, payload in items:
            if kind == "reasoning":
                self._reasoning(str(payload))
            elif kind == "content":
                self._content(str(payload))
            elif kind == "tool_start":
                self._tool_start(payload)
            elif kind == "tool_args":
                self._tool_args(payload)

    def _reasoning(self, text: str) -> None:
        if not text:
            return
        self.reasoning += text
        if self._reasoning_index is None:
            self._reasoning_index = self._next
            self._next += 1
            self._event(
                {
                    "type": "response.output_item.added",
                    "output_index": self._reasoning_index,
                    "item": {
                        "type": "reasoning",
                        "id": self.reasoning_id,
                        "status": "in_progress",
                        "summary": [],
                        "content": [],
                    },
                }
            )
            self._event(
                {
                    "type": "response.content_part.added",
                    "content_index": 0,
                    "item_id": self.reasoning_id,
                    "output_index": self._reasoning_index,
                    "part": {"type": "reasoning_text", "text": ""},
                }
            )
        self._event(
            {
                "type": "response.reasoning_text.delta",
                "content_index": 0,
                "delta": text,
                "item_id": self.reasoning_id,
                "output_index": self._reasoning_index,
            }
        )

    def _content(self, text: str) -> None:
        if not text:
            return
        self._close_reasoning()
        self.answer += text
        if self._message_index is None:
            self._message_index = self._next
            self._next += 1
            self._event(
                {
                    "type": "response.output_item.added",
                    "output_index": self._message_index,
                    "item": {
                        "type": "message",
                        "id": self.message_id,
                        "role": "assistant",
                        "status": "in_progress",
                        "content": [],
                    },
                }
            )
            self._event(
                {
                    "type": "response.content_part.added",
                    "content_index": 0,
                    "item_id": self.message_id,
                    "output_index": self._message_index,
                    "part": {"type": "output_text", "text": "", "annotations": []},
                }
            )
        self._event(
            {
                "type": "response.output_text.delta",
                "content_index": 0,
                "delta": text,
                "item_id": self.message_id,
                "output_index": self._message_index,
            }
        )

    def _tool_start(self, payload: dict) -> None:
        self._close_reasoning()
        index = self._next
        self._next += 1
        self._active_index = index
        self._event(
            {
                "type": "response.output_item.added",
                "output_index": index,
                "item": {
                    "type": "function_call",
                    "id": f"fc_{payload['id']}",
                    "call_id": payload["id"],
                    "name": payload["name"],
                    "arguments": "",
                    "status": "in_progress",
                },
            }
        )

    def _tool_args(self, payload: dict) -> None:
        fragment = str(payload["arguments"])
        if fragment:
            self._event(
                {
                    "type": "response.function_call_arguments.delta",
                    "delta": fragment,
                    "item_id": f"fc_{payload['id']}",
                    "output_index": self._active_index,
                    "call_id": payload["id"],
                }
            )
        full = payload.get("full")
        if not isinstance(full, str):
            return
        self._event(
            {
                "type": "response.function_call_arguments.done",
                "arguments": full,
                "item_id": f"fc_{payload['id']}",
                "output_index": self._active_index,
                "call_id": payload["id"],
            }
        )
        call = {
            "type": "function_call",
            "id": f"fc_{payload['id']}",
            "call_id": payload["id"],
            "name": payload["name"],
            "arguments": full,
            "status": "completed",
        }
        self.calls.append(call)
        self._event(
            {
                "type": "response.output_item.done",
                "output_index": self._active_index,
                "item": call,
            }
        )

    def _close_reasoning(self) -> None:
        if self._reasoning_closed or self._reasoning_index is None:
            return
        self._reasoning_closed = True
        index = self._reasoning_index
        self._event(
            {
                "type": "response.reasoning_text.done",
                "content_index": 0,
                "item_id": self.reasoning_id,
                "output_index": index,
                "text": self.reasoning,
            }
        )
        self._event(
            {
                "type": "response.content_part.done",
                "content_index": 0,
                "item_id": self.reasoning_id,
                "output_index": index,
                "part": {"type": "reasoning_text", "text": self.reasoning},
            }
        )
        self._event(
            {
                "type": "response.output_item.done",
                "output_index": index,
                "item": {
                    "type": "reasoning",
                    "id": self.reasoning_id,
                    "status": "completed",
                    "summary": [{"type": "summary_text", "text": self.reasoning}],
                    "content": [{"type": "reasoning_text", "text": self.reasoning}],
                    "encrypted_content": self.reasoning,
                },
            }
        )

    def _close_message(self) -> None:
        if self._message_index is None:
            return
        index = self._message_index
        self._event(
            {
                "type": "response.output_text.done",
                "content_index": 0,
                "item_id": self.message_id,
                "output_index": index,
                "text": self.answer,
            }
        )
        self._event(
            {
                "type": "response.content_part.done",
                "content_index": 0,
                "item_id": self.message_id,
                "output_index": index,
                "part": {"type": "output_text", "text": self.answer, "annotations": []},
            }
        )
        self._event(
            {
                "type": "response.output_item.done",
                "output_index": index,
                "item": {
                    "type": "message",
                    "id": self.message_id,
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": self.answer, "annotations": []}],
                },
            }
        )

    def _accept(self, piece: str) -> list[tuple[str, Any]]:
        if self._in_call:
            return self._push_tool(piece) if self.tools else self._keep(piece)
        self._held += piece
        if self._mode == "reasoning":
            return self._push_reasoning()
        return self._push_reply()

    def _flush(self) -> list[tuple[str, Any]]:
        if self._in_call and self.tools:
            return self._finish_call()
        if self._in_call:
            xml = self._tool
            self._tool = ""
            self._in_call = False
            return [("content", xml)] if xml else []
        if not self._held:
            return []
        channel = "reasoning" if self._mode == "reasoning" else "content"
        emit = self._held
        self._held = ""
        return [(channel, emit)] if emit else []

    def _keep(self, piece: str) -> list[tuple[str, Any]]:
        self._tool += piece
        close = self._tool.find(_TOOL_CLOSE)
        if close < 0:
            return []
        xml = self._tool[: close + len(_TOOL_CLOSE)]
        rest = self._tool[close + len(_TOOL_CLOSE) :]
        self._tool = ""
        self._in_call = False
        out: list[tuple[str, Any]] = [("content", xml)]
        if rest:
            out.extend(self._accept(rest.lstrip("\n")))
        return out

    def _push_reasoning(self) -> list[tuple[str, Any]]:
        if not self.reasoning and _THINK_OPEN.startswith(self._held):
            return []
        if self._held.startswith(_THINK_OPEN):
            self._held = self._held[len(_THINK_OPEN) :]
            if self._held.startswith("\n"):
                self._held = self._held[1:]
        end_at = self._held.find(_THINK_CLOSE)
        tool_at = self._held.find(_TOOL_OPEN) if self.tools else -1
        if tool_at >= 0 and (end_at < 0 or tool_at < end_at):
            reasoning = self._held[:tool_at]
            rest = self._held[tool_at:]
            self._held = ""
            self._mode = "reply"
            out = [("reasoning", reasoning)] if reasoning else []
            out.extend(self._accept(rest))
            return out
        if end_at < 0:
            keep = max(held_suffix(self._held, _THINK_CLOSE), held_suffix(self._held, _TOOL_OPEN))
            emit = self._held[:-keep] if keep else self._held
            self._held = self._held[-keep:] if keep else ""
            return [("reasoning", emit)] if emit else []
        reasoning = self._held[:end_at]
        rest = self._held[end_at + len(_THINK_CLOSE) :]
        self._held = ""
        self._mode = "reply"
        out = [("reasoning", reasoning)] if reasoning else []
        if rest.lstrip("\n"):
            out.extend(self._accept(rest.lstrip("\n")))
        return out

    def _push_reply(self) -> list[tuple[str, Any]]:
        at = self._held.find(_TOOL_OPEN)
        if at >= 0 and self.tools:
            emit = self._held[:at]
            rest = self._held[at + len(_TOOL_OPEN) :]
            self._held = ""
            self._in_call = True
            self._tool = ""
            self._phase = "seek_fn"
            out = [("content", emit)] if emit else []
            out.extend(self._push_tool(rest))
            return out
        if at >= 0 and not self.tools:
            return self._keep_open()
        keep = held_suffix(self._held, _TOOL_OPEN)
        emit = self._held[:-keep] if keep else self._held
        self._held = self._held[-keep:] if keep else ""
        return [("content", emit)] if emit else []

    def _keep_open(self) -> list[tuple[str, Any]]:
        at = self._held.find(_TOOL_OPEN)
        emit = self._held[:at]
        rest = self._held[at:]
        self._held = ""
        self._in_call = True
        self._tool = rest
        out = [("content", emit)] if emit else []
        return out

    def _push_tool(self, piece: str) -> list[tuple[str, Any]]:
        self._tool += piece
        out: list[tuple[str, Any]] = []
        while self._in_call:
            if self._phase == "seek_fn":
                match = re.search(r"<function=([^\n>]+)>", self._tool)
                if match is None:
                    break
                self._call_name = match.group(1).strip()
                self._call_id = f"call_{self._index}"
                self._call_args = ""
                self._json_open = False
                self._tool = self._tool[match.end() :]
                out.append(("tool_start", {"id": self._call_id, "name": self._call_name}))
                self._phase = "seek_param"
                continue
            if self._phase == "in_value":
                end = self._tool.find("</parameter>")
                if end < 0:
                    break
                value = self._parameter_body(self._tool[:end])
                self._tool = self._tool[end + len("</parameter>") :]
                out.append(
                    (
                        "tool_args",
                        {
                            "id": self._call_id,
                            "name": self._call_name,
                            "arguments": self._param_fragment(self._param, value),
                        },
                    )
                )
                self._phase = "seek_param"
                continue
            param = re.search(r"<parameter=([^\n>]+)>", self._tool)
            close = self._tool.find(_TOOL_CLOSE)
            if param is not None and (close < 0 or param.start() < close):
                self._param = param.group(1).strip()
                self._tool = self._tool[param.end() :]
                self._phase = "in_value"
                continue
            if close < 0:
                break
            out.extend(self._close_call())
        return out

    def _finish_call(self) -> list[tuple[str, Any]]:
        out: list[tuple[str, Any]] = []
        if self._phase == "in_value" and self._tool:
            body = self._parameter_body(self._tool)
            out.append(
                (
                    "tool_args",
                    {
                        "id": self._call_id,
                        "name": self._call_name,
                        "arguments": self._param_fragment(self._param, body),
                    },
                )
            )
            self._tool = ""
        if self._phase != "seek_fn":
            out.extend(self._close_call())
        self._in_call = False
        self._tool = ""
        return out

    def _close_call(self) -> list[tuple[str, Any]]:
        fragment = "}" if self._json_open else "{}"
        full = self._call_args + fragment
        self._json_open = False
        call_id = self._call_id
        name = self._call_name
        self._index += 1
        self._phase = "seek_fn"
        end = self._tool.find(_TOOL_CLOSE)
        rest = self._tool[end + len(_TOOL_CLOSE) :] if end >= 0 else ""
        self._tool = ""
        self._in_call = False
        out: list[tuple[str, Any]] = [
            (
                "tool_args",
                {"id": call_id, "name": name, "arguments": fragment, "full": full},
            )
        ]
        if rest.strip():
            out.extend(self._accept(rest.lstrip("\n")))
        return out

    def _parameter_body(self, value: str) -> str:
        return value.strip()

    def _param_fragment(self, name: str, value: str) -> str:
        body = json.dumps(name) + ": " + json.dumps(_parameter_value(value))
        if self._json_open:
            fragment = ", " + body
        else:
            self._json_open = True
            fragment = "{" + body
        self._call_args += fragment
        return fragment


def _timings(prompt: int, prefill: float, decode: float, sampled: int) -> dict:
    prompt_rate = prompt / prefill if prefill > 0 else 0.0
    decode_rate = sampled / decode if decode > 0 and sampled else 0.0
    return {
        "prompt_n": prompt,
        "prompt_per_second": prompt_rate,
        "predicted_n": sampled,
        "predicted_per_second": decode_rate,
    }


def _parameter_value(value: str) -> Any:
    stripped = value.strip()
    if stripped[:1] in "[{":
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return value
    if stripped in {"true", "false", "null"}:
        return json.loads(stripped)
    if re.fullmatch(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?", stripped):
        return json.loads(stripped)
    return value
