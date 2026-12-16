"""Chat segments for Qwen4. Control tokens stay single ids."""

from __future__ import annotations

import json
from pathlib import Path

from tokenizers import Tokenizer

_SPECIALS = (
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<tool_response>",
    "</tool_response>",
)
_IM_START = "<|im_start|>"
_IM_END = "<|im_end|>"
_THINK_O = "<think>"
_THINK_C = "</think>"
_TOOL_O = "<tool_call>"
_TOOL_C = "</tool_call>"
# Official efforts are xhigh, high, low, and off. The other names are the
# harness aliases: none is off, minimal is low, medium is high, max is xhigh.
_EFFORTS = {
    None: "high",
    "off": "off",
    "none": "off",
    "low": "low",
    "minimal": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "xhigh",
    "max": "xhigh",
}


def named_effort(name: str | None) -> str:
    """One official effort. An unknown name is high, the card default."""
    if not isinstance(name, str) or not name.strip():
        return "high"
    return _EFFORTS.get(name.strip().lower(), "high")


class Chat:
    def __init__(self, root: Path) -> None:
        path = _tokenizer_file(root)
        self.tokenizer = Tokenizer.from_file(str(path))
        self.ids = {text: self.tokenizer.token_to_id(text) for text in _SPECIALS}

    def encode(
        self,
        messages: list[dict],
        tools: list[dict] | None,
        *,
        effort: str,
        preserve_thinking: bool,
    ) -> list[int]:
        rendered = list(messages)
        if not preserve_thinking:
            last_user = max(
                (index for index, item in enumerate(rendered) if item.get("role") == "user"),
                default=-1,
            )
            for index, item in enumerate(rendered):
                if index < last_user and item.get("role") == "assistant":
                    item = dict(item)
                    item["reasoning"] = ""
                    item["reasoning_content"] = ""
                    rendered[index] = item
        name = named_effort(effort)
        rendered.insert(0, {"role": "system", "content": f"Reasoning effort is set to {name}."})
        if tools:
            rendered[0] = {
                "role": "system",
                "content": rendered[0]["content"] + "\n\n" + _tools_text(tools),
            }
        ids: list[int] = []
        for message in rendered:
            role = message.get("role") or "user"
            header = "user" if role == "tool" else role
            ids.extend(self.piece(f"{_IM_START}{header}\n", True))
            if role == "assistant":
                trace = message.get("reasoning") or message.get("reasoning_content") or ""
                ids.extend(self.piece(_THINK_O, True))
                ids.extend(self.piece(str(trace), False))
                ids.extend(self.piece(_THINK_C, True))
            if role == "tool":
                ids.extend(self.piece("<tool_response>\n", True))
            ids.extend(_content_ids_from(self, message.get("content")))
            for call in message.get("tool_calls") or []:
                ids.extend(self.piece(_call_text(call), True))
            if role == "tool":
                ids.extend(self.piece("\n</tool_response>", True))
            ids.extend(self.piece(f"{_IM_END}\n", True))
        ids.extend(self.piece(f"{_IM_START}assistant\n", True))
        ids.extend(self.piece(_THINK_O, True))
        if name == "off":
            ids.extend(self.piece(_THINK_C, True))
        return ids

    def piece(self, text: str, special: bool) -> list[int]:
        if not text:
            return []
        if not special:
            return list(self.tokenizer.encode(text).ids)
        ids: list[int] = []
        rest = text
        while rest:
            found = min(
                ((rest.find(token), token) for token in _SPECIALS if rest.find(token) >= 0),
                default=None,
            )
            if found is None:
                ids.extend(self.tokenizer.encode(rest).ids)
                break
            at, token = found
            if at > 0:
                ids.extend(self.tokenizer.encode(rest[:at]).ids)
            token_id = self.ids.get(token)
            if token_id is None:
                ids.extend(self.tokenizer.encode(token).ids)
            else:
                ids.append(int(token_id))
            rest = rest[at + len(token) :]
        return ids

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=False)


def _tokenizer_file(root: Path) -> Path:
    for name in ("tokenizer.json", "tokenizer-compat/tokenizer.json"):
        path = root / name
        if path.is_file():
            return path
    message = f"{root} has no tokenizer.json"
    raise FileNotFoundError(message)


def _is_image(part: dict) -> bool:
    kind = part.get("type")
    return kind in {"image", "image_url", "input_image"} or "image" in part or "image_url" in part


def _is_video(part: dict) -> bool:
    kind = part.get("type")
    return kind in {"video", "video_url", "input_video"} or "video_url" in part or "video" in part


def _content_ids_from(chat: Chat, content) -> list[int]:
    if content is None:
        return []
    if isinstance(content, str):
        return chat.piece(content, False)
    ids: list[int] = []
    for part in content:
        if isinstance(part, str):
            ids.extend(chat.piece(part, False))
            continue
        if not isinstance(part, dict):
            continue
        if _is_image(part):
            ids.extend(chat.piece("<|vision_start|><|image_pad|><|vision_end|>", True))
            continue
        if _is_video(part):
            ids.extend(chat.piece("<|vision_start|><|video_pad|><|vision_end|>", True))
            continue
        if part.get("type") in {None, "text", "input_text", "output_text"}:
            ids.extend(chat.piece(str(part.get("text") or ""), False))
    return ids


def _tools_text(tools: list[dict]) -> str:
    lines = [
        "# Tools",
        "",
        "You may call one or more functions to assist with the user query.",
        "",
        "You are provided with function signatures within <tools></tools> XML tags:",
        "<tools>",
    ]
    for tool in tools:
        lines.append(json.dumps(tool, ensure_ascii=False))
    lines.append("</tools>")
    lines.append("")
    lines.append("If you choose to call a function, use exactly this format:")
    lines.append(f"{_TOOL_O}")
    lines.append("<function={function-name}>")
    lines.append("<parameter={parameter-name}>")
    lines.append("{parameter-value}")
    lines.append("</parameter>")
    lines.append("</function>")
    lines.append(_TOOL_C)
    return "\n".join(lines)


def _call_text(call: dict) -> str:
    function = call.get("function") if isinstance(call.get("function"), dict) else call
    name = str(function.get("name") or "")
    arguments = function.get("arguments") or {}
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            arguments = {"raw": arguments}
    body = [f"{_TOOL_O}\n", f"<function={name}>\n"]
    for key, value in arguments.items():
        body.append(f"<parameter={key}>\n{value}\n</parameter>\n")
    body.append("</function>\n")
    body.append(_TOOL_C)
    return "".join(body)


_CHATS: dict[Path, Chat] = {}


def encode_chat(
    root: Path,
    messages: list[dict],
    tools,
    enable_thinking: bool,
    reasoning_effort: str | None = None,
    *,
    preserve_thinking: bool = True,
) -> list[int]:
    """Token ids for one chat. The tokenizer is loaded once per checkpoint.

    An omitted ``preserve_thinking`` keeps earlier traces, matching the
    checkpoint template.
    """
    chat = _CHATS.get(root)
    if chat is None:
        chat = Chat(root)
        _CHATS[root] = chat
    if reasoning_effort is None:
        reasoning_effort = "high" if enable_thinking else "none"
    effort = reasoning_effort
    return chat.encode(messages, tools, effort=effort, preserve_thinking=preserve_thinking)
