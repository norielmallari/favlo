"""Chat Completions is a thin Responses translation."""

from __future__ import annotations

from favlo.reply import MemoryReply
from favlo.responses import (
    ChatWire,
    ResponseWire,
    apply_effort_alias,
    chat_to_responses,
    prepare_request,
    response_to_chat,
    template_messages,
)


def test_chat_forwards_min_p_and_repetition_penalty() -> None:
    translated = chat_to_responses(
        {
            "model": "example-model",
            "messages": [{"role": "user", "content": "hi"}],
            "min_p": 0.05,
            "repetition_penalty": 1.05,
        }
    )
    assert translated["min_p"] == 0.05
    assert translated["repetition_penalty"] == 1.05


def test_wires_expose_started_and_payload() -> None:
    for wire_cls in (ChatWire, ResponseWire):
        inner = MemoryReply(model_id="example-model")
        wire = wire_cls(inner)
        assert wire.started is False
        assert wire.payload == {}
        inner.begin_events()
        assert wire.started is True
        inner.json(200, {"ok": True})
        assert wire.payload == {"ok": True}


def test_chat_reasoning_content_becomes_a_reasoning_item() -> None:
    translated = chat_to_responses(
        {
            "model": "example-model",
            "messages": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": "hello",
                    "reasoning_content": "plan the greeting",
                },
                {"role": "user", "content": "again"},
            ],
            "preserve_thinking": True,
            "stream": True,
        }
    )
    assert translated["preserve_thinking"] is True
    assert translated["stream"] is True
    assert [item.get("type") for item in translated["input"]] == [
        "message",
        "reasoning",
        "message",
        "message",
    ]
    assert translated["input"][1] == {
        "type": "reasoning",
        "content": [{"type": "reasoning_text", "text": "plan the greeting"}],
    }
    messages, saw = template_messages(translated)
    assert saw is True
    assert messages[1]["reasoning_content"] == "plan the greeting"
    assert messages[1]["content"] == "hello"


def test_chat_tool_call_keeps_reasoning_ahead_of_the_call() -> None:
    translated = chat_to_responses(
        {
            "messages": [
                {"role": "user", "content": "read"},
                {
                    "role": "assistant",
                    "content": None,
                    "reasoning_content": "look",
                    "tool_calls": [
                        {
                            "id": "call_0",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": '{"path":"ledger.py"}',
                            },
                        }
                    ],
                },
            ]
        }
    )
    kinds = [item.get("type") for item in translated["input"]]
    assert kinds == ["message", "reasoning", "function_call"]
    messages, saw = template_messages(translated)
    assert saw is True
    assert messages[1]["reasoning_content"] == "look"
    assert messages[1]["tool_calls"][0]["function"]["name"] == "read_file"


def test_response_to_chat_round_trips_reasoning() -> None:
    chat = response_to_chat(
        {
            "id": "resp_1",
            "object": "response",
            "created_at": 1,
            "model": "example-model",
            "output": [
                {
                    "type": "reasoning",
                    "content": [{"type": "reasoning_text", "text": "plan"}],
                },
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "done"}],
                },
            ],
            "usage": {"input_tokens": 3, "output_tokens": 2},
        }
    )
    message = chat["choices"][0]["message"]
    assert message["reasoning_content"] == "plan"
    assert message["content"] == "done"
    again = chat_to_responses(
        {
            "messages": [
                {"role": "user", "content": "go"},
                message,
            ]
        }
    )
    assert again["input"][1]["type"] == "reasoning"
    assert again["input"][1]["content"][0]["text"] == "plan"


def test_chat_effort_fields_map_onto_reasoning() -> None:
    by_effort = chat_to_responses(
        {"messages": [{"role": "user", "content": "x"}], "reasoning_effort": "high"}
    )
    assert by_effort["reasoning"] == {"effort": "high"}
    by_flag = chat_to_responses(
        {"messages": [{"role": "user", "content": "x"}], "enable_thinking": False}
    )
    assert by_flag["reasoning"] == {"effort": "none"}
    by_body = chat_to_responses(
        {
            "messages": [{"role": "user", "content": "x"}],
            "reasoning": {"effort": "medium"},
        }
    )
    assert by_body["reasoning"] == {"effort": "medium"}
    by_off = chat_to_responses(
        {"messages": [{"role": "user", "content": "x"}], "reasoning_effort": "off"}
    )
    assert by_off["reasoning"] == {"effort": "none"}
    by_off_body = chat_to_responses(
        {
            "messages": [{"role": "user", "content": "x"}],
            "reasoning": {"effort": "off"},
        }
    )
    assert by_off_body["reasoning"] == {"effort": "none"}


def test_responses_effort_off_becomes_none() -> None:
    body = {"reasoning": {"effort": "off"}}
    apply_effort_alias(body)
    assert body["reasoning"] == {"effort": "none"}
    prepared = prepare_request({"input": "x", "reasoning": {"effort": "OFF"}}, None)
    assert prepared["reasoning"] == {"effort": "none"}


def test_chat_prefix_fields_stay_on_the_responses_body() -> None:
    translated = chat_to_responses(
        {
            "messages": [{"role": "user", "content": "x"}],
            "favlo:prefix_budget": 1,
            "favlo:prefix_scratch": "file-agent-evict",
        }
    )
    assert translated["favlo:prefix_budget"] == 1
    assert translated["favlo:prefix_scratch"] == "file-agent-evict"


def test_chat_video_becomes_an_input_video() -> None:
    translated = chat_to_responses(
        {
            "model": "example-model",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "watch"},
                        {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,aaaa", "fps": 2}},
                    ],
                }
            ],
        }
    )
    messages, _saw = template_messages(translated)
    part = messages[0]["content"][1]
    assert part["type"] == "input_video"
    assert part["video_url"] == "data:video/mp4;base64,aaaa"
    assert part["fps"] == 2
