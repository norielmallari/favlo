"""Listener shells for chat and embeddings. They do not open a device."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from favlo.embeddings_pipeline import EmbeddingsPipeline
from favlo.language_pipeline import LanguagePipeline
from favlo.media_pipeline import MediaPipeline
from favlo.pipeline import ClientClosed, Pipeline


class _Reply:
    def __init__(self, stopped: bool = False) -> None:
        self.stopped = stopped
        self.status = 0
        self.payload: dict[str, object] | None = None

    def json(self, status: int, payload: dict[str, object]) -> None:
        self.status = status
        self.payload = payload


def test_media_pipeline_extends_the_daemon_base() -> None:
    assert issubclass(MediaPipeline, Pipeline)
    assert issubclass(LanguagePipeline, Pipeline)
    assert issubclass(EmbeddingsPipeline, Pipeline)


def test_a_closed_client_clears_stop_and_does_not_fail() -> None:
    notes: list[str] = []

    class Pipe(LanguagePipeline):
        def handle_responses(self, reply, runtime, body, selection, args, state) -> None:
            del reply, body, selection, args, state
            raise ClientClosed()

        def on_disconnect(self, runtime) -> None:
            notes.append("closed")
            super().on_disconnect(runtime)

        def main(self, argv):
            del argv
            return 0

        def open_runtime(self, path, **kwargs):
            del path, kwargs
            raise RuntimeError("unused")

    runtime = SimpleNamespace(_stop=True, _status=notes.append)
    Pipe().handle(_Reply(), runtime, {}, None, None, {})
    assert runtime._stop is None
    assert notes == ["closed", "client closed"]


def test_an_unrelated_oserror_propagates_and_clears_stop() -> None:
    class Pipe(LanguagePipeline):
        def handle_responses(self, reply, runtime, body, selection, args, state) -> None:
            del reply, runtime, body, selection, args, state
            raise OSError("disk")

        def main(self, argv):
            del argv
            return 0

        def open_runtime(self, path, **kwargs):
            del path, kwargs
            raise RuntimeError("unused")

    runtime = SimpleNamespace(_stop=True)
    with pytest.raises(OSError, match="disk"):
        Pipe().handle(_Reply(), runtime, {}, None, None, {})
    assert runtime._stop is None


def test_a_named_oserror_can_count_as_the_client() -> None:
    class Pipe(LanguagePipeline):
        def handle_responses(self, reply, runtime, body, selection, args, state) -> None:
            del reply, runtime, body, selection, args, state
            raise OSError("client closed")

        def client_closed(self, exc: OSError) -> bool:
            return str(exc) == "client closed"

        def main(self, argv):
            del argv
            return 0

        def open_runtime(self, path, **kwargs):
            del path, kwargs
            raise RuntimeError("unused")

    runtime = SimpleNamespace(_stop=True, _status=lambda _message: None)
    Pipe().handle(_Reply(), runtime, {}, None, None, {})
    assert runtime._stop is None


def test_qwen38_27b_on_open_resets_halted() -> None:
    from qwen38_27b.portable.chat import Pipeline

    runtime = SimpleNamespace(_halted=True, _stop=True)
    Pipeline().on_open(runtime, _Reply(stopped=False), None)
    assert runtime._halted is False
    assert runtime._stop is False


def test_qwen36_treats_only_the_client_message_as_closed() -> None:
    from qwen36_35b_a3b.portable.chat import Pipeline

    pipe = Pipeline()
    assert pipe.client_closed(OSError("client closed"))
    assert not pipe.client_closed(OSError("disk"))


def _embed_pipe(embed):
    class Pipe(EmbeddingsPipeline):
        def embed(self, runtime, text):
            return embed(runtime, text)

        def main(self, argv):
            del argv
            return 0

        def open_runtime(self, path, **kwargs):
            del path, kwargs
            raise RuntimeError("unused")

    return Pipe()


def test_a_blank_embedding_is_a_400() -> None:
    def embed(runtime, text):
        del runtime, text
        raise AssertionError("embed")

    reply = _Reply()
    _embed_pipe(embed).handle(reply, None, {"input": "  "}, None, None, {})
    assert reply.status == 400
    error = reply.payload["error"]
    assert error["message"] == "input must be a non-empty string or array of strings"
    assert error["param"] == "input"
    assert error["code"] is None


def test_an_embed_value_error_is_a_400_without_a_param() -> None:
    def embed(runtime, text):
        del runtime, text
        raise ValueError("too long")

    reply = _Reply()
    _embed_pipe(embed).handle(reply, None, {"input": "hello"}, None, None, {})
    error = reply.payload["error"]
    assert error["message"] == "too long"
    assert error["param"] is None


def test_an_embedding_reply_uses_the_selection_id() -> None:
    def embed(runtime, text):
        del runtime
        return [float(len(text))], 3

    reply = _Reply()
    selection = SimpleNamespace(requested_id="bge-m3-int8")
    _embed_pipe(embed).handle(reply, None, {"input": "hello", "model": "other"}, selection, None, {})
    assert reply.payload["model"] == "bge-m3-int8"
    assert reply.payload["data"][0]["embedding"] == [5.0]
    assert reply.payload["usage"] == {"prompt_tokens": 3, "total_tokens": 3}


def test_an_embedding_array_returns_one_object_per_string() -> None:
    def embed(runtime, text):
        del runtime
        return [float(len(text))], len(text)

    reply = _Reply()
    _embed_pipe(embed).handle(reply, None, {"input": ["ab", "cde"]}, None, None, {})
    assert reply.payload["data"][0]["embedding"] == [2.0]
    assert reply.payload["data"][1]["embedding"] == [3.0]
    assert reply.payload["data"][1]["index"] == 1
    assert reply.payload["usage"] == {"prompt_tokens": 5, "total_tokens": 5}


def test_an_embedding_without_a_selection_has_an_empty_model() -> None:
    def embed(runtime, text):
        del runtime, text
        return [1.0], 2

    reply = _Reply()
    _embed_pipe(embed).handle(reply, None, {"input": "hello", "model": "other"}, None, None, {})
    assert reply.payload["model"] == ""


def test_has_vision_defaults_to_false_and_refuses_a_still() -> None:
    class Pipe(LanguagePipeline):
        def handle_responses(self, reply, runtime, body, selection, args, state) -> None:
            del reply, runtime, body, selection, args, state
            raise AssertionError("vision host work ran")

        def main(self, argv):
            del argv
            return 0

        def open_runtime(self, path, **kwargs):
            del path, kwargs
            raise RuntimeError("unused")

    assert Pipe().has_vision() is False
    reply = _Reply()
    runtime = SimpleNamespace(_stop=True)
    body = {"input": [{"type": "input_image", "image_url": "file:///still.png"}]}
    Pipe().handle(reply, runtime, body, None, None, {})
    assert reply.status == 400
    assert reply.payload["error"]["message"] == "this model does not accept images"
    assert runtime._stop is None


def test_has_vision_defaults_to_false_and_refuses_a_video() -> None:
    class Pipe(LanguagePipeline):
        def handle_responses(self, reply, runtime, body, selection, args, state) -> None:
            del reply, runtime, body, selection, args, state
            raise AssertionError("vision host work ran")

        def main(self, argv):
            del argv
            return 0

        def open_runtime(self, path, **kwargs):
            del path, kwargs
            raise RuntimeError("unused")

    reply = _Reply()
    runtime = SimpleNamespace(_stop=True)
    body = {"input": [{"type": "input_video", "video_url": "data:video/mp4;base64,aaaa"}]}
    Pipe().handle(reply, runtime, body, None, None, {})
    assert reply.status == 400
    assert reply.payload["error"]["message"] == "this model does not accept video"
    assert runtime._stop is None


def test_has_vision_lets_a_still_reach_the_pipeline() -> None:
    seen: list[dict] = []

    class Pipe(LanguagePipeline):
        def has_vision(self) -> bool:
            return True

        def handle_responses(self, reply, runtime, body, selection, args, state) -> None:
            del reply, runtime, selection, args, state
            seen.append(body)

        def main(self, argv):
            del argv
            return 0

        def open_runtime(self, path, **kwargs):
            del path, kwargs
            raise RuntimeError("unused")

    reply = _Reply()
    runtime = SimpleNamespace(_stop=True)
    body = {
        "store": False,
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "look"},
                    {"type": "input_image", "image_url": "file:///still.png"},
                ],
            }
        ],
    }
    Pipe().handle(reply, runtime, body, None, None, {})
    assert seen and seen[0]["input"][0]["content"][1]["type"] == "input_image"
    assert runtime._stop is None


def test_vision_cache_round_trip(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np

    from favlo import vision_cache

    monkeypatch.setattr(vision_cache, "cache_dir", lambda pipeline: tmp_path / pipeline)
    path = vision_cache.cache_path("qwen36_35b_a3b", "record", b"digest", 1, 2)
    rows = np.ones((2, 3), dtype=np.float32)
    vision_cache.store_cache(
        path, {"embedded": rows, "grid_h": np.int32(2), "grid_w": np.int32(3)}
    )
    loaded = vision_cache.load_cache(path)
    assert loaded is not None
    assert loaded["embedded"].shape == (2, 3)
    assert int(loaded["grid_h"]) == 2
