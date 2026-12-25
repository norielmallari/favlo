"""Child preempt delivery. No GPU."""

from __future__ import annotations

import json
import os
import threading
import time
from types import SimpleNamespace

from favlo.pipeline_worker import PipelineChild, _call


class _Saw:
    def __init__(self) -> None:
        self.flags: list[bool] = []

    def handle_image(self, reply, runtime, body, selection, args, state) -> None:
        del runtime, body, selection, args
        self.flags.append(bool(state["preempt"].is_set()))
        reply.json(200, {"status": "in_progress"})


class _Proto:
    def write(self, blob: bytes) -> None:
        del blob


def _control() -> dict[str, threading.Event]:
    return {
        "preempt": threading.Event(),
        "cancel": threading.Event(),
        "disconnect": threading.Event(),
        "halt": threading.Event(),
    }


class _ChatSaw:
    def __init__(self) -> None:
        self.stopped = False

    def handle_responses(self, reply, runtime, body, selection, args, state) -> None:
        del runtime, body, selection, args, state
        self.stopped = bool(reply.stopped())
        reply.json(200, {"id": "chat", "choices": []})


def test_a_clean_exit_waits_for_the_pages_taken_while_resident(monkeypatch) -> None:
    seen: dict[str, object] = {}

    class _Ledger:
        def confirm_released(self, before: int, nbytes: int, timeout: float | None = None) -> bool:
            seen["before"] = before
            seen["nbytes"] = nbytes
            seen["timeout"] = timeout
            return True

        def forget(self, owners: object) -> None:
            seen["owners"] = owners

        def drop_child(self, key: int) -> None:
            seen["dropped"] = key

        def note_returning(self, nbytes: int) -> None:
            seen["returning"] = nbytes

    monkeypatch.setattr("favlo.memory.memory", _Ledger())
    child = PipelineChild(SimpleNamespace(), None)
    child._proc = SimpleNamespace(returncode=0)
    child._baseline = 40_000_000_000
    child._while_resident = 16_000_000_000
    child._release_from = 50_000
    child._held = 30_000_000_000
    child.counts = {"chat": 30_000_000_000}
    child._forget()
    assert seen["before"] == 16_000_000_000
    assert seen["nbytes"] == 24_000_000_000
    assert seen["timeout"] is None
    assert seen["owners"] == ("chat",)
    assert seen["dropped"] == id(child)
    assert "returning" not in seen


def test_a_short_reclaim_still_drops_the_owners(monkeypatch) -> None:
    seen: dict[str, object] = {}
    lines: list[str] = []

    class _Ledger:
        def confirm_released(self, before: int, nbytes: int, timeout: float | None = None) -> bool:
            del before, nbytes, timeout
            return False

        def forget(self, owners: object) -> None:
            seen["owners"] = owners

        def drop_child(self, key: int) -> None:
            seen["dropped"] = key

        def note_shortfall(self, before: int, nbytes: int) -> int:
            seen["shortfall"] = (before, nbytes)
            return nbytes

    monkeypatch.setattr("favlo.memory.memory", _Ledger())
    monkeypatch.setattr("favlo.pipeline_worker._log_line", lines.append)
    child = PipelineChild(SimpleNamespace(), None)
    child._proc = SimpleNamespace(returncode=0)
    child._baseline = 40_000_000_000
    child._while_resident = 16_000_000_000
    child._release_from = 50_000
    child._held = 30_000_000_000
    child.counts = {"chat": 30_000_000_000}
    child._forget()
    assert seen["owners"] == ("chat",)
    assert seen["shortfall"] == (16_000_000_000, 24_000_000_000)
    assert seen["dropped"] == id(child)
    assert lines == ["reclaimable pages stopped short"]


def test_a_disconnected_chat_is_stopped_before_it_streams() -> None:
    module = _ChatSaw()
    _call(
        _Proto(),
        object(),
        module,
        SimpleNamespace(),
        None,
        {"kind": "responses", "body": {}, "disconnect": True},
        _control(),
        False,
        None,
    )
    assert module.stopped is True


def test_a_call_uses_the_request_selection() -> None:
    from favlo.pipeline_worker import _selection_from_raw, _selection_payload
    from favlo.reply import MemoryReply

    seen: list[tuple[str | None, str | None]] = []

    class _SawSelection:
        def handle_responses(self, reply, runtime, body, selection, args, state) -> None:
            del runtime, body, args, state
            seen.append((selection.requested_id, selection.reasoning_effort))
            reply.json(200, {"id": "chat", "choices": []})

    opened = _selection_from_raw(
        {
            "folder": "example-model",
            "path": "example-model",
            "pipeline": "example",
            "requested_id": "example-model:thinking",
            "variant": "thinking",
            "reasoning_effort": "high",
        }
    )
    called = _selection_payload(
        _selection_from_raw(
            {
                "folder": "example-model",
                "path": "example-model",
                "pipeline": "example",
                "alias": "example-model",
                "requested_id": "example-model:instruct",
                "parent": "example-model",
                "variant": "instruct",
                "sampling": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5},
                "kv_cache": "half",
                "default_variant": "thinking",
                "runtime": "portable",
                "reasoning_effort": "off",
            }
        )
    )
    raw = called
    call_selection = _selection_from_raw(raw) if isinstance(raw, dict) else opened
    _call(
        _Proto(),
        object(),
        _SawSelection(),
        call_selection,
        None,
        {"kind": "responses", "body": {}, "selection": called},
        _control(),
        False,
        None,
    )
    assert seen == [("example-model:instruct", "off")]

    sent: list[dict] = []
    child = PipelineChild(opened, None)
    child._proc = SimpleNamespace(poll=lambda: None)
    child._send = sent.append
    child._next = lambda _wanted: {"op": "result", "status": 200, "payload": {"status": "completed"}}
    child.call(
        "responses",
        MemoryReply(),
        {},
        {},
        selection=_selection_from_raw(called),
    )
    assert sent[0]["selection"]["requested_id"] == "example-model:instruct"
    assert sent[0]["selection"]["reasoning_effort"] == "off"


def test_a_call_keeps_preempt_set_after_the_child_clears_flags() -> None:
    module = _Saw()
    control = _control()
    control["preempt"].set()
    _call(
        _Proto(),
        object(),
        module,
        SimpleNamespace(),
        None,
        {"kind": "image", "body": {}, "preempt": True},
        control,
        False,
        None,
    )
    assert module.flags == [True]
    _call(
        _Proto(),
        object(),
        module,
        SimpleNamespace(),
        None,
        {"kind": "image", "body": {}, "preempt": False},
        control,
        False,
        None,
    )
    assert module.flags == [True, False]


def test_the_watcher_signals_preempt_while_it_stays_set() -> None:
    child = PipelineChild.__new__(PipelineChild)
    child._write_lock = threading.Lock()
    read_fd, write_fd = os.pipe()
    os.set_blocking(read_fd, False)
    child._control = write_fd
    state = {"preempt": threading.Event()}
    state["preempt"].set()
    stop = threading.Event()
    reply = SimpleNamespace(stopped=None)
    watcher = threading.Thread(target=child._watch, args=(reply, state, stop))
    watcher.start()
    time.sleep(0.2)
    stop.set()
    watcher.join(2)
    os.close(write_fd)
    chunks: list[bytes] = []
    while True:
        try:
            blob = os.read(read_fd, 4096)
        except BlockingIOError:
            break
        if not blob:
            break
        chunks.append(blob)
    os.close(read_fd)
    names = [
        json.loads(line)["name"]
        for line in b"".join(chunks).decode().splitlines()
        if line
    ]
    assert names.count("preempt") >= 2


def test_a_daemon_stop_is_not_a_pipeline_crash(monkeypatch) -> None:
    seen: list[str] = []
    child = PipelineChild(SimpleNamespace(), None)
    child._proc = SimpleNamespace(wait=lambda: 0, pid=7)
    child.on_crash = lambda: seen.append("crash")
    monkeypatch.setattr(child, "_forget", lambda: None)
    child.expect_exit()
    child._reap()
    assert seen == []
    assert child._shut is True


def test_an_unexpected_exit_still_reports_a_crash(monkeypatch) -> None:
    seen: list[str] = []
    child = PipelineChild(SimpleNamespace(), None)
    child._proc = SimpleNamespace(wait=lambda: 1, pid=8)
    child.on_crash = lambda: seen.append("crash")
    monkeypatch.setattr(child, "_forget", lambda: None)
    child._reap()
    assert seen == ["crash"]


def test_forward_signal_marks_the_child_before_the_process_exits(monkeypatch) -> None:
    from favlo.pipeline_worker import _CHILDREN, _CHILD_PIDS, forward_signal

    child = PipelineChild(SimpleNamespace(), None)
    sent: list[tuple[int, int]] = []
    monkeypatch.setattr("favlo.pipeline_worker.os.kill", lambda pid, sig: sent.append((pid, sig)))
    _CHILDREN.add(child)
    _CHILD_PIDS.add(4242)
    try:
        forward_signal(15)
        assert child._expect_exit is True
        assert sent == [(4242, 15)]
    finally:
        _CHILDREN.discard(child)
        _CHILD_PIDS.discard(4242)
