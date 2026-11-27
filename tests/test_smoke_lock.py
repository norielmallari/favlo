"""The smoke lock closes an idle serve and leaves the process up."""

import json
import os
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from favlo.smoke_lock import (
    acquire,
    attach,
    clear_hold,
    hold,
    main,
    owner_pid,
    release,
    run,
    unload_if_changed,
)


class _Scripted(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    status = 200
    closed = "example-model"

    def log_message(self, fmt: str, *args) -> None:
        del fmt, args

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0") or "0")
        self.rfile.read(length)
        if self.path == "/v1/release" and self.status == 200:
            body = json.dumps({"released": True, "closed": self.closed}).encode()
            code = 200
        elif self.path == "/v1/resume":
            body = json.dumps({"resumed": True}).encode()
            code = 200
        else:
            body = json.dumps({"error": {"message": "a request is open", "type": "busy"}}).encode()
            code = 409
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _serve(status: int) -> tuple[ThreadingHTTPServer, int]:
    _Scripted.status = status
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Scripted)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, int(server.server_address[1])


def test_acquire_closes_an_idle_model(tmp_path: Path, capsys) -> None:
    server, port = _serve(200)
    try:
        code = acquire(
            root=tmp_path,
            pipeline="qwen36_35b_a3b",
            command="smoke",
            port=port,
            pid=os.getpid(),
        )
    finally:
        server.shutdown()
        server.server_close()
    text = capsys.readouterr().out
    assert code == 0
    assert "released example-model" in text
    body = json.loads((tmp_path / "artifacts" / "pipeline-test.lock").read_text())
    assert body == {"pipeline": "qwen36_35b_a3b", "pid": os.getpid(), "command": "smoke"}


def test_acquire_leaves_the_lock_when_a_request_is_open(tmp_path: Path) -> None:
    server, port = _serve(409)
    try:
        code = acquire(
            root=tmp_path,
            pipeline="qwen36_35b_a3b",
            command="smoke",
            port=port,
            pid=os.getpid(),
        )
    finally:
        server.shutdown()
        server.server_close()
    assert code == 2
    assert not (tmp_path / "artifacts" / "pipeline-test.lock").exists()


def test_acquire_holds_the_lock_when_serve_is_down(tmp_path: Path) -> None:
    code = acquire(
        root=tmp_path,
        pipeline="qwen38_27b",
        command="kernels",
        port=1,
        pid=os.getpid(),
    )
    assert code == 0
    assert (tmp_path / "artifacts" / "pipeline-test.lock").is_file()


def test_clear_hold_leaves_the_lock_file(tmp_path: Path) -> None:
    path = tmp_path / "artifacts" / "pipeline-test.lock"
    path.parent.mkdir()
    path.write_text(json.dumps({"pipeline": "qwen38_27b", "pid": os.getpid(), "command": "smoke"}))
    server, port = _serve(200)
    try:
        code = clear_hold(port=port, pid=os.getpid())
    finally:
        server.shutdown()
        server.server_close()
    assert code == 0
    assert path.is_file()


def test_release_removes_only_this_pid(tmp_path: Path) -> None:
    path = tmp_path / "artifacts" / "pipeline-test.lock"
    path.parent.mkdir()
    path.write_text(json.dumps({"pipeline": "qwen38_27b", "pid": os.getpid(), "command": "smoke"}))
    server, port = _serve(200)
    try:
        code = release(root=tmp_path, port=port, pid=os.getpid())
    finally:
        server.shutdown()
        server.server_close()
    assert code == 0
    assert not path.exists()


def test_owner_pid_is_the_shell_above_uv(monkeypatch) -> None:
    parents = {10: 9, 9: 8, 8: 1}
    names = {10: "Python", 9: "uv", 8: "zsh"}
    monkeypatch.setattr("favlo.smoke_lock._parent", lambda pid: parents.get(pid, 0))
    monkeypatch.setattr("favlo.smoke_lock._ps", lambda _column, pid: names.get(pid, ""))
    monkeypatch.setattr(os, "getpid", lambda: 10)
    assert owner_pid() == 8


def test_acquire_replaces_a_dead_pid(tmp_path: Path) -> None:
    path = tmp_path / "artifacts" / "pipeline-test.lock"
    path.parent.mkdir()
    path.write_text(json.dumps({"pipeline": "qwen38_27b", "pid": 2**30, "command": "smoke"}))
    code = acquire(
        root=tmp_path,
        pipeline="qwen38_27b",
        command="agent-smoke",
        port=1,
        pid=os.getpid(),
    )
    assert code == 0
    assert json.loads(path.read_text())["pid"] == os.getpid()


def test_hold_leaves_a_lock_this_shell_already_owns(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "artifacts" / "pipeline-test.lock"
    path.parent.mkdir()
    path.write_text(json.dumps({"pipeline": "qwen38_27b", "pid": 4242, "command": "smoke"}))
    monkeypatch.setattr("favlo.smoke_lock.owner_pid", lambda: 4242)
    monkeypatch.setattr("favlo.smoke_lock.alive", lambda pid: pid == 4242)
    created = hold(
        root=tmp_path,
        pipeline="qwen38_27b",
        command="file-agent",
        port=1,
        pid=4242,
    )
    assert created is False
    assert json.loads(path.read_text())["command"] == "smoke"


def test_release_when_serve_is_down(tmp_path: Path, capsys) -> None:
    path = tmp_path / "artifacts" / "pipeline-test.lock"
    path.parent.mkdir()
    body = {"pipeline": "qwen36_35b_a3b", "pid": os.getpid(), "command": "smoke"}
    path.write_text(json.dumps(body))
    code = release(root=tmp_path, port=1, pid=os.getpid())
    text = capsys.readouterr().out
    assert code == 0
    assert "serve is not listening" in text
    assert not path.exists()


def test_release_refuses_a_live_holder(tmp_path: Path) -> None:
    path = tmp_path / "artifacts" / "pipeline-test.lock"
    path.parent.mkdir()
    body = {"pipeline": "qwen36_35b_a3b", "pid": os.getppid(), "command": "smoke"}
    path.write_text(json.dumps(body))
    code = release(root=tmp_path, port=1, pid=os.getpid())
    assert code == 3
    assert path.is_file()


def test_release_stale_removes_a_dead_pid(tmp_path: Path, capsys) -> None:
    path = tmp_path / "artifacts" / "pipeline-test.lock"
    path.parent.mkdir()
    body = {"pipeline": "qwen36_35b_a3b", "pid": 2**30, "command": "smoke"}
    path.write_text(json.dumps(body))
    code = release(root=tmp_path, port=1, pid=os.getpid(), stale=True)
    text = capsys.readouterr().out
    assert code == 0
    assert "stale lock released" in text
    assert not path.exists()


def test_run_releases_after_the_child_exits(tmp_path: Path) -> None:
    code = run(
        root=tmp_path,
        pipeline="qwen36_35b_a3b",
        command="smoke",
        argv=[sys.executable, "-c", "raise SystemExit(0)"],
        port=1,
        wait=0.01,
    )
    assert code == 0
    assert not (tmp_path / "artifacts" / "pipeline-test.lock").exists()


def test_run_releases_after_the_child_fails(tmp_path: Path) -> None:
    code = run(
        root=tmp_path,
        pipeline="qwen36_35b_a3b",
        command="smoke",
        argv=[sys.executable, "-c", "raise SystemExit(7)"],
        port=1,
        wait=0.01,
    )
    assert code == 7
    assert not (tmp_path / "artifacts" / "pipeline-test.lock").exists()


def test_run_releases_after_sigint(tmp_path: Path) -> None:
    script = (
        "import sys\n"
        "from pathlib import Path\n"
        "from favlo.smoke_lock import run\n"
        "raise SystemExit(run(\n"
        "    root=Path(sys.argv[1]),\n"
        '    pipeline="qwen36_35b_a3b",\n'
        '    command="smoke",\n'
        '    argv=["sleep", "30"],\n'
        "    port=1,\n"
        "    wait=0.01,\n"
        "))\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = "src" + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.Popen(
        [sys.executable, "-c", script, str(tmp_path)],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
    )
    lock = tmp_path / "artifacts" / "pipeline-test.lock"
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and not lock.exists():
        time.sleep(0.05)
    assert lock.is_file()
    proc.send_signal(signal.SIGINT)
    assert proc.wait(timeout=10) == 130
    assert not lock.exists()


def test_acquire_wait_zero_stays_nonblocking(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "artifacts" / "pipeline-test.lock"
    path.parent.mkdir()
    path.write_text(json.dumps({"pipeline": "qwen38_27b", "pid": os.getppid(), "command": "smoke"}))
    monkeypatch.setattr("favlo.smoke_lock.favlo_home", lambda: tmp_path)
    code = main(
        [
            "--port",
            "1",
            "acquire",
            "--wait",
            "0",
            "--pipeline",
            "qwen36_35b_a3b",
            "--command",
            "smoke",
        ]
    )
    assert code == 3
    assert json.loads(path.read_text())["pid"] == os.getppid()


def test_acquire_does_not_steal_a_live_lock(tmp_path: Path) -> None:
    path = tmp_path / "artifacts" / "pipeline-test.lock"
    path.parent.mkdir()
    path.write_text(json.dumps({"pipeline": "qwen38_27b", "pid": os.getppid(), "command": "smoke"}))
    code = acquire(
        root=tmp_path,
        pipeline="qwen36_35b_a3b",
        command="smoke",
        port=1,
        pid=os.getpid(),
    )
    assert code == 3
    assert json.loads(path.read_text())["pid"] == os.getppid()


def test_attach_reuses_a_listener_and_does_not_lock(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setattr("favlo.smoke_lock.wait_clear", lambda **_kwargs: None)
    monkeypatch.setattr("favlo.daemon.port_open", lambda *_args, **_kwargs: True)
    monkeypatch.setattr("favlo.smoke_lock.unload_if_changed", lambda **_kwargs: False)
    code = attach(
        root=tmp_path,
        pipeline="qwen36_35b_a3b",
        command="coding",
        argv=[sys.executable, "-c", "print('ran')"],
    )
    text = capsys.readouterr().out
    assert code == 0
    assert "reuse 127.0.0.1:8129" in text
    assert not (tmp_path / "artifacts" / "pipeline-test.lock").exists()


def test_attach_stops_a_listener_it_started(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setattr("favlo.smoke_lock.wait_clear", lambda **_kwargs: None)
    monkeypatch.setattr("favlo.daemon.port_open", lambda *_args, **_kwargs: False)
    monkeypatch.setattr("favlo.daemon.ensure", lambda *_args, **_kwargs: (77, True))
    monkeypatch.setattr("favlo.smoke_lock.unload_if_changed", lambda **_kwargs: False)
    stopped: list[int] = []
    monkeypatch.setattr("favlo.daemon.stop_pid", lambda pid: stopped.append(pid))
    code = attach(
        root=tmp_path,
        pipeline="qwen36_35b_a3b",
        command="coding",
        argv=[sys.executable, "-c", "print('ran')"],
    )
    text = capsys.readouterr().out
    assert code == 0
    assert stopped == [77]
    assert "started 127.0.0.1:8129" in text
    assert "stopped 127.0.0.1:8129" in text
    assert not (tmp_path / "artifacts" / "pipeline-test.lock").exists()


def test_attach_requires_a_command(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("favlo.smoke_lock.favlo_home", lambda: tmp_path)
    code = main(["attach", "--pipeline", "qwen36_35b_a3b", "--command", "coding"])
    assert code == 2


def test_unload_if_changed_closes_a_stale_pipeline(tmp_path: Path, monkeypatch) -> None:
    class _Close(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: object) -> None:
            del fmt, args

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0") or "0")
            self.rfile.read(length)
            body = json.dumps({"unloaded": True, "closed": "example-model"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Close)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = int(server.server_address[1])
    monkeypatch.setattr(
        "favlo.daemon.read_resident_stamp",
        lambda _port, home=None: {"pipeline": "qwen36_35b_a3b", "started": 1.0},
    )
    monkeypatch.setattr("favlo.pipelines.source_mtime", lambda _selection: 50.0)
    monkeypatch.setattr(
        "favlo.registry.resolve",
        lambda *_args, **_kwargs: type(
            "Selection", (), {"folder": "packed", "pipeline": "qwen36_35b_a3b"}
        )(),
    )
    try:
        closed = unload_if_changed(root=tmp_path, pipeline="qwen36_35b_a3b", port=port)
    finally:
        server.shutdown()
        server.server_close()
    assert closed is True


def test_unload_if_changed_uses_the_worker_clock_without_a_stamp(
    tmp_path: Path, monkeypatch
) -> None:
    class _Close(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: object) -> None:
            del fmt, args

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0") or "0")
            self.rfile.read(length)
            body = json.dumps({"unloaded": True, "closed": "example-model"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Close)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = int(server.server_address[1])
    monkeypatch.setattr("favlo.daemon.read_resident_stamp", lambda _port, home=None: None)
    monkeypatch.setattr("favlo.smoke_lock._worker_started", lambda: 1.0)
    monkeypatch.setattr("favlo.pipelines.source_mtime", lambda _selection: 50.0)
    monkeypatch.setattr(
        "favlo.registry.resolve",
        lambda *_args, **_kwargs: type(
            "Selection", (), {"folder": "packed", "pipeline": "qwen36_35b_a3b"}
        )(),
    )
    try:
        closed = unload_if_changed(root=tmp_path, pipeline="qwen36_35b_a3b", port=port)
    finally:
        server.shutdown()
        server.server_close()
    assert closed is True


def test_etime_parses_days_hours_and_minutes() -> None:
    from favlo.smoke_lock import _etime_seconds

    assert _etime_seconds("01:02") == 62
    assert _etime_seconds("01:02:03") == 3723
    assert _etime_seconds("2-01:02:03") == 2 * 86400 + 3723
    assert _etime_seconds("nope") is None


def test_unload_if_changed_closes_a_different_folder(tmp_path: Path, monkeypatch) -> None:
    class _Close(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: object) -> None:
            del fmt, args

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0") or "0")
            self.rfile.read(length)
            body = json.dumps({"unloaded": True, "closed": "other"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Close)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = int(server.server_address[1])
    monkeypatch.setattr(
        "favlo.daemon.read_resident_stamp",
        lambda _port, home=None: {
            "pipeline": "qwen36_35b_a3b",
            "folder": "world",
            "started": 50.0,
        },
    )
    monkeypatch.setattr("favlo.pipelines.source_mtime", lambda _selection: 1.0)
    monkeypatch.setattr(
        "favlo.registry.resolve",
        lambda *_args, **_kwargs: type(
            "Selection", (), {"folder": "base", "pipeline": "qwen36_35b_a3b"}
        )(),
    )
    try:
        closed = unload_if_changed(root=tmp_path, pipeline="qwen36_35b_a3b", port=port)
    finally:
        server.shutdown()
        server.server_close()
    assert closed is True


def test_unload_if_changed_keeps_the_same_folder(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        "favlo.daemon.read_resident_stamp",
        lambda _port, home=None: {
            "pipeline": "qwen36_35b_a3b",
            "folder": "packed",
            "started": 50.0,
        },
    )
    monkeypatch.setattr("favlo.pipelines.source_mtime", lambda _selection: 1.0)
    monkeypatch.setattr(
        "favlo.registry.resolve",
        lambda *_args, **_kwargs: type(
            "Selection", (), {"folder": "packed", "pipeline": "qwen36_35b_a3b"}
        )(),
    )
    assert unload_if_changed(root=tmp_path, pipeline="qwen36-35b-a3b", port=1) is False


def test_unload_if_changed_keeps_a_current_pipeline(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        "favlo.daemon.read_resident_stamp",
        lambda _port, home=None: {"pipeline": "qwen36_35b_a3b", "started": 50.0},
    )
    monkeypatch.setattr("favlo.pipelines.source_mtime", lambda _selection: 1.0)
    monkeypatch.setattr(
        "favlo.registry.resolve",
        lambda *_args, **_kwargs: type(
            "Selection", (), {"folder": "packed", "pipeline": "qwen36_35b_a3b"}
        )(),
    )
    assert unload_if_changed(root=tmp_path, pipeline="qwen36_35b_a3b", port=1) is False
