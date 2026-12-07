"""Device pairing and the worker pull, against a local stand-in API."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from favlo.cli import main
from favlo.device_client import (
    api_origin,
    execute_job,
    load_credential,
    run,
    run_pair,
    save_credential,
)

_Routes = dict[str, Any]


class _Api(BaseHTTPRequestHandler):
    """One stand-in device API. Tests replace ``routes`` and read ``seen``."""

    routes: _Routes = {}
    seen: list[str] = []
    uploads: list[bytes] = []

    def log_message(self, fmt: str, *args: object) -> None:
        del fmt, args

    def do_PUT(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        _Api.uploads.append(self.rfile.read(length))
        self._reply(200, {})

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        body = json.loads(raw) if raw else None
        _Api.seen.append(self.path)
        route = _Api.routes.get(self.path)
        if route is None:
            self._reply(500, {"title": "no route"})
            return
        status, payload = route(body if isinstance(body, dict) else {})
        if status == 204:
            self.send_response(204)
            self.end_headers()
            return
        self._reply(status, payload or {})

    def _reply(self, status: int, payload: dict[str, Any]) -> None:
        encoded = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


def _server() -> tuple[ThreadingHTTPServer, str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Api)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    host, port = server.server_address[:2]
    return server, f"http://{host}:{port}"


def _reset(routes: _Routes) -> None:
    _Api.routes = routes
    _Api.seen = []
    _Api.uploads = []


def _credential(tmp_path: Path) -> dict[str, str]:
    payload = {
        "deviceToken": "token",
        "deviceId": "device",
        "userId": "user",
        "tenantId": "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
    }
    save_credential(tmp_path, payload)
    return payload


def test_pair_stores_the_token_after_approval(tmp_path: Path) -> None:
    polls = {"n": 0}

    def token(_body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        polls["n"] += 1
        if polls["n"] == 1:
            return 404, {"title": "That device is not approved."}
        return 200, {
            "deviceToken": "token",
            "deviceId": "device",
            "userId": "user",
            "tenantId": "tenant",
        }

    _reset(
        {
            "/devices/pair": lambda _body: (
                200,
                {
                    "userCode": "K7MN4P2Q",
                    "deviceCode": "abc",
                    "expiresAt": "2099-01-01T00:00:00+00:00",
                },
            ),
            "/devices/token": token,
        }
    )
    server, origin = _server()
    try:
        assert run_pair(origin, "This Mac", "macos", tmp_path, sleep=lambda _seconds: None) == 0
    finally:
        server.shutdown()
    assert load_credential(tmp_path) == {
        "deviceToken": "token",
        "deviceId": "device",
        "userId": "user",
        "tenantId": "tenant",
    }
    assert _Api.seen == ["/devices/pair", "/devices/token", "/devices/token"]


def test_an_expired_code_stops(tmp_path: Path, capsys: Any) -> None:
    _reset(
        {
            "/devices/pair": lambda _body: (
                200,
                {
                    "userCode": "K7MN4P2Q",
                    "deviceCode": "abc",
                    "expiresAt": "2000-01-01T00:00:00+00:00",
                },
            )
        }
    )
    server, origin = _server()
    try:
        code = run_pair(origin, "This Mac", "macos", tmp_path, sleep=lambda _seconds: None)
    finally:
        server.shutdown()
    assert code == 1
    assert "That code expired." in capsys.readouterr().err
    assert load_credential(tmp_path) is None


def test_a_job_without_an_upload_is_failed(tmp_path: Path, monkeypatch: Any) -> None:
    _reset({"/worker/jobs/job/fail": lambda _body: (204, None)})
    server, origin = _server()
    monkeypatch.setenv("FAVLO_DEVICE_API", origin)
    try:
        execute_job(
            tmp_path,
            _credential(tmp_path),
            {"id": "job"},
            "127.0.0.1",
            9,
            lambda _message: None,
        )
    finally:
        server.shutdown()
    assert _Api.seen[-1] == "/worker/jobs/job/fail"


def test_a_job_uploads_and_completes(tmp_path: Path, monkeypatch: Any) -> None:
    _reset(
        {
            "/worker/jobs/job/progress": lambda _body: (204, None),
            "/worker/jobs/job/complete": lambda _body: (204, None),
        }
    )
    server, origin = _server()
    monkeypatch.setenv("FAVLO_DEVICE_API", origin)
    job = {
        "id": "job",
        "prompt": "a still",
        "aspectRatio": "1:1",
        "outputs": [{"key": "drafts/t/j/0", "putUrl": f"{origin}/put"}],
    }
    try:
        execute_job(
            tmp_path,
            _credential(tmp_path),
            job,
            "127.0.0.1",
            9,
            lambda _message: None,
            render=lambda _job, _host, _port: [b"png"],
        )
    finally:
        server.shutdown()
    assert "/worker/jobs/job/complete" in _Api.seen
    assert _Api.uploads == [b"png"]


def test_the_listener_loop_claims_until_stopped(tmp_path: Path) -> None:
    _reset(
        {
            "/worker/heartbeat": lambda _body: (204, None),
            "/worker/jobs/next": lambda _body: (200, {"id": "job"}),
        }
    )
    server, origin = _server()
    _credential(tmp_path)
    stop = threading.Event()
    notes: list[str] = []

    def take(
        home: Path,
        credential: dict[str, str],
        job: dict[str, Any],
        host: str,
        port: int,
        log: Any,
        render: Any = None,
    ) -> None:
        del home, credential, host, port, log, render
        notes.append(str(job.get("id")))
        stop.set()

    import favlo.device_client as client

    previous = client.execute_job
    previous_origin = client.api_origin
    client.execute_job = take
    client.api_origin = lambda _home, override=None: origin
    try:
        run(stop, tmp_path, "127.0.0.1", 9, notes.append)
    finally:
        stop.set()
        client.execute_job = previous
        client.api_origin = previous_origin
        server.shutdown()
    assert "job" in notes


def test_help_lists_pair(capsys: Any) -> None:
    assert main(["--help"]) == 0
    assert "favlo pair" in capsys.readouterr().out


def test_a_new_settings_file_points_at_the_device_api(tmp_path: Path) -> None:
    from favlo.logs import ensure_settings

    created = ensure_settings(tmp_path)
    assert created["device_api"] == "https://api.favlo.studio"
    assert api_origin(tmp_path) == "https://api.favlo.studio"
    assert api_origin(tmp_path, "http://127.0.0.1:5293") == "http://127.0.0.1:5293"


def test_pair_help_lists_the_base_url(capsys: Any) -> None:
    assert main(["pair", "--help"]) == 0
    assert "--base-url" in capsys.readouterr().out
