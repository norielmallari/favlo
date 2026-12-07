"""Device pairing and the worker pull.

``favlo pair`` asks the device API for a user code, waits until that code
is approved, and stores the device token in ``~/.favlo/device.json``.
``favlo serve`` reads that file, including one written while it is already
listening, posts the heartbeat and the job pull, and renders a job that
carries upload URLs through this listener.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from favlo.logs import DEFAULT_DEVICE_API

_CREDENTIAL = "device.json"
_POLL_SECONDS = 2.0
_HEARTBEAT_SECONDS = 30.0
_CLAIM_SECONDS = 5.0
_SIZES = {
    "1:1": "1024x1024",
    "9:16": "768x1344",
    "4:5": "896x1120",
    "16:9": "1344x768",
}


def machine_os() -> str:
    """``macos`` or ``windows``. Any other host is refused."""
    if sys.platform == "darwin":
        return "macos"
    if sys.platform == "win32":
        return "windows"
    message = "pairing supports macos and windows"
    raise ValueError(message)


def machine_name() -> str:
    """The computer name shown on Account, at most 120 characters."""
    label = platform.node().split(".", 1)[0].strip()
    if not label:
        return "This Mac" if sys.platform == "darwin" else "This PC"
    return label[:120]


def api_origin(home: Path, override: str | None = None) -> str:
    """``override``, then ``FAVLO_DEVICE_API``, then settings ``device_api``."""
    if override is not None and override.strip():
        return override.strip().rstrip("/")
    env = os.environ.get("FAVLO_DEVICE_API", "").strip()
    if env:
        return env.rstrip("/")
    from favlo.logs import load_settings

    raw = load_settings(home).get("device_api")
    if isinstance(raw, str) and raw.strip():
        return raw.strip().rstrip("/")
    return DEFAULT_DEVICE_API


def credential_path(home: Path) -> Path:
    return home / _CREDENTIAL


def load_credential(home: Path) -> dict[str, str] | None:
    """The stored device token, or None when the file is missing or incomplete."""
    path = credential_path(home)
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeError):
        return None
    if not isinstance(raw, dict):
        return None
    picked = _credential(raw)
    return picked or None


def save_credential(home: Path, payload: dict[str, str]) -> None:
    """Write the device token. The file mode is owner-read."""
    home.mkdir(parents=True, exist_ok=True)
    path = credential_path(home)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.chmod(temporary, 0o600)
    temporary.replace(path)


def clear_credential(home: Path) -> None:
    path = credential_path(home)
    try:
        path.unlink()
    except FileNotFoundError:
        return
    except OSError:
        return


def main(argv: list[str] | None = None) -> int:
    """``favlo pair``. Prints the user code and waits for approval."""
    parser = argparse.ArgumentParser(prog="favlo pair")
    parser.add_argument("--base-url", default=None, help="base URL of the pairing API")
    parser.add_argument("--name", default=None, help="machine name shown on Account")
    parser.add_argument("--os", choices=("macos", "windows"), default=None)
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)
    from favlo.logs import favlo_home

    home = favlo_home()
    try:
        os_name = args.os or machine_os()
        name = args.name or machine_name()
    except ValueError as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    return run_pair(api_origin(home, args.base_url), name, os_name, home)


def run_pair(
    origin: str,
    name: str,
    os_name: str,
    home: Path,
    *,
    sleep: Any = time.sleep,
) -> int:
    """Pair, poll, and store the token. ``sleep`` is the wait between polls."""
    status, body = _exchange("POST", f"{origin}/devices/pair", {"name": name, "os": os_name})
    if status != 200:
        sys.stderr.write(_detail(body) + "\n")
        return 1
    opened = _object(body)
    user_code = opened.get("userCode")
    device_code = opened.get("deviceCode")
    if not isinstance(user_code, str) or not isinstance(device_code, str):
        sys.stderr.write("the device API returned no code\n")
        return 1
    deadline = _deadline(opened.get("expiresAt"))
    sys.stdout.write("Enter this code in Studio, on Account.\n")
    sys.stdout.write(user_code + "\n")
    sys.stdout.write("Waiting for approval.\n")
    sys.stdout.flush()
    while True:
        if datetime.now(UTC) >= deadline:
            sys.stderr.write("That code expired.\n")
            return 1
        status, body = _exchange(
            "POST", f"{origin}/devices/token", {"deviceCode": device_code}
        )
        if status == 200:
            return _store_token(home, body)
        if status != 404:
            sys.stderr.write(_detail(body) + "\n")
            return 1
        sleep(_POLL_SECONDS)


def watch(args: Any, state: dict[str, Any], log: Any) -> None:
    """Start the worker thread once the listener is bound."""
    stop = state.get("device_stop")
    if not isinstance(stop, threading.Event) or state.get("device_thread") is not None:
        return
    from favlo.logs import favlo_home

    thread = threading.Thread(
        target=run,
        kwargs={
            "stop": stop,
            "home": favlo_home(),
            "host": str(args.host),
            "port": int(args.port),
            "log": log,
        },
        name="favlo-device",
        daemon=True,
    )
    state["device_thread"] = thread
    thread.start()


def run(stop: threading.Event, home: Path, host: str, port: int, log: Any) -> None:
    """Heartbeat, claim, and render until ``stop`` is set."""
    status = {"value": "online"}

    def beat() -> None:
        while not stop.is_set():
            _pulse(home, status["value"], log)
            if stop.wait(_HEARTBEAT_SECONDS):
                return

    threading.Thread(target=beat, name="favlo-device-heartbeat", daemon=True).start()
    while not stop.is_set():
        credential = load_credential(home)
        if credential is None:
            if stop.wait(_CLAIM_SECONDS):
                return
            continue
        code, job = claim(api_origin(home), credential, log, home)
        if code == 401 or job is None:
            if stop.wait(_CLAIM_SECONDS):
                return
            continue
        status["value"] = "busy"
        try:
            execute_job(home, credential, job, host, port, log)
        finally:
            status["value"] = "online"


def claim(
    origin: str,
    credential: dict[str, str],
    log: Any,
    home: Path,
) -> tuple[int, dict[str, Any] | None]:
    """``POST /worker/jobs/next``. ``204`` is an empty queue."""
    status, body = _worker("POST", f"{origin}/worker/jobs/next", credential, None)
    if status == 401:
        clear_credential(home)
        log("Run favlo pair again.")
        return status, None
    if status == 204 or not body:
        return status, None
    if status != 200:
        log(_detail(body))
        return status, None
    job = _object(body)
    if not job:
        return status, None
    return status, job


def execute_job(
    home: Path,
    credential: dict[str, str],
    job: dict[str, Any],
    host: str,
    port: int,
    log: Any,
    render: Any = None,
) -> None:
    """Render one claimed job, or fail it when it has no upload URL."""
    origin = api_origin(home)
    job_id = job.get("id")
    if not isinstance(job_id, str) or not job_id:
        log("device job has no id")
        return
    outputs = _outputs(job)
    if not outputs:
        _fail(origin, credential, job_id)
        log("device job has no upload URL")
        return
    _progress(origin, credential, job_id, 10)
    try:
        pngs = (render or dispatch_image)(job, host, port)
        if len(pngs) != len(outputs):
            message = "device job returned the wrong number of images"
            raise RuntimeError(message)
        for output, png in zip(outputs, pngs, strict=True):
            code = put_bytes(output["putUrl"], png)
            if code >= 400:
                message = f"upload returned {code}"
                raise RuntimeError(message)
        _progress(origin, credential, job_id, 90)
        code = complete(origin, credential, job_id, [item["key"] for item in outputs])
    except (OSError, RuntimeError, ValueError, urllib.error.URLError) as exc:
        _fail(origin, credential, job_id)
        log(f"device job failed: {exc}")
        return
    if code == 401:
        clear_credential(home)
        log("Run favlo pair again.")


def dispatch_image(job: dict[str, Any], host: str, port: int) -> list[bytes]:
    """Render through ``POST /v1/dispatch`` on this listener."""
    with tempfile.TemporaryDirectory() as directory:
        files = _reference_files(job, Path(directory))
        body: dict[str, Any] = {
            "prompt": job.get("prompt") if isinstance(job.get("prompt"), str) else "",
            "size": _size(job.get("aspectRatio")),
            "model": _image_model(),
        }
        if len(files) == 1:
            body["image"] = files[0]
        elif files:
            body["image"] = files
        packed = _dispatch(host, port, body)
        return [_read_uri(uri) for uri in _uris(packed)]


def put_bytes(url: str, payload: bytes) -> int:
    """PUT one PNG to a presigned URL. The device token is not sent."""
    request = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "image/png"},
        method="PUT",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return int(response.status)
    except urllib.error.HTTPError as exc:
        return int(exc.code)


def complete(origin: str, credential: dict[str, str], job_id: str, keys: list[str]) -> int:
    status, _body = _worker(
        "POST",
        f"{origin}/worker/jobs/{job_id}/complete",
        credential,
        {"keys": keys},
    )
    return status


def _pulse(home: Path, status: str, log: Any) -> None:
    credential = load_credential(home)
    if credential is None:
        return
    code, _body = _worker(
        "POST",
        f"{api_origin(home)}/worker/heartbeat",
        credential,
        {"status": status},
    )
    if code == 401:
        clear_credential(home)
        log("Run favlo pair again.")


def _progress(origin: str, credential: dict[str, str], job_id: str, value: int) -> None:
    _worker(
        "POST",
        f"{origin}/worker/jobs/{job_id}/progress",
        credential,
        {"progress": value},
    )


def _fail(origin: str, credential: dict[str, str], job_id: str) -> None:
    try:
        _worker("POST", f"{origin}/worker/jobs/{job_id}/fail", credential, None)
    except (OSError, urllib.error.URLError):
        return


def _worker(
    method: str,
    url: str,
    credential: dict[str, str],
    payload: dict[str, Any] | None,
) -> tuple[int, bytes]:
    headers = {
        "Authorization": f"Bearer {credential['deviceToken']}",
        "X-Tenant-Id": credential["tenantId"],
    }
    if payload is not None:
        headers["Content-Type"] = "application/json"
    return _exchange(method, url, payload, headers)


def _exchange(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 30,
) -> tuple[int, bytes]:
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return int(response.status), response.read()
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read()


def _reference_files(job: dict[str, Any], directory: Path) -> list[str]:
    raw = job.get("references")
    if not isinstance(raw, list):
        return []
    files: list[str] = []
    for index, item in enumerate(raw):
        url = _reference_url(item)
        if url is None:
            continue
        status, body = _exchange("GET", url, timeout=60)
        if status != 200 or not body:
            message = "a reference did not download"
            raise RuntimeError(message)
        path = directory / f"ref-{index}.png"
        path.write_bytes(body)
        files.append(path.as_uri())
    return files


def _reference_url(item: Any) -> str | None:
    if isinstance(item, str) and item:
        return item
    if isinstance(item, dict):
        url = item.get("url")
        if isinstance(url, str) and url:
            return url
    return None


def _dispatch(host: str, port: int, body: dict[str, Any]) -> Any:
    status, raw = _exchange(
        "POST",
        f"http://{host}:{port}/v1/dispatch",
        {"kind": "image", "body": body},
        {"Content-Type": "application/json"},
        timeout=600,
    )
    if status != 200:
        raise RuntimeError(_detail(raw))
    parsed = json.loads(raw)
    if not isinstance(parsed, (dict, list)):
        message = "dispatch returned no result"
        raise RuntimeError(message)
    return parsed


def _image_model() -> str:
    from favlo.registry import media_default

    model = media_default("image")
    if not isinstance(model, str) or not model:
        message = "no image model is registered"
        raise RuntimeError(message)
    return model


def _outputs(job: dict[str, Any]) -> list[dict[str, str]]:
    raw = job.get("outputs")
    if not isinstance(raw, list) or not raw:
        return []
    found: list[dict[str, str]] = []
    for item in raw:
        if not isinstance(item, dict):
            return []
        key = item.get("key")
        url = item.get("putUrl")
        if not isinstance(key, str) or not key or not isinstance(url, str) or not url:
            return []
        found.append({"key": key, "putUrl": url})
    return found


def _size(aspect: Any) -> str:
    if isinstance(aspect, str) and aspect in _SIZES:
        return _SIZES[aspect]
    return _SIZES["1:1"]


def _uris(packed: Any) -> list[str]:
    rows = packed if isinstance(packed, list) else [packed]
    found: list[str] = []
    for row in rows:
        if isinstance(row, dict) and isinstance(row.get("mediaUri"), str):
            found.append(row["mediaUri"])
    if not found:
        message = "dispatch returned no file"
        raise RuntimeError(message)
    return found


def _read_uri(uri: str) -> bytes:
    parsed = urllib.parse.urlparse(uri)
    if parsed.scheme != "file":
        message = "dispatch returned no file"
        raise RuntimeError(message)
    path = Path(urllib.request.url2pathname(parsed.path))
    return path.read_bytes()


def _store_token(home: Path, body: bytes) -> int:
    payload = _credential(_object(body))
    if payload is None:
        sys.stderr.write("the device API returned no token\n")
        return 1
    save_credential(home, payload)
    sys.stdout.write("Paired.\n")
    sys.stdout.flush()
    return 0


def _credential(raw: dict[str, Any]) -> dict[str, str] | None:
    picked: dict[str, str] = {}
    for key in ("deviceToken", "deviceId", "userId", "tenantId"):
        value = raw.get(key)
        if not isinstance(value, str) or not value:
            return None
        picked[key] = value
    return picked


def _object(body: bytes) -> dict[str, Any]:
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError:
        return {}
    if isinstance(parsed, dict):
        return parsed
    return {}


def _detail(body: bytes) -> str:
    parsed = _object(body)
    for key in ("detail", "title"):
        value = parsed.get(key)
        if isinstance(value, str) and value:
            return value
    return "the device API refused the call"


def _deadline(value: Any) -> datetime:
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            parsed = None
        if parsed is not None:
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=UTC)
            return parsed
    return datetime.now(UTC) + timedelta(minutes=10)
