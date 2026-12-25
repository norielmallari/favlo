"""MCP client for the media harnesses.

``server/discover`` is the 2026-07-28 probe. A generate call advertises
``io.modelcontextprotocol/tasks``, then polls ``tasks/get`` and reads the
``favlo://`` link. ``start_task`` returns that id while the task is still
working. A dropped connection is one ``RuntimeError``. Judge turns stay on
``POST /v1/chat/completions``.
"""

from __future__ import annotations

import base64
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

_HOST = "127.0.0.1"


def call_tool(port: int, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Run one immediate MCP tool and return the tool result object."""
    _post(port, "server/discover", {})
    return _post(
        port,
        "tools/call",
        {"name": name, "arguments": arguments},
        tasks=False,
        header_name=name,
    )


def published_name(pipeline: str, tool: str) -> str:
    """The listener name for one local tool.

    A name that already contains ``__`` is already published. Otherwise the
    pipeline id is the prefix.
    """
    if "__" in tool:
        return tool
    if not pipeline:
        message = "pass --pipeline"
        raise ValueError(message)
    return f"{pipeline}__{tool}"


def published_call(name: str, arguments: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Prefix a local tool with its pipeline.

    A name that already contains ``__`` is sent as given. When ``model`` names
    a registry folder, that folder's pipeline is the prefix. When ``model`` is
    omitted, the first published tool whose local name matches is used.
    """
    if "__" in name:
        return name, arguments
    model = arguments.get("model")
    if isinstance(model, str) and model.strip():
        from favlo.registry import resolve

        pipeline = resolve(model).pipeline
        return f"{pipeline}__{name}", arguments
    from favlo.media_catalog import build_catalog

    suffix = f"__{name}"
    for published, _record, spec in build_catalog().published():
        if published.endswith(suffix) and spec.name == name:
            return published, arguments
    message = f"no published tool for {name}"
    raise LookupError(message)


def start_task(port: int, name: str, arguments: dict[str, Any]) -> str:
    """Create one generate task and return its id without waiting."""
    name, arguments = published_call(name, arguments)
    _post(port, "server/discover", {})
    created = _post(
        port,
        "tools/call",
        {"name": name, "arguments": arguments},
        tasks=True,
        header_name=name,
    )
    task_id = created.get("taskId")
    if not isinstance(task_id, str) or not task_id:
        message = "the task was not created"
        raise RuntimeError(message)
    return task_id


def task_view(port: int, task_id: str) -> dict[str, Any]:
    """The current ``tasks/get`` record for one task."""
    return _post(port, "tasks/get", {"taskId": task_id}, tasks=True)


def generate(port: int, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Run one generate tool and return the completed tool result."""
    task_id = start_task(port, name, arguments)
    deadline = time.monotonic() + 3600
    while time.monotonic() < deadline:
        current = task_view(port, task_id)
        status = current.get("status")
        if status == "completed":
            result = current.get("result")
            if isinstance(result, dict) and result.get("isError"):
                message = json.dumps(result)
                raise RuntimeError(message)
            if not isinstance(result, dict):
                message = "the task completed without a result"
                raise RuntimeError(message)
            return result
        if status in {"failed", "cancelled"}:
            message = json.dumps(current)
            raise RuntimeError(message)
        time.sleep(2)
    message = f"task {task_id} did not finish"
    raise RuntimeError(message)


def read_link(port: int, result: dict[str, Any], mime: str) -> bytes:
    """Read the first ``mediaUri`` or ``resource_link`` of ``mime``."""
    content = result.get("content")
    if not isinstance(content, list):
        message = "the task result has no content"
        raise RuntimeError(message)
    for block in content:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text" and isinstance(block.get("text"), str):
            raw = _media_bytes(port, block["text"])
            if raw is not None:
                return raw
        if block.get("type") != "resource_link" or block.get("mimeType") != mime:
            continue
        uri = block.get("uri")
        if isinstance(uri, str):
            return read_uri(port, uri)
    message = f"the task result has no {mime} link"
    raise RuntimeError(message)


def _media_bytes(port: int, text: str) -> bytes | None:
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    rows = parsed if isinstance(parsed, list) else [parsed]
    for row in rows:
        if not isinstance(row, dict):
            continue
        file_uri = row.get("fileUri")
        uri = row.get("mediaUri")
        local = file_uri if isinstance(file_uri, str) and file_uri.startswith("file://") else uri
        if not isinstance(local, str) or not local:
            continue
        if local.startswith("file://"):
            from favlo.local_uri import read_file_uri

            return read_file_uri(local)
        if local.startswith("favlo://"):
            return read_uri(port, local)
    return None


def stored_chat_uri(file_uri: str) -> str | None:
    """The ``favlo://`` URI for one stored image or video ``file://`` path."""
    from urllib.parse import unquote, urlsplit
    from urllib.request import url2pathname

    if not isinstance(file_uri, str) or not file_uri.startswith("file://"):
        return None
    path = Path(url2pathname(unquote(urlsplit(file_uri).path)))
    folder = path.parent.name
    stem = path.stem
    if not stem or "." in stem:
        return None
    if folder == "images" and path.suffix == ".png":
        return f"favlo://images/{path.name}"
    if folder == "videos" and path.suffix in {".mp4", ".avi"}:
        return f"favlo://videos/{stem}.mp4"
    return None


def read_uri(port: int, uri: str) -> bytes:
    body = _post(port, "resources/read", {"uri": uri}, header_name=uri)
    contents = body.get("contents")
    if not isinstance(contents, list) or not contents:
        message = "resources/read returned no contents"
        raise RuntimeError(message)
    blob = contents[0].get("blob") if isinstance(contents[0], dict) else None
    if not isinstance(blob, str):
        message = "resources/read returned no blob"
        raise RuntimeError(message)
    return base64.b64decode(blob)


def _post(
    port: int,
    method: str,
    params: dict[str, Any],
    *,
    tasks: bool = False,
    header_name: str | None = None,
) -> dict[str, Any]:
    extensions: dict[str, Any] = {}
    if tasks:
        extensions["io.modelcontextprotocol/tasks"] = {}
    body = dict(params)
    body["_meta"] = {
        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientCapabilities": {"extensions": extensions},
        "io.modelcontextprotocol/clientInfo": {"name": "favlo-harness", "version": "0"},
    }
    payload = {"jsonrpc": "2.0", "id": 1, "method": method, "params": body}
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        "mcp-protocol-version": "2026-07-28",
        "mcp-method": method,
    }
    if header_name is not None:
        headers["mcp-name"] = header_name
    request = urllib.request.Request(
        f"http://{_HOST}:{port}/mcp",
        data=json.dumps(payload).encode(),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=None) as response:
            parsed = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(detail) from exc
    except urllib.error.URLError as exc:
        reason = getattr(exc, "reason", None)
        message = str(reason) if reason else "the listener closed the connection"
        raise RuntimeError(message) from exc
    except (ConnectionError, TimeoutError) as exc:
        raise RuntimeError(str(exc)) from exc
    if not isinstance(parsed, dict):
        message = "MCP response is not an object"
        raise RuntimeError(message)
    if "error" in parsed:
        raise RuntimeError(json.dumps(parsed["error"]))
    result = parsed.get("result")
    if not isinstance(result, dict):
        message = "MCP response has no result"
        raise RuntimeError(message)
    return result
