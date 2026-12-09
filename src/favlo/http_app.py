"""One ASGI application for chat and MCP.

Uvicorn serves it. A pipeline receives a :class:`favlo.reply.LiveReply` and
never a socket. ``GET /v1/models`` lists language and embeddings rows from
the registry and does not take the request lock. ``GET /props`` and
``GET /v1/props`` report that row's context and whether its pipeline embeds
a still. They do not load the model and do not take the request lock. The
pipeline manager admits the GPU: embeddings, then chats, then interactive
media, then bulk. An embedding waits until the open chat returns. A chat that
has not started waits while an embedding is queued or running. A chat preempts
interactive media and bulk and leaves ``preempt`` set until the chat queue is
empty. An embedding also preempts interactive media and bulk. An interactive
media waiter preempts bulk. A chat whose client leaves before that model is
opened does not open a runtime. A chat that leaves without a reply is not
reported as a pipeline failure. An embedding opens beside the resident model
without waiting on a memory hold or ``wait_released``, and closes when the
request returns. Image, video, music, and voice run on the MCP queue. The
handler instance chooses the media or bulk deque. The manager opens the
runtime that serves the request. That chat or media process closes
``model_ttl_seconds`` after the request returns, or after the registry
row's ``ttl_seconds`` when the row sets one. An embeddings process keeps
its own warm window.
"""

from __future__ import annotations

import asyncio
import json
import threading
from typing import Any

import uvicorn
from sse_starlette.event import ServerSentEvent
from sse_starlette.sse import EventSourceResponse
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Route

from favlo.mcp_server import build_mcp
from favlo.memory_notes import DIM, EMBED_MODEL
from favlo.pipelines import (
    admission,
    admission_epoch,
    admit,
    arm_resident_ttl,
    close_embed,
    park_embed_child,
    release_embed_cache,
    drop_runtime,
    foreground_busy,
    handler_for,
    media_busy,
    media_queue_for,
    open_for,
    release_admission,
)
from favlo.registry import model_props, one_model, served_model_objects
from favlo.reply import LiveReply

_MAX_BODY = 64 * 1024 * 1024
# Same default as agent-framework-ag-ui keepalive_seconds.
_STREAM_KEEPALIVE_SECONDS = 15
_STREAM_KEEPALIVE_COMMENT = "keepalive"


class ServeHandle:
    """The object tests stop. It matches the old server's close methods."""

    def __init__(self) -> None:
        self.server_address = ("127.0.0.1", 0)
        self._server: uvicorn.Server | None = None
        self._sockets: list[Any] = []

    def shutdown(self) -> None:
        server = self._server
        if server is not None:
            server.should_exit = True

    def server_close(self) -> None:
        server = self._server
        if server is not None:
            server.should_exit = True
            server.force_exit = True
        for sock in self._sockets:
            close = getattr(sock, "close", None)
            if not callable(close):
                continue
            try:
                close()
            except OSError:
                pass


def serve(args: Any, state: dict[str, Any]) -> int:
    """Listen until the process is stopped. The port is ``args.port``."""
    from favlo.listener import _REQUEST_READ_TIMEOUT, _log

    handle = ServeHandle()
    app = build_app(args, state)
    config = uvicorn.Config(
        app,
        host=args.host,
        port=args.port,
        log_config=None,
        access_log=False,
        server_header=False,
        proxy_headers=False,
        timeout_keep_alive=_REQUEST_READ_TIMEOUT,
        timeout_graceful_shutdown=2,
        h11_max_incomplete_event_size=_MAX_BODY,
    )
    server = uvicorn.Server(config)
    server.install_signal_handlers = False
    handle._server = server

    async def run() -> None:
        task = asyncio.create_task(server.serve())
        while not server.started and not task.done():
            await asyncio.sleep(0.01)
        if task.done() and task.exception() is not None:
            raise task.exception()
        sockets = [sock for item in server.servers or [] for sock in (item.sockets or [])]
        handle._sockets = sockets
        if sockets:
            handle.server_address = sockets[0].getsockname()
        state["server"] = handle
        _log(f"listening on http://{args.host}:{handle.server_address[1]}")
        from favlo.device_client import watch

        watch(args, state, _log)
        await task

    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        handle.server_close()
        _log("shutting down")
        return 0
    return 0


def _reject_legacy_initialize(mcp_app: Any) -> None:
    """`initialize` for a pre-2026-07-28 client returns -32022 so the client discovers."""
    route = mcp_app.routes[0]
    route.app = _LegacyInitialize(route.app)
    route.endpoint = route.app


class _LegacyInitialize:
    """Reject a legacy handshake. `server/discover` remains the negotiation."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") != "http" or scope.get("method") != "POST":
            await self.app(scope, receive, send)
            return
        body = b""
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            if message["type"] != "http.request":
                continue
            body += message.get("body", b"")
            if not message.get("more_body", False):
                break
        rejected = _legacy_initialize_error(body)
        if rejected is None:
            sent = False

            async def replay() -> dict[str, Any]:
                nonlocal sent
                if sent:
                    return {"type": "http.disconnect"}
                sent = True
                return {"type": "http.request", "body": body, "more_body": False}

            await self.app(scope, replay, send)
            return
        payload = json.dumps(rejected).encode()
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [
                    [b"content-type", b"application/json"],
                    [b"content-length", str(len(payload)).encode()],
                ],
            }
        )
        await send({"type": "http.response.body", "body": payload})


def _legacy_initialize_error(body: bytes) -> dict[str, Any] | None:
    try:
        message = json.loads(body)
    except json.JSONDecodeError:
        return None
    if not isinstance(message, dict) or message.get("method") != "initialize":
        return None
    params = message.get("params")
    requested = params.get("protocolVersion") if isinstance(params, dict) else None
    meta = params.get("_meta") if isinstance(params, dict) else None
    version = None
    if isinstance(meta, dict):
        version = meta.get("io.modelcontextprotocol/protocolVersion")
    if requested == "2026-07-28" and version == "2026-07-28":
        return None
    return {
        "jsonrpc": "2.0",
        "id": message.get("id"),
        "error": {
            "code": -32022,
            "message": "Unsupported protocol version",
            "data": {
                "supported": ["2026-07-28"],
                "requested": requested if isinstance(requested, str) else "",
            },
        },
    }


def embed_input(
    args: Any,
    state: dict[str, Any],
    text: str,
    model: str = EMBED_MODEL,
) -> list[float] | str:
    """Run one embeddings request on the listener queue. Returns a vector or a sentence."""
    body = {"model": model, "input": text}
    reply = LiveReply(threading.Event())
    _run_locked(args, state, "embed", "application/json", json.dumps(body).encode(), reply)
    payload = reply.payload
    if reply.status >= 400 or not isinstance(payload, dict):
        return "embeddings are not available"
    data = payload.get("data")
    if not isinstance(data, list) or not data:
        return "embeddings are not available"
    row = data[0]
    if not isinstance(row, dict):
        return "embeddings are not available"
    vector = row.get("embedding")
    if not isinstance(vector, list) or len(vector) != DIM:
        return "embeddings are not available"
    return [float(value) for value in vector]


class _QuietCancel:
    """A shutdown cancel ends the request. It does not print a traceback."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        started = False

        async def send_quiet(message: Any) -> None:
            nonlocal started
            if message.get("type") == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, receive, send_quiet)
        except asyncio.CancelledError:
            if started:
                return
            try:
                await send({"type": "http.response.start", "status": 503, "headers": []})
                await send({"type": "http.response.body", "body": b""})
            except (OSError, RuntimeError, asyncio.CancelledError):
                return


def build_app(args: Any, state: dict[str, Any]) -> Any:
    _prepare_listener(state)

    def dispatch(kind: str, body: dict[str, Any], task_id: str = "") -> Any:
        return dispatch_kind(args, state, kind, body, task_id)

    def embed(text: str) -> list[float] | str:
        return embed_input(args, state, text)

    mcp = build_mcp(dispatch, state, embed)
    mcp_app = mcp.http_app(path="/mcp", stateless_http=True, json_response=True)
    _reject_legacy_initialize(mcp_app)
    async def models(request: Request) -> Response:
        return _models(request, state)

    async def model(request: Request) -> Response:
        return _one_model(request, state)

    async def props(request: Request) -> Response:
        return _props(request, state)

    async def release(request: Request) -> Response:
        return await _release(request, args, state)

    async def pipelines_close(_request: Request) -> Response:
        return await _pipelines_close(args, state)

    async def pipelines_reload(_request: Request) -> Response:
        return await _pipelines_reload(args, state)

    async def resume(request: Request) -> Response:
        return await _resume(request, state)

    async def chat(request: Request) -> Response:
        return await _locked(request, args, state, "chat")

    async def responses(request: Request) -> Response:
        return await _locked(request, args, state, "responses")

    async def response_item(request: Request) -> Response:
        from favlo.responses import stored_response

        found = stored_response(state, request.path_params["response_id"])
        if found is None:
            return _error(404, "not found", "not_found")
        return _json_response(found)

    async def response_delete(request: Request) -> Response:
        from favlo.responses import drop_response

        identifier = request.path_params["response_id"]
        if not drop_response(state, identifier):
            return _error(404, "not found", "not_found")
        return _json_response({"id": identifier, "object": "response", "deleted": True})

    async def conversations(request: Request) -> Response:
        from favlo.responses import open_conversation

        return _json_response(open_conversation(state))

    async def embeddings(request: Request) -> Response:
        return await _locked(request, args, state, "embed")

    async def media_dispatch(request: Request) -> Response:
        try:
            parsed = await request.json()
        except (json.JSONDecodeError, ValueError):
            return _error(400, "request body must be an object", "invalid_request_error")
        if not isinstance(parsed, dict):
            return _error(400, "request body must be an object", "invalid_request_error")
        kind = parsed.get("kind")
        body = parsed.get("body")
        if kind not in {"image", "video", "music", "voice"} or not isinstance(body, dict):
            return _error(400, "kind and body are required", "invalid_request_error")

        def work() -> Any:
            return dispatch_kind(args, state, str(kind), body, "")

        try:
            payload = await asyncio.to_thread(work)
        except Exception as exc:
            return _error(500, str(exc), type(exc).__name__)
        if not isinstance(payload, dict):
            return _error(500, "the pipeline wrote no reply", "RuntimeError")
        if payload.get("status") == "cancelled":
            return _json_response({"status": "cancelled"})
        from favlo.media_result import pack_media

        try:
            packed = pack_media(payload, state)
        except RuntimeError as exc:
            return _error(500, str(exc), "RuntimeError")
        encoded = json.dumps(packed).encode()
        return Response(encoded, status_code=200, media_type="application/json")

    routes = [
        Route("/v1/models", models, methods=["GET"]),
        Route("/v1/models/{model_id:path}", model, methods=["GET"]),
        Route("/props", props, methods=["GET"]),
        Route("/v1/props", props, methods=["GET"]),
        Route("/v1/release", release, methods=["POST"]),
        Route("/v1/resume", resume, methods=["POST"]),
        Route("/v1/pipelines/close", pipelines_close, methods=["POST"]),
        Route("/v1/pipelines/reload", pipelines_reload, methods=["POST"]),
        Route("/v1/chat/completions", chat, methods=["POST"]),
        Route("/v1/responses", responses, methods=["POST"]),
        Route("/v1/responses/{response_id}", response_item, methods=["GET"]),
        Route("/v1/responses/{response_id}", response_delete, methods=["DELETE"]),
        Route("/v1/conversations", conversations, methods=["POST"]),
        Route("/v1/embeddings", embeddings, methods=["POST"]),
        Route("/v1/dispatch", media_dispatch, methods=["POST"]),
        *mcp_app.routes,
    ]
    return _QuietCancel(Starlette(routes=routes, lifespan=mcp_app.lifespan))


def _models(_request: Request, state: dict[str, Any]) -> Response:
    from favlo.auto_route import auto_row

    rows = served_model_objects(resident=state.get("record"))
    rows.append(auto_row())
    return _json_response({"object": "list", "data": rows})


def _one_model(request: Request, state: dict[str, Any]) -> Response:
    from favlo.auto_route import PUBLIC_ID, auto_row

    model_id = request.path_params["model_id"]
    if model_id == PUBLIC_ID:
        return _json_response(auto_row())
    try:
        row = one_model(model_id, resident=state.get("record"))
    except LookupError as exc:
        return _error(404, str(exc), "not_found")
    return _json_response(row)


def _props(request: Request, state: dict[str, Any]) -> Response:
    from favlo.auto_route import PUBLIC_ID, auto_map

    model = request.query_params.get("model")
    if model == PUBLIC_ID:
        mapping = auto_map()
        model = mapping.get("default") if mapping else None
        if not model:
            return _error(404, "auto is not configured", "not_found")
    try:
        payload = model_props(model, resident=state.get("record"))
    except LookupError as exc:
        return _error(404, str(exc), "not_found")
    if request.query_params.get("model") == PUBLIC_ID:
        payload["model_alias"] = PUBLIC_ID
    return _json_response(payload)


async def _release(request: Request, args: Any, state: dict[str, Any]) -> Response:
    from favlo.listener import _smoke_held

    pid, error = await _pid(request)
    if error is not None:
        return error
    lock: threading.Lock = state.setdefault("lock", threading.Lock())
    if not lock.acquire(blocking=False):
        return _error(409, "a request is open", "busy")
    try:
        holder = state.get("smoke_hold")
        if _smoke_held(state) and holder != pid:
            return _error(409, "a smoke hold is active", "busy")
        try:
            closed = drop_runtime(state, args)
        except Exception as exc:
            return _error(500, str(exc), type(exc).__name__)
        state["smoke_hold"] = pid
        return _json_response({"released": True, "closed": closed})
    finally:
        lock.release()


async def _resume(request: Request, state: dict[str, Any]) -> Response:
    from favlo.listener import _smoke_held

    pid, error = await _pid(request)
    if error is not None:
        return error
    lock: threading.Lock = state.setdefault("lock", threading.Lock())
    if not lock.acquire(blocking=False):
        return _error(409, "a request is open", "busy")
    try:
        holder = state.get("smoke_hold")
        if _smoke_held(state) and holder != pid:
            return _error(409, "a smoke hold is active", "busy")
        state["smoke_hold"] = None
        return _json_response({"resumed": True})
    finally:
        lock.release()


async def _pipelines_close(args: Any, state: dict[str, Any]) -> Response:
    """Close every runtime and leave ``POST /mcp`` up. A live smoke hold is refused."""
    from favlo.listener import _smoke_held
    from favlo.pipelines import pipelines

    if _smoke_held(state):
        return _error(409, "a smoke hold is active", "busy")
    _prepare_listener(state)
    try:
        closed = await asyncio.to_thread(pipelines.close, state, args)
    except Exception as exc:
        return _error(500, str(exc), type(exc).__name__)
    return _json_response({"unloaded": True, "closed": closed})


async def _pipelines_reload(args: Any, state: dict[str, Any]) -> Response:
    """Close every runtime, drop the queues, and drop imported pipeline modules."""
    from favlo.pipelines import pipelines

    _prepare_listener(state)
    try:
        closed, modules = await asyncio.to_thread(pipelines.reload, state, args)
        remount = state.get("remount_media")
        if callable(remount):
            await asyncio.to_thread(remount)
    except Exception as exc:
        return _error(500, str(exc), type(exc).__name__)
    return _json_response({"reloaded": True, "closed": closed, "modules": modules})


async def _locked(request: Request, args: Any, state: dict[str, Any], kind: str) -> Response:
    raw, error = await _read_body(request)
    if error is not None:
        return error
    disconnected = threading.Event()
    finished = threading.Event()
    reply = LiveReply(disconnected)

    async def watch() -> None:
        while not finished.is_set():
            message = await request.receive()
            if message["type"] == "http.disconnect":
                disconnected.set()
                return

    watcher = asyncio.create_task(watch())

    def work() -> None:
        try:
            _run_locked(args, state, kind, request.headers.get("content-type", ""), raw, reply)
        finally:
            reply.finish_stream()
            finished.set()

    asyncio.create_task(asyncio.to_thread(work))
    await asyncio.to_thread(reply.ready.wait)
    if reply.kind == "json":
        watcher.cancel()
        return Response(reply.encoded, status_code=reply.status, media_type="application/json")
    if disconnected.is_set() and not reply.started:
        watcher.cancel()
        return Response(status_code=204)

    async def chunks():
        try:
            while True:
                item = await asyncio.to_thread(reply.pull)
                if item is None:
                    break
                if item == b"":
                    continue
                yield item
        finally:
            watcher.cancel()

    # MAF AG-UI transport keepalive: sse-starlette ping comments, not protocol events.
    return EventSourceResponse(
        chunks(),
        ping=_STREAM_KEEPALIVE_SECONDS,
        ping_message_factory=lambda: ServerSentEvent(comment=_STREAM_KEEPALIVE_COMMENT),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


_MEDIA_KINDS = frozenset({"image", "video", "music", "voice"})


def _prepare_listener(state: dict[str, Any]) -> None:
    admission(state)
    state.setdefault("lock", threading.Lock())
    state.setdefault("cancel", threading.Event())
    state.setdefault("media_task", None)
    state.setdefault("media_yield", False)
    state.setdefault("media_tasks", {})
    state.setdefault("media_order", [])


def _run_locked(
    args: Any,
    state: dict[str, Any],
    kind: str,
    content_type: str,
    raw: bytes,
    reply: LiveReply,
) -> None:
    _prepare_listener(state)
    ticket = None
    from favlo.schedule import disconnect_event

    cancel = disconnect_event(kind, getattr(reply, "disconnected", None))
    try:
        if _admits_with_foreground(kind):
            ticket = admit(state, kind, cancel=cancel)
            if ticket is None:
                if cancel is not None and cancel.is_set():
                    return
                _leave_cleared(reply)
                return
        if cancel is not None and cancel.is_set():
            return
        if kind in _MEDIA_KINDS:
            _run_media(args, state, kind, content_type, raw, reply)
        else:
            _run_once(args, state, kind, content_type, raw, reply)
    finally:
        if ticket is not None:
            release_admission(state, ticket)


def _admits_with_foreground(kind: str) -> bool:
    """Language and embeddings take a ticket before the handler. Media admits inside its slice loop."""
    from favlo.schedule import _foreground

    return _foreground(kind)


def _run_media(
    args: Any,
    state: dict[str, Any],
    kind: str,
    content_type: str,
    raw: bytes,
    reply: LiveReply,
) -> None:
    """Run one media call. Resume it only after higher deques drain."""
    from favlo.listener import _video_body

    try:
        if kind in {"video", "music"}:
            body = _video_body(content_type, raw)
        else:
            parsed = json.loads(raw or b"{}")
            if not isinstance(parsed, dict):
                message = "request body must be an object"
                raise ValueError(message)
            body = parsed
        queue = media_queue_for(kind, body)
    except LookupError as exc:
        reply.json(404, {"error": {"message": str(exc), "type": "not_found"}})
        return
    except (json.JSONDecodeError, ValueError) as exc:
        reply.json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
        return
    epoch = admission_epoch(state)
    state["media_queue"] = queue
    try:
        while True:
            ticket = admit(state, queue)
            if ticket is None:
                _leave_cleared(reply)
                return
            try:
                if admission_epoch(state) != epoch:
                    _leave_cleared(reply)
                    return
                state["media_yield"] = False
                _run_once(args, state, kind, content_type, raw, reply)
                if admission_epoch(state) != epoch:
                    _discard_output(state, reply.payload)
                    _leave_cleared(reply)
                    return
                if state["cancel"].is_set():
                    _discard_output(state, reply.payload)
                    return
                if state.get("media_yield") or _paused(state, reply):
                    _mark_paused(state)
                    continue
                return
            finally:
                release_admission(state, ticket)
    finally:
        if state.get("resident_ttl_disarmed"):
            arm_resident_ttl(state, args)


def _run_once(
    args: Any,
    state: dict[str, Any],
    kind: str,
    content_type: str,
    raw: bytes,
    reply: LiveReply,
) -> None:
    from favlo.listener import (
        _log,
        _report_failure,
        _schedule_pipeline_heartbeat,
        _smoke_held,
        _video_body,
    )

    lock: threading.Lock = state["lock"]
    holds = False
    if not lock.acquire(blocking=False):
        _log("waiting for the open request")
        lock.acquire()
    holds = True
    wire = reply
    if state.get("unload"):
        lock.release()
        holds = False
        if not reply.started and not _client_left(reply):
            reply.json(409, {"error": {"message": "the pipeline is closing", "type": "busy"}})
        return
    opened = False
    selection = None
    model = ""
    body: dict[str, Any] = {}
    embed_child = None
    drop_embed = False
    park_embed = False
    yielded = False
    try:
        if kind in {"chat", "responses"} and _client_left(wire):
            return
        if kind in _MEDIA_KINDS and foreground_busy(state):
            state["media_yield"] = True
            yielded = True
            return
        if kind in _MEDIA_KINDS and state.get("media_queue") == "bulk" and media_busy(state):
            state["media_yield"] = True
            yielded = True
            return
        if kind in _MEDIA_KINDS:
            _clear_paused(state)
        if _smoke_held(state):
            reply.json(
                503,
                {"error": {"message": "the gpu is held for a pipeline smoke", "type": "busy"}},
            )
            return
        try:
            if kind in {"video", "music"}:
                body = _video_body(content_type, raw)
            else:
                parsed = json.loads(raw or b"{}")
                if not isinstance(parsed, dict):
                    message = "request body must be an object"
                    raise ValueError(message)
                body = parsed
        except (json.JSONDecodeError, ValueError) as exc:
            reply.json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
            return
        dispatch = kind
        asked = ""
        if kind == "chat":
            from favlo.responses import ChatWire, RequestError, chat_to_responses

            try:
                body = chat_to_responses(body)
            except RequestError as exc:
                reply.json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                return
            reply = ChatWire(reply)
            dispatch = "responses"
        elif kind == "responses":
            from favlo.responses import ResponseWire

            reply = ResponseWire(reply)
        if kind in {"chat", "responses"}:
            from favlo.auto_route import AutoRouteError, is_auto, prepare, request_label

            if is_auto(body):
                asked = "auto"
                try:
                    body = prepare(body, state)
                except AutoRouteError as exc:
                    reply.json(404, {"error": {"message": str(exc), "type": "not_found"}})
                    return
        try:
            prepared = open_for(kind if kind not in {"chat", "responses"} else "responses", body, state, args)
        except LookupError as exc:
            concrete = _request_model(None, body)
            model = request_label(concrete) if asked else concrete
            _log(_request_edge("request open", model))
            opened = True
            reply.json(404, {"error": {"message": str(exc), "type": "not_found"}})
            return
        selection = prepared.selection
        runtime = prepared.runtime
        module = prepared.module
        embed_child = prepared.embed_child
        drop_embed = prepared.drop_embed
        park_embed = prepared.park_embed
        if selection is not None:
            reply.model_id = selection.requested_id
        concrete = _request_model(selection, body)
        model = request_label(concrete) if asked else concrete
        _log(_request_edge("request open", model))
        opened = True
        if runtime is None or module is None:
            reply.json(404, {"error": {"message": "no model is loaded", "type": "not_found"}})
            return
        named = body.pop("handler", None) if isinstance(body, dict) else None
        call = handler_for(dispatch, module, named if isinstance(named, str) else None)
        if call is None:
            if kind in {"chat", "responses"}:
                name = state.get("pipeline") or "pipeline"
                reply.json(
                    500,
                    {
                        "error": {
                            "message": f"{name} does not complete a chat",
                            "type": "RuntimeError",
                        }
                    },
                )
            else:
                reply.json(404, {"error": {"message": "not found"}})
            return
        if kind in {"chat", "responses"} and _client_left(wire):
            return
        if kind in {"chat", "responses"}:
            from favlo.request_meter import reset

            reset()
        try:
            call(reply, runtime, body, selection, args, state)
        except KeyError as exc:
            if not reply.started:
                reply.json(404, {"error": {"message": str(exc), "type": "not_found"}})
        except LookupError as exc:
            if not reply.started:
                reply.json(404, {"error": {"message": str(exc), "type": "not_found"}})
        except Exception as exc:
            from favlo.pipeline_worker import ChildExited

            if isinstance(exc, ChildExited) and embed_child is None:
                _abandon_child(state, args)
            else:
                console = getattr(embed_child, "console", None) if embed_child is not None else None
                if console is None:
                    console = getattr(state.get("runtime"), "console", None)
                _report_failure(console)
            if not reply.started and not _client_left(wire):
                reply.json(500, {"error": {"message": str(exc), "type": type(exc).__name__}})
    finally:
        if kind in {"chat", "responses"}:
            from favlo.request_meter import finish

            finish()
        try:
            if park_embed and (embed_child is not None or drop_embed):
                park_embed_child(
                    state,
                    args,
                    child=embed_child,
                    drop_resident=bool(drop_embed and embed_child is None),
                    folder=getattr(selection, "folder", None) if selection is not None else None,
                    pipeline=getattr(selection, "pipeline", None) if selection is not None else None,
                )
            elif embed_child is not None:
                close_embed(embed_child, args)
            elif drop_embed:
                drop_runtime(state, args)
            if opened:
                flush = getattr(getattr(args, "console_ui", None), "flush", None)
                if callable(flush):
                    flush()
                _log(_request_edge("request closed", model))
            module = state.get("module")
            runtime = state.get("runtime")
            _touch_job(state, reply)
        finally:
            if holds:
                lock.release()
        if opened and kind != "embed":
            _schedule_pipeline_heartbeat(module, runtime, selection)
        if (
            kind != "embed"
            and state.get("resident_ttl_disarmed")
            and not yielded
            and not _paused(state, reply)
        ):
            arm_resident_ttl(state, args)
        if not reply.started and not state.get("media_yield") and not _client_left(wire):
            reply.json(
                500,
                {"error": {"message": "the pipeline wrote no reply", "type": "RuntimeError"}},
            )


def _request_model(selection: Any, body: dict[str, Any]) -> str:
    """Model id for the request open/closed line."""
    requested = getattr(selection, "requested_id", None)
    if isinstance(requested, str) and requested:
        return requested
    model = body.get("model")
    return model if isinstance(model, str) else ""


def _request_edge(edge: str, model: str) -> str:
    """``request open`` / ``request closed`` with the model when known."""
    return f"{edge} {model}" if model else edge


def _abandon_child(state: dict[str, Any], args: Any) -> None:
    """Drop a pipeline process that exited on its own and sweep its owners."""
    from favlo.pipeline_worker import PipelineChild

    runtime = state.get("runtime")
    if isinstance(runtime, PipelineChild):
        drop_runtime(state, args)


def _client_left(reply: Any) -> bool:
    """True when the HTTP client has already gone. A wrapper has no event of its own."""
    flag = getattr(reply, "disconnected", None)
    return isinstance(flag, threading.Event) and flag.is_set()


def _leave_cleared(reply: LiveReply) -> None:
    """A flushed waiter leaves. A call that already started reports cancelled."""
    if reply.started:
        reply.json(200, {"status": "cancelled"})
        return
    reply.json(409, {"error": {"message": "the queue was cleared", "type": "busy"}})


def _paused(state: dict[str, Any], reply: LiveReply) -> bool:
    """A slice left the job in progress. The task stays on this call until it finishes.

    The chat that asked for the pause may already have left, so ``preempt`` can
    be clear. The next slice runs only after the foreground queue drains.
    """
    del state
    payload = reply.payload
    return isinstance(payload, dict) and payload.get("status") == "in_progress"


def _mark_paused(state: dict[str, Any]) -> None:
    record = _task_record(state)
    if record is not None:
        record["paused"] = True


def _clear_paused(state: dict[str, Any]) -> None:
    record = _task_record(state)
    if record is not None:
        record["paused"] = False


def _touch_job(state: dict[str, Any], reply: LiveReply) -> None:
    record = _task_record(state)
    if record is not None and isinstance(reply.payload, dict):
        record["job"] = reply.payload


def _task_record(state: dict[str, Any]) -> dict[str, Any] | None:
    task_id = state.get("media_task")
    if not isinstance(task_id, str) or not task_id:
        return None
    record = state["media_tasks"].get(task_id)
    if isinstance(record, dict):
        return record
    return None


def _discard_output(state: dict[str, Any], payload: Any) -> None:
    if not isinstance(payload, dict):
        return
    from pathlib import Path

    from favlo.images import image_path, source_path
    from favlo.media_meta import drop_media
    from favlo.music import music_dir
    from favlo.trash import trash_path
    from favlo.videos import source_path as video_source
    from favlo.videos import video_path
    from favlo.voice import voice_dir

    data = payload.get("data")
    if isinstance(data, list):
        home = state.get("image_home")
        root = home if isinstance(home, Path) else None
        if root is not None:
            for item in data:
                if not isinstance(item, dict) or not isinstance(item.get("id"), str):
                    continue
                for path_of in (image_path, source_path):
                    try:
                        trash_path(path_of(root, item["id"]))
                    except (OSError, ValueError):
                        continue
                drop_media(root, "image", item["id"])
    item_id = payload.get("id")
    if not isinstance(item_id, str):
        return
    if item_id.startswith("video_"):
        home = state.get("video_home")
        root = home if isinstance(home, Path) else None
        if root is None:
            return
        try:
            trash_path(video_source(root, item_id))
            trash_path(video_path(root, item_id))
        except (OSError, ValueError):
            return
        drop_media(root, "video", item_id)
    if item_id.startswith("music_"):
        home = state.get("music_home")
        root = home if isinstance(home, Path) else None
        if root is None:
            return
        folder = music_dir(root)
        for suffix in ("wav", "mp3", "flac"):
            try:
                trash_path(folder / f"{item_id}.{suffix}")
            except OSError:
                continue
        drop_media(root, "music", item_id)
    if item_id.startswith("voice_"):
        home = state.get("voice_home")
        root = home if isinstance(home, Path) else None
        if root is None:
            return
        folder = voice_dir(root)
        for suffix in ("wav", "mp3", "flac"):
            try:
                trash_path(folder / f"{item_id}.{suffix}")
            except OSError:
                continue
        drop_media(root, "voice", item_id)


def dispatch_kind(
    args: Any,
    state: dict[str, Any],
    kind: str,
    body: dict[str, Any],
    task_id: str = "",
) -> Any:
    _prepare_listener(state)
    if task_id:
        record = state["media_tasks"].get(task_id)
        if isinstance(record, dict):
            if record.get("dropped"):
                return {"status": "cancelled"}
            record["started"] = True
            record["paused"] = False
        state["cancel"].clear()
        state["media_task"] = task_id
    reply = LiveReply(threading.Event())
    try:
        _run_locked(args, state, kind, "application/json", json.dumps(body).encode(), reply)
    finally:
        if task_id and state.get("media_task") == task_id:
            state["media_task"] = None
    if state["cancel"].is_set():
        state["cancel"].clear()
        return {"status": "cancelled"}
    payload = reply.payload
    if not isinstance(payload, dict):
        message = "the pipeline wrote no reply"
        raise RuntimeError(message)
    if reply.status >= 400:
        raise RuntimeError(_error_message(payload))
    if payload.get("status") == "failed":
        raise RuntimeError(_error_message(payload))
    return payload


def _error_message(payload: dict[str, Any]) -> str:
    error = payload.get("error")
    if isinstance(error, dict) and isinstance(error.get("message"), str):
        return error["message"]
    return "the pipeline failed"


async def _pid(request: Request) -> tuple[int, Response | None]:
    try:
        body = await request.json()
    except (json.JSONDecodeError, ValueError):
        return 0, _error(400, "pid is required", "bad_request")
    pid = body.get("pid") if isinstance(body, dict) else None
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return 0, _error(400, "pid is required", "bad_request")
    return pid, None


async def _read_body(request: Request) -> tuple[bytes, Response | None]:
    raw = await request.body()
    if len(raw) > _MAX_BODY:
        return b"", _error(413, "request body is too large", "invalid_request_error")
    return raw, None


def _json_response(payload: dict[str, Any], status: int = 200) -> Response:
    blob = json.dumps(payload).encode()
    return Response(blob, status_code=status, media_type="application/json")


def _error(
    status: int,
    message: str,
    kind: str = "invalid_request_error",
    param: str | None = None,
) -> Response:
    error: dict[str, Any] = {"message": message, "type": kind}
    if param is not None:
        error["param"] = param
    return _json_response({"error": error}, status)
