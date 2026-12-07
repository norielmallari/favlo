"""Expert firing log. The forward only adds integers on the device.

The lull copies the finished histogram and writes one SQLite transaction.
It does not change an expert's width.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

LAYERS = 40
EXPERTS = 256
QUIET_SECONDS = 0.25

_lock = threading.Lock()
_pending: dict[int, list[tuple[str, RouteScratch]]] = {}


class RouteScratch:
    """Host copy of one request. The device histogram is the source."""

    def __init__(self, layers: int = LAYERS, experts: int = EXPERTS) -> None:
        self.layers = layers
        self.experts = experts
        self.prefill = np.zeros((layers, experts), dtype=np.uint32)
        self.decode = np.zeros((layers, experts), dtype=np.uint32)
        self.prefill_tokens = 0
        self.decode_tokens = 0
        self._clear_turn()

    def begin(self) -> None:
        self.prefill.fill(0)
        self.decode.fill(0)
        self.prefill_tokens = 0
        self.decode_tokens = 0
        self._clear_turn()

    def note_turn(
        self,
        *,
        cached_tokens: int,
        finished_at: int,
        prefill_seconds: float,
        decode_seconds: float,
        fp8_experts: int,
        fp4_experts: int,
        int2_experts: int,
    ) -> None:
        self.cached_tokens = int(cached_tokens)
        self.finished_at = int(finished_at)
        self.prefill_seconds = float(prefill_seconds)
        self.decode_seconds = float(decode_seconds)
        self.fp8_experts = int(fp8_experts)
        self.fp4_experts = int(fp4_experts)
        self.int2_experts = int(int2_experts)

    def _clear_turn(self) -> None:
        self.cached_tokens = 0
        self.finished_at = 0
        self.prefill_seconds = 0.0
        self.decode_seconds = 0.0
        self.fp8_experts = 0
        self.fp4_experts = 0
        self.int2_experts = 0

    def snapshot(self) -> RouteScratch:
        snap = RouteScratch(self.layers, self.experts)
        snap.prefill = self.prefill.copy()
        snap.decode = self.decode.copy()
        snap.prefill_tokens = self.prefill_tokens
        snap.decode_tokens = self.decode_tokens
        snap.cached_tokens = self.cached_tokens
        snap.finished_at = self.finished_at
        snap.prefill_seconds = self.prefill_seconds
        snap.decode_seconds = self.decode_seconds
        snap.fp8_experts = self.fp8_experts
        snap.fp4_experts = self.fp4_experts
        snap.int2_experts = self.int2_experts
        return snap


class FiringStore:
    """SQLite log beside the telemetry directory."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(
            """
            CREATE TABLE IF NOT EXISTS request (
                id INTEGER PRIMARY KEY,
                record TEXT NOT NULL,
                prefill_tokens INTEGER NOT NULL,
                decode_tokens INTEGER NOT NULL,
                complete INTEGER NOT NULL,
                cached_tokens INTEGER NOT NULL DEFAULT 0,
                finished_at INTEGER NOT NULL DEFAULT 0,
                prefill_seconds REAL NOT NULL DEFAULT 0,
                decode_seconds REAL NOT NULL DEFAULT 0,
                fp8_experts INTEGER NOT NULL DEFAULT 0,
                fp4_experts INTEGER NOT NULL DEFAULT 0,
                int2_experts INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS layer_hits (
                request_id INTEGER NOT NULL,
                layer INTEGER NOT NULL,
                prefill BLOB NOT NULL,
                decode BLOB NOT NULL,
                PRIMARY KEY (request_id, layer)
            );
            """
        )

    def close(self) -> None:
        self._db.close()

    def commit_request(self, record: str, routes: RouteScratch) -> None:
        with self._db:
            cur = self._db.execute(
                "INSERT INTO request ("
                " record, prefill_tokens, decode_tokens, complete,"
                " cached_tokens, finished_at, prefill_seconds, decode_seconds,"
                " fp8_experts, fp4_experts, int2_experts"
                ") VALUES (?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record,
                    int(routes.prefill_tokens),
                    int(routes.decode_tokens),
                    int(routes.cached_tokens),
                    int(routes.finished_at),
                    float(routes.prefill_seconds),
                    float(routes.decode_seconds),
                    int(routes.fp8_experts),
                    int(routes.fp4_experts),
                    int(routes.int2_experts),
                ),
            )
            request_id = int(cur.lastrowid or 0)
            for layer in range(routes.layers):
                self._db.execute(
                    "INSERT INTO layer_hits (request_id, layer, prefill, decode)"
                    " VALUES (?, ?, ?, ?)",
                    (
                        request_id,
                        layer,
                        routes.prefill[layer].tobytes(),
                        routes.decode[layer].tobytes(),
                    ),
                )


def telemetry_dir(folder: str) -> Path:
    name = Path(folder).name
    if name in ("", ".", ".."):
        message = "firing folder is empty"
        raise ValueError(message)
    return Path.home() / ".favlo" / "telemetry" / name


def _store(folder: str) -> FiringStore:
    return FiringStore(telemetry_dir(folder) / "firing.sqlite")


def _width_counts(engine: Any) -> tuple[int, int, int]:
    """fp8, fp4, and int2 on the 40 language layers. int2 stays 0."""
    raw = getattr(engine, "widths", None)
    if raw is None:
        return 0, LAYERS * EXPERTS, 0
    plane = np.asarray(raw, dtype=np.uint8).reshape(-1)[: LAYERS * EXPERTS]
    return int(np.count_nonzero(plane == 8)), int(np.count_nonzero(plane == 4)), 0


def _stamp_turn(routes: RouteScratch, runtime: Any, engine: Any) -> None:
    fp8, fp4, int2 = _width_counts(engine)
    routes.note_turn(
        cached_tokens=int(getattr(runtime, "_cached_tokens", 0) or 0),
        finished_at=int(time.time()),
        prefill_seconds=float(getattr(runtime, "_prefill_seconds", 0.0) or 0.0),
        decode_seconds=float(getattr(runtime, "_decode_seconds", 0.0) or 0.0),
        fp8_experts=fp8,
        fp4_experts=fp4,
        int2_experts=int2,
    )


def open_request(runtime: Any) -> None:
    runtime._turn_done = False
    runtime._firing_open = True
    engine = getattr(runtime, "engine", None)
    if engine is None:
        return
    routes = getattr(engine, "routes", None)
    if routes is not None:
        routes.begin()
    bind = getattr(engine, "_bind_route_plane", None)
    plane = int(getattr(engine, "_route_plane", 0) or 0)
    if callable(bind):
        bind(plane)
    clear = getattr(engine, "_clear_route_hist", None)
    if callable(clear):
        clear(plane)


def finish_request(runtime: Any, selection: Any, *, complete: bool) -> None:
    """Copy the histogram now. The lull writes it after the request returns."""
    runtime._firing_open = False
    engine = getattr(runtime, "engine", None)
    routes = getattr(engine, "routes", None) if engine is not None else None
    if routes is None or engine is None:
        return
    clear = getattr(engine, "_clear_route_hist", None)
    if not complete or not getattr(runtime, "_turn_done", False):
        routes.begin()
        if callable(clear):
            clear()
        return
    pull = getattr(engine, "_pull_route_hist", None)
    finished = int(getattr(engine, "_route_plane", 0) or 0)
    if callable(pull):
        pull(finished)
    _stamp_turn(routes, runtime, engine)
    snap = routes.snapshot()
    routes.begin()
    if callable(clear):
        clear(finished)
    bind = getattr(engine, "_bind_route_plane", None)
    nxt = 1 - (finished % 2)
    if callable(bind):
        bind(nxt)
    if callable(clear):
        clear(nxt)
    record = str(getattr(getattr(runtime, "record", None), "root", ""))
    folder = str(getattr(selection, "folder", "") or "")
    if not folder and record:
        folder = Path(record).name
    token = id(runtime)
    with _lock:
        _pending.setdefault(token, []).append((record, snap))
    runtime._idle_heartbeat = (folder, record, token)


def _lull(runtime: Any, folder: str, record: str, token: int) -> None:
    time.sleep(QUIET_SECONDS)
    with _lock:
        batch = _pending.pop(token, [])
    if not batch or not folder:
        return
    store = _store(folder)
    try:
        for identity, snap in batch:
            if identity != record:
                continue
            store.commit_request(identity, snap)
    finally:
        store.close()


def idle_heartbeat(runtime: Any, selection: Any = None) -> None:
    """Write the finished request. The listener calls this after the reply."""
    del selection
    job = getattr(runtime, "_idle_heartbeat", None)
    if job is None:
        return
    runtime._idle_heartbeat = None
    _lull(runtime, *job)
