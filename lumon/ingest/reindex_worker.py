"""Background full re-index with progress reporting."""
from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable

import structlog

log = structlog.get_logger(__name__)


@dataclass
class ReindexState:
    status: str = "idle"  # idle | running | done | error
    progress: float = 0.0
    current_file: str = ""
    message: str = ""
    files_total: int = 0
    files_done: int = 0
    error: str = ""
    started_at: str | None = None
    finished_at: str | None = None
    listeners: list[asyncio.Queue] = field(default_factory=list)


class ReindexWorker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state = ReindexState()
        self._task: asyncio.Task | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    def snapshot(self) -> dict:
        with self._lock:
            s = self._state
            return {
                "status": s.status,
                "progress": round(s.progress, 1),
                "current_file": s.current_file,
                "message": s.message,
                "files_total": s.files_total,
                "files_done": s.files_done,
                "error": s.error,
                "started_at": s.started_at,
                "finished_at": s.finished_at,
            }

    def is_running(self) -> bool:
        with self._lock:
            return self._state.status == "running"

    async def start(self, rebuild_fn: Callable) -> dict:
        if self.is_running():
            return {"started": False, "message": "Re-index already running", **self.snapshot()}

        self._loop = asyncio.get_running_loop()
        self._task = asyncio.create_task(self._run(rebuild_fn))
        return {"started": True, "message": "Re-index started", **self.snapshot()}

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=64)
        with self._lock:
            self._state.listeners.append(q)
        return q

    def _unsubscribe(self, q: asyncio.Queue) -> None:
        with self._lock:
            if q in self._state.listeners:
                self._state.listeners.remove(q)

    def _emit(self, payload: dict) -> None:
        with self._lock:
            listeners = list(self._state.listeners)
        for q in listeners:
            try:
                q.put_nowait(payload)
            except asyncio.QueueFull:
                pass

    def _update(self, **kwargs) -> None:
        with self._lock:
            for k, v in kwargs.items():
                setattr(self._state, k, v)
        self._emit(self.snapshot())

    async def _run(self, rebuild_fn: Callable) -> None:
        self._update(
            status="running",
            progress=0.0,
            current_file="",
            message="Starting re-index…",
            files_total=0,
            files_done=0,
            error="",
            started_at=datetime.now(timezone.utc).isoformat(),
            finished_at=None,
        )

        def progress(done: int, total: int, current: str) -> None:
            pct = (done / total * 100.0) if total else 0.0
            self._update(
                progress=pct,
                files_total=total,
                files_done=done,
                current_file=current,
                message=f"Indexing {current} ({done}/{total})" if total else "Preparing…",
            )

        try:
            await asyncio.to_thread(rebuild_fn, progress)
            self._update(
                status="done",
                progress=100.0,
                message="Re-index complete.",
                finished_at=datetime.now(timezone.utc).isoformat(),
            )
            self._emit({**self.snapshot(), "type": "done", "index_ready": True})
        except Exception as exc:
            log.exception("reindex_failed")
            self._update(
                status="error",
                error=str(exc),
                message=f"Re-index failed: {exc}",
                finished_at=datetime.now(timezone.utc).isoformat(),
            )
            self._emit({**self.snapshot(), "type": "error"})
