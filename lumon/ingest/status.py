"""In-memory ingestion pipeline status (polled via GET /files)."""
from __future__ import annotations

import threading
from typing import Any

_lock = threading.Lock()
_pipeline: dict[str, dict[str, Any]] = {}


def set_file_status(
    rel_path: str,
    *,
    status: str,
    stage: str | None = None,
    reason: str | None = None,
) -> None:
    with _lock:
        entry = _pipeline.setdefault(rel_path, {})
        entry["status"] = status
        if stage is not None:
            entry["stage"] = stage
        if reason is not None:
            entry["failure_reason"] = reason
        elif status != "failed":
            entry.pop("failure_reason", None)


def get_file_status(rel_path: str) -> dict[str, Any]:
    with _lock:
        return dict(_pipeline.get(rel_path, {}))


def clear_file_status(rel_path: str) -> None:
    with _lock:
        _pipeline.pop(rel_path, None)


def any_in_pipeline() -> bool:
    with _lock:
        return any(
            e.get("status") in ("queued", "processing")
            for e in _pipeline.values()
        )
