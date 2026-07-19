from fastapi import APIRouter
from fastapi.responses import JSONResponse

from lumon.chat.engine import models_loaded
from lumon.ingest.sync import all_files
from lumon.api.state import state
from lumon.ingest.orphans import get_orphan_warnings

router = APIRouter()


def _doc_count() -> int:
    return len(all_files())


def _health_status() -> str:
    if not models_loaded():
        return "degraded"
    if state.index_worker.is_indexing:
        return "indexing"
    return "ready"


def health_body() -> dict:
    last = state.index_worker.last_sync_at
    return {
        "status": _health_status(),
        "models_loaded": models_loaded(),
        "doc_count": _doc_count(),
        "last_sync_at": last.isoformat() if last else None,
        "orphan_warnings": get_orphan_warnings(),
    }


@router.get("/health")
def health():
    body = health_body()
    status_code = 200 if body["status"] in ("ready", "indexing", "degraded") else 503
    return JSONResponse(content=body, status_code=status_code)
