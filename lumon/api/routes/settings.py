"""Settings API — read and update runtime configuration."""
from __future__ import annotations

import structlog
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from config.settings import settings
from config.settings_store import apply_to_settings, public_view, validate_updates
from lumon.api.state import state
from lumon.chat.engine import build_chat_engine, get_retriever
from lumon.ingest.indexer import reload_models, rebuild_index_from_scratch
from lumon.ingest.sync import load_parents

router = APIRouter()
log = structlog.get_logger(__name__)


class SettingsUpdate(BaseModel):
    settings: dict


def _reload_runtime(*, models: bool = False, reranker: bool = False) -> None:
    if models:
        reload_models()
    retriever = get_retriever()
    if reranker and retriever:
        retriever.reload_reranker()
    if retriever:
        retriever.reload_bm25()
        retriever.invalidate_cache()


@router.get("/settings")
def get_settings():
    return public_view(settings)


@router.patch("/settings")
def update_settings(body: SettingsUpdate):
    coerced, errors = validate_updates(body.settings)
    if errors:
        raise HTTPException(status_code=400, detail={"errors": errors})

    if not coerced:
        return {"applied": False, "message": "No changes", "requires_reindex": False}

    flags = apply_to_settings(settings, coerced)
    needs_models = flags["requires_model_reload"] or any(
        k.startswith("llm_") for k in coerced
    )
    needs_reranker = "reranker_model_name" in coerced

    if needs_models or needs_reranker:
        _reload_runtime(models=needs_models, reranker=needs_reranker)

    log.info("settings_updated", keys=list(coerced.keys()), flags=flags)
    return {
        "applied": True,
        "updated": list(coerced.keys()),
        "requires_reindex": flags["requires_reindex"],
        "requires_model_reload": needs_models or needs_reranker,
        "message": (
            "Settings saved. Re-index documents to apply chunking or embedding changes."
            if flags["requires_reindex"]
            else "Settings saved."
        ),
    }


@router.post("/settings/reindex")
def reindex_all():
    """Full rebuild — required after embedding or chunking changes."""
    try:
        state.index = rebuild_index_from_scratch()
        state.engine = build_chat_engine(state.index)
        state.parents = load_parents()
        retriever = get_retriever()
        if retriever:
            retriever.reload_bm25()
            retriever.invalidate_cache()
        log.info("settings_reindex_complete")
        return {"ok": True, "message": "Index rebuilt from all documents."}
    except Exception as exc:
        log.exception("settings_reindex_failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
