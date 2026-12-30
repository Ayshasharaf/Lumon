"""Settings API — read and update runtime configuration."""
from __future__ import annotations

import json

import structlog
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from config.settings import settings
from config.settings_store import (
    append_llm_model_history,
    apply_to_settings,
    get_llm_model_history,
    public_view,
    validate_updates,
)
from lumon.api.state import state
from lumon.chat.engine import build_chat_engine, get_retriever
from lumon.ingest.indexer import reload_models, rebuild_index_from_scratch
from lumon.ingest.orphans import get_orphan_warnings, repair_orphans
from lumon.ingest.sync import load_parents
from lumon.pipeline.llm_probe import list_models, probe_llm_connection

router = APIRouter()
log = structlog.get_logger(__name__)


class SettingsUpdate(BaseModel):
    settings: dict


class LlmTestRequest(BaseModel):
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    llm_model: str | None = None


def _reload_runtime(*, models: bool = False, reranker: bool = False) -> None:
    if models:
        reload_models()
    retriever = get_retriever()
    if reranker and retriever:
        retriever.reload_reranker()
    if retriever:
        retriever.reload_bm25()
        retriever.invalidate_cache()


def _llm_creds(body: LlmTestRequest | None = None) -> tuple[str, str, str]:
    if body:
        base = (body.llm_base_url or settings.llm_base_url or "").strip()
        key = body.llm_api_key or settings.llm_api_key or "lm-studio"
        model = (body.llm_model or settings.llm_model or "").strip()
    else:
        base = (settings.llm_base_url or "").strip()
        key = settings.llm_api_key or "lm-studio"
        model = (settings.llm_model or "").strip()
    return base, key, model


@router.get("/settings")
def get_settings():
    return public_view(settings)


@router.get("/settings/llm/models")
def get_llm_models(
    base_url: str | None = Query(None),
    api_key: str | None = Query(None),
):
    url = (base_url or settings.llm_base_url or "").strip()
    key = api_key or settings.llm_api_key or "lm-studio"
    if not url:
        return {
            "models": [],
            "history": get_llm_model_history(),
            "current": settings.llm_model,
            "error": "Set a base URL first (e.g. http://127.0.0.1:1234/v1)",
        }
    try:
        models = list_models(url, key)
        history = get_llm_model_history()
        merged = list(dict.fromkeys([*history, *models]))
        return {
            "models": merged,
            "discovered": models,
            "history": history,
            "current": settings.llm_model,
        }
    except Exception as exc:
        log.warning("llm_models_fetch_failed", error=str(exc))
        return {
            "models": get_llm_model_history(),
            "history": get_llm_model_history(),
            "current": settings.llm_model,
            "error": str(exc),
        }


@router.post("/settings/llm/test")
def post_llm_test(body: LlmTestRequest):
    base, key, model = _llm_creds(body)
    if not base:
        raise HTTPException(status_code=400, detail="Base URL is required")
    result = probe_llm_connection(base, model, key)
    if not result.get("ok"):
        return result
    return result


@router.patch("/settings")
def update_settings(body: SettingsUpdate):
    coerced, errors = validate_updates(body.settings)
    if errors:
        raise HTTPException(status_code=400, detail={"errors": errors})

    if not coerced:
        return {"applied": False, "message": "No changes", "requires_reindex": False}

    llm_changed = any(k.startswith("llm_") for k in coerced)

    flags = apply_to_settings(settings, coerced)
    needs_models = flags["requires_model_reload"] or llm_changed
    needs_reranker = "reranker_model_name" in coerced

    if needs_models or needs_reranker:
        _reload_runtime(models=needs_models, reranker=needs_reranker)

    if "llm_model" in coerced and coerced["llm_model"]:
        append_llm_model_history(str(coerced["llm_model"]))

    llm_test = None
    if llm_changed and settings.llm_base_url and settings.llm_model:
        llm_test = probe_llm_connection(
            settings.llm_base_url,
            settings.llm_model,
            settings.llm_api_key or "lm-studio",
        )

    log.info("settings_updated", keys=list(coerced.keys()), flags=flags)
    message = (
        "Settings saved. Re-index documents to apply chunking or embedding changes."
        if flags["requires_reindex"]
        else "Settings saved."
    )
    if llm_test and not llm_test.get("ok"):
        message += f" Warning: LLM test failed — {llm_test.get('error', 'unknown error')}."

    return {
        "applied": True,
        "updated": list(coerced.keys()),
        "requires_reindex": flags["requires_reindex"],
        "requires_model_reload": needs_models or needs_reranker,
        "message": message,
        "llm_test": llm_test,
    }


def _rebuild_with_progress(progress_cb=None):
    index = rebuild_index_from_scratch(progress_cb)
    state.index = index
    state.engine = build_chat_engine(index)
    state.parents = load_parents()
    retriever = get_retriever()
    if retriever:
        retriever.reload_bm25()
        retriever.invalidate_cache()
    log.info("settings_reindex_complete")
    return index


@router.post("/settings/reindex")
async def reindex_all():
    """Start async full rebuild — poll /settings/reindex/status or stream."""
    if state.reindex_worker.is_running():
        return {"ok": False, "message": "Re-index already running", **state.reindex_worker.snapshot()}
    result = await state.reindex_worker.start(_rebuild_with_progress)
    return {"ok": True, **result}


@router.get("/settings/reindex/status")
def reindex_status():
    return state.reindex_worker.snapshot()


@router.get("/settings/reindex/stream")
async def reindex_stream():
    async def event_gen():
        q = state.reindex_worker.subscribe()
        try:
            yield f"data: {json.dumps(state.reindex_worker.snapshot())}\n\n"
            while True:
                evt = await q.get()
                yield f"data: {json.dumps(evt)}\n\n"
                if evt.get("status") in ("done", "error") or evt.get("type") in ("done", "error"):
                    break
        finally:
            state.reindex_worker._unsubscribe(q)

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@router.post("/settings/repair-orphans")
def repair_orphans_route():
    if state.index is None:
        raise HTTPException(status_code=503, detail="Index not loaded")
    warnings_before = get_orphan_warnings()
    if not warnings_before:
        return {"ok": True, "message": "No orphan warnings to repair.", "repaired": [], "failed": [], "remaining": []}
    result = repair_orphans(state.index)
    retriever = get_retriever()
    if retriever:
        retriever.reload_bm25()
        retriever.invalidate_cache()
    return {"ok": True, "message": f"Repaired {len(result['repaired'])} orphan(s).", **result}
