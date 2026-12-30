import json
import uuid

import structlog
from fastapi import APIRouter, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from lumon.api.state import state
from lumon.chat.engine import ask, stream_ask
from lumon.models.schemas import AskResponse

router = APIRouter()
log = structlog.get_logger(__name__)


class Question(BaseModel):
    question: str
    target_file: str | None = None
    session_id: str | None = None
    scope_files: list[str] = Field(default_factory=list)
    scope_collection: str | None = None
    scope_tags: list[str] = Field(default_factory=list)
    output_mode: str | None = None
    session_label: str | None = None


def _to_response(result, session_id: str | None = None) -> dict:
    payload = AskResponse(
        answer=result.answer,
        sources=result.sources,
        hits_n=result.hits_n,
        retrieve_ms=round(result.retrieve_ms, 2),
        rerank_ms=round(result.rerank_ms, 2),
        llm_ms=round(result.llm_ms, 2),
        llm_error=result.llm_error,
        metadata=result.metadata,
        debug=result.debug,
        session_id=result.session_id or session_id,
    ).model_dump()
    return payload


@router.post("/ask")
def ask_question(
    body: Question,
    request: Request,
    enrich: bool = Query(False, description="Force task extraction"),
    debug: bool = Query(True, description="Include retrieval debug hits"),
):
    request_id = structlog.contextvars.get_contextvars().get("request_id") or str(uuid.uuid4())
    query = body.question.strip()
    if not query:
        return AskResponse(answer="Please ask a question.").model_dump()

    result = ask(
        state.engine,
        state.index,
        query,
        target_file=body.target_file,
        session_id=body.session_id,
        scope_files=body.scope_files or None,
        scope_collection=body.scope_collection,
        scope_tags=body.scope_tags or None,
        force_enrich=enrich,
        include_debug=debug,
        output_mode=body.output_mode,
        session_label=body.session_label,
    )
    payload = _to_response(result)
    log.info(
        "ask_complete",
        request_id=request_id,
        query=query,
        retrieve_ms=payload.get("retrieve_ms"),
        rerank_ms=payload.get("rerank_ms"),
        llm_ms=payload.get("llm_ms"),
        hits_n=payload.get("hits_n"),
        llm_error=payload.get("llm_error"),
    )
    return payload


@router.post("/ask/stream")
def ask_stream(
    body: Question,
    enrich: bool = Query(False),
    debug: bool = Query(True),
):
    query = body.question.strip()
    if not query:
        def empty():
            yield f"data: {json.dumps({'type': 'error', 'message': 'Please ask a question.'})}\n\n"
        return StreamingResponse(empty(), media_type="text/event-stream")

    def event_gen():
        for evt in stream_ask(
            state.engine,
            state.index,
            query,
            target_file=body.target_file,
            session_id=body.session_id,
            scope_files=body.scope_files or None,
            scope_collection=body.scope_collection,
            scope_tags=body.scope_tags or None,
            force_enrich=enrich,
            include_debug=debug,
            output_mode=body.output_mode,
            session_label=body.session_label,
        ):
            yield f"data: {json.dumps(evt)}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")
