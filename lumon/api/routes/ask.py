import uuid

import structlog
from fastapi import APIRouter, Request
from pydantic import BaseModel
from lumon.chat.engine import ask
from lumon.api.state import state
from lumon.models.schemas import AskResponse

router = APIRouter() # creates a route container.
log = structlog.get_logger(__name__)


class Question(BaseModel):
    question: str
    target_file: str | None = None
"""
Route(
    path="/ask",
    methods=["POST"],
    endpoint=ask_question
)

"""

"""
FastAPI already gave you:

body → parsed JSON ({"question": "..."})
request → full HTTP request object
"""

@router.post("/ask")
def ask_question(body: Question, request: Request):
    request_id = structlog.contextvars.get_contextvars().get("request_id") or str(uuid.uuid4())
    query = body.question.strip()
    if not query:
        return AskResponse(answer="Please ask a question.").model_dump()
    result = ask(state.engine, state.index, query, target_file=body.target_file)
    payload = AskResponse(
        answer=result.answer,
        sources=result.sources,
        hits_n=result.hits_n,
        retrieve_ms=round(result.retrieve_ms, 2),
        rerank_ms=round(result.rerank_ms, 2),
        llm_ms=round(result.llm_ms, 2),
        llm_error=result.llm_error,
        metadata=result.metadata,
    ).model_dump()
    log.info(
        "ask_complete",
        request_id=request_id,
        query=query,
        retrieve_ms=round(result.retrieve_ms, 2),
        rerank_ms=round(result.rerank_ms, 2),
        llm_ms=round(result.llm_ms, 2),
        hits_n=result.hits_n,
        llm_error=result.llm_error,
    )
    return payload
