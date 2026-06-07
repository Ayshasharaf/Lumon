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
    #check if the id wxists if not create new uuid
    query = body.question.strip() #clean user input by removing extra spaces.
    #if user sends empty question return this and stop function execution here.
    if not query:
        return AskResponse(answer="Please ask a question.").model_dump()
    

  #Check query parameter (?enrich=true
    force_enrich = request.query_params.get("enrich", "").lower() in ("1", "true", "yes")
    result = ask(state.engine, state.index, query, force_enrich=force_enrich) #AI CALL
    #ask() in engine.py is called here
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
        parent_load_ms=round(result.parent_load_ms, 2),
        hits_n=result.hits_n,
        reranked_n=result.reranked_n,
        rerank_input_n=result.rerank_input_n,
        parent_dedup_dropped=result.parent_dedup_dropped,
        enrichment_skipped=result.enrichment_skipped,
        llm_error=result.llm_error,
    )
    return payload
