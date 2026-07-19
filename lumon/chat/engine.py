"""Request orchestrator: route → retrieve → enrich → prompt → LLM."""
from __future__ import annotations

import os
import re
import time
import uuid
from dataclasses import dataclass
from typing import Iterator, NamedTuple

import structlog

from lumon.chat.guardrails import INJECTION_REFUSAL, is_prompt_injection
from lumon.chat.router import ChatMode, Intent, RoutePlan, route
from lumon.chat.sessions import get_memory, persist_turn, reset_memory
from lumon.ingest.indexer import FOLDER
from lumon.models.schemas import DebugHit, Hit, RetrievalDebug, Source
from lumon.pipeline.enrich import enrich_with_metadata, format_tasks_answer
from lumon.pipeline.prompt import PromptBundle, build_prompt, generate_answer, stream_answer
from lumon.retrieval.hybrid import HybridRetriever
from lumon.retrieval.query import match_snippet, normalize_retrieval_query

log = structlog.get_logger(__name__)

_GATE = (
    "I couldn't find relevant information in your files about that. "
    "Try rephrasing, or add the document to my_folder/."
)
_NO_DOCS = "No files indexed yet."

_retriever: HybridRetriever | None = None


class AskResult(NamedTuple):
    answer: str
    sources: list[Source]
    hits_n: int
    retrieve_ms: float
    rerank_ms: float
    llm_ms: float
    reranked_n: int
    rerank_input_n: int
    parent_dedup_dropped: int
    parent_load_ms: float
    llm_error: str | None
    metadata: dict
    debug: RetrievalDebug | None
    session_id: str


@dataclass
class RetrievalContext:
    plan: RoutePlan
    query: str
    hits: list[Hit]
    bundle: PromptBundle | None
    metadata: dict
    retrieve_ms: float
    rerank_ms: float
    reranked_n: int
    rerank_input_n: int
    parent_load_ms: float
    session_id: str
    memory: object
    early_answer: str | None = None


def build_chat_engine(index):
    del index
    global _retriever
    _retriever = HybridRetriever()
    return object()


def embedder_loaded() -> bool:
    from llama_index.core import Settings
    return getattr(Settings, "embed_model", None) is not None


def retriever_loaded() -> bool:
    return _retriever is not None and _retriever.reranker_loaded


def models_loaded() -> bool:
    return embedder_loaded() and retriever_loaded()


def get_retriever() -> HybridRetriever | None:
    return _retriever


def _extract_filename_from_query(query: str) -> str | None:
    if not query:
        return None
    match = re.search(
        r'([^\s]+\.(?:docx|pdf|txt|md|csv|pptx|html))$',
        query.strip(),
        re.IGNORECASE,
    )
    if match:
        return match.group(1)
    match = re.search(
        r'([^\s/\\]+\.(?:docx|pdf|txt|md|csv|pptx|html))',
        query,
        re.IGNORECASE,
    )
    return match.group(1) if match else None


def _hit_to_debug(hit: Hit, query: str = "") -> DebugHit:
    meta = hit.metadata or {}
    preview = match_snippet(hit.text or "", query) if query else (hit.text or "")[:160].replace("\n", " ")
    if meta.get("_from_literal"):
        preview = f"[literal] {preview}"
    return DebugHit(
        id=hit.id,
        source=hit.source,
        rel_path=meta.get("rel_path"),
        page=meta.get("page"),
        score=round(hit.score, 4),
        rrf_score=round(meta.get("rrf_score", 0), 4) if meta.get("rrf_score") else None,
        from_vector=bool(meta.get("_from_vector")),
        from_bm25=bool(meta.get("_from_bm25")),
        text_preview=preview,
    )


def _make_debug(hits: list[Hit], ctx: RetrievalContext) -> RetrievalDebug:
    return RetrievalDebug(
        hits=[_hit_to_debug(h, ctx.query) for h in hits],
        reranked_n=ctx.reranked_n,
        rerank_input_n=ctx.rerank_input_n,
        parent_dedup_dropped=ctx.bundle.parent_dedup_dropped if ctx.bundle else 0,
        retrieve_ms=round(ctx.retrieve_ms, 2),
        rerank_ms=round(ctx.rerank_ms, 2),
    )


def _empty_result(
    retrieve_ms: float = 0.0,
    rerank_ms: float = 0.0,
    *,
    answer: str | None = None,
    metadata: dict | None = None,
    session_id: str = "",
) -> AskResult:
    return AskResult(
        answer=answer or _GATE,
        sources=[],
        hits_n=0,
        retrieve_ms=retrieve_ms,
        rerank_ms=rerank_ms,
        llm_ms=0.0,
        reranked_n=0,
        rerank_input_n=0,
        parent_dedup_dropped=0,
        parent_load_ms=0.0,
        llm_error=None,
        metadata=metadata or {},
        debug=None,
        session_id=session_id,
    )


def _retrieve(
    index,
    query: str,
    *,
    source_filter: str | None = None,
    scope_files: list[str] | None = None,
    scope_collection: str | None = None,
    scope_tags: list[str] | None = None,
) -> tuple[list[Hit], float, float, int, int]:
    hits, retrieve_ms, rerank_ms, reranked_n = _retriever.retrieve(
        index, query,
        source_filter=source_filter,
        scope_files=scope_files,
        scope_collection=scope_collection,
        scope_tags=scope_tags,
    )
    return hits, retrieve_ms, rerank_ms, reranked_n, _retriever.last_rerank_input_n


def _list_indexed_files() -> list[str]:
    found: list[str] = []
    for root, _, fnames in os.walk(FOLDER):
        for fname in fnames:
            if fname.startswith("."):
                continue
            rel = os.path.relpath(os.path.join(root, fname), FOLDER)
            found.append(rel.replace("\\", "/"))
    return sorted(found)


def _prepare_context(
    index,
    question: str,
    *,
    session_id: str | None = None,
    target_file: str | None = None,
    scope_files: list[str] | None = None,
    scope_collection: str | None = None,
    scope_tags: list[str] | None = None,
    force_enrich: bool = False,
) -> RetrievalContext | AskResult:
    sid = session_id or str(uuid.uuid4())
    memory = get_memory(sid)
    plan = route(question)

    if is_prompt_injection(question):
        return _empty_result(answer=INJECTION_REFUSAL, session_id=sid)

    if plan.mode == ChatMode.LIST:
        found = _list_indexed_files()
        if found:
            body = f"I have {len(found)} file(s) indexed:\n" + "\n".join(f"• {fn}" for fn in found)
            return _empty_result(answer=body, session_id=sid)
        return _empty_result(answer=_NO_DOCS, session_id=sid)

    query = question
    source_filter = target_file
    if plan.mode == ChatMode.SUMMARIZE:
        if target_file and not plan.summary_topic:
            plan = RoutePlan(mode=ChatMode.SUMMARIZE, intent=plan.intent, summary_topic=target_file)
        if not plan.summary_topic:
            found = _list_indexed_files()
            if found:
                return _empty_result(
                    answer=f"I have {len(found)} document(s). Ask me to summarise a specific file or topic.",
                    session_id=sid,
                )
            return _empty_result(answer=_NO_DOCS, session_id=sid)
        memory.reset()
        query = plan.summary_topic
        memory.update(query)
        source_filter = target_file or _extract_filename_from_query(query)
    elif plan.mode == ChatMode.STRUCTURED:
        query = memory.expand_query(question)
        memory.update(question)
        source_filter = target_file or _extract_filename_from_query(question)
    else:
        query = memory.expand_query(question)
        memory.update(question)

    hits, retrieve_ms, rerank_ms, reranked_n, rerank_input_n = _retrieve(
        index, normalize_retrieval_query(query),
        source_filter=source_filter,
        scope_files=scope_files,
        scope_collection=scope_collection,
        scope_tags=scope_tags,
    )

    t0 = time.perf_counter()
    from lumon.api.state import state
    parents = state.parents
    parent_load_ms = (time.perf_counter() - t0) * 1000.0

    run_extraction = force_enrich or plan.intent == Intent.TASKS or plan.mode == ChatMode.STRUCTURED
    enrichment = enrich_with_metadata(hits, run_extraction=run_extraction)
    metadata = enrichment.as_metadata()

    if not hits:
        return _empty_result(retrieve_ms, rerank_ms, session_id=sid)

    bundle = build_prompt(hits, parents, index=index)
    early_answer = None
    if plan.mode == ChatMode.STRUCTURED:
        early_answer = format_tasks_answer(enrichment.tasks)

    return RetrievalContext(
        plan=plan,
        query=query,
        hits=hits,
        bundle=bundle,
        metadata=metadata,
        retrieve_ms=retrieve_ms,
        rerank_ms=rerank_ms,
        reranked_n=reranked_n,
        rerank_input_n=rerank_input_n,
        parent_load_ms=parent_load_ms,
        session_id=sid,
        memory=memory,
        early_answer=early_answer,
    )


def _search_stage_label(
    *,
    scope_files: list[str] | None = None,
    scope_collection: str | None = None,
) -> str:
    if scope_files:
        if len(scope_files) == 1:
            return f"Searching {scope_files[0]}…"
        return f"Searching {len(scope_files)} files…"
    if scope_collection:
        return f"Searching {scope_collection}…"
    return "Searching documents…"


def _context_to_result(
    ctx: RetrievalContext,
    answer: str,
    llm_ms: float = 0.0,
    llm_error: str | None = None,
    include_debug: bool = True,
) -> AskResult:
    bundle = ctx.bundle
    return AskResult(
        answer=answer,
        sources=bundle.sources if bundle else [],
        hits_n=len(ctx.hits),
        retrieve_ms=ctx.retrieve_ms,
        rerank_ms=ctx.rerank_ms,
        llm_ms=llm_ms,
        reranked_n=ctx.reranked_n,
        rerank_input_n=ctx.rerank_input_n,
        parent_dedup_dropped=bundle.parent_dedup_dropped if bundle else 0,
        parent_load_ms=ctx.parent_load_ms,
        llm_error=llm_error,
        metadata=ctx.metadata,
        debug=_make_debug(ctx.hits, ctx) if include_debug else None,
        session_id=ctx.session_id,
    )


def _persist_exchange(question: str, result: AskResult) -> None:
    persist_turn(result.session_id, "user", question)
    persist_turn(
        result.session_id, "assistant", result.answer,
        sources=[s.model_dump() for s in result.sources],
        metadata=result.metadata,
        debug=result.debug.model_dump() if result.debug else {},
    )


def ask(
    engine,
    index,
    question: str,
    target_file: str | None = None,
    *,
    session_id: str | None = None,
    scope_files: list[str] | None = None,
    scope_collection: str | None = None,
    scope_tags: list[str] | None = None,
    force_enrich: bool = False,
    include_debug: bool = True,
) -> AskResult:
    del engine
    prepared = _prepare_context(
        index, question,
        session_id=session_id,
        target_file=target_file,
        scope_files=scope_files,
        scope_collection=scope_collection,
        scope_tags=scope_tags,
        force_enrich=force_enrich,
    )
    if isinstance(prepared, AskResult):
        if prepared.answer and prepared.session_id:
            persist_turn(prepared.session_id, "user", question)
            persist_turn(prepared.session_id, "assistant", prepared.answer)
        return prepared

    ctx = prepared
    if ctx.early_answer is not None:
        result = _context_to_result(ctx, ctx.early_answer, include_debug=include_debug)
        _persist_exchange(question, result)
        return result

    answer, llm_ms, llm_error = generate_answer(
        ctx.query, ctx.bundle, ctx.plan.intent, ctx.memory,
    )
    result = _context_to_result(ctx, answer, llm_ms, llm_error, include_debug=include_debug)
    _persist_exchange(question, result)
    return result


def stream_ask(
    engine,
    index,
    question: str,
    **kwargs,
) -> Iterator[dict]:
    del engine
    include_debug = kwargs.pop("include_debug", True)
    scope_files = kwargs.get("scope_files")
    scope_collection = kwargs.get("scope_collection")
    yield {"type": "stage", "label": _search_stage_label(
        scope_files=scope_files, scope_collection=scope_collection,
    )}

    prepared = _prepare_context(index, question, **kwargs)

    if isinstance(prepared, AskResult):
        sources = [s.model_dump() for s in prepared.sources]
        persist_turn(prepared.session_id, "user", question)
        persist_turn(prepared.session_id, "assistant", prepared.answer, sources=sources)
        yield {
            "type": "meta",
            "session_id": prepared.session_id,
            "sources": sources,
            "debug": prepared.debug.model_dump() if prepared.debug else None,
        }
        yield {"type": "done", "answer": prepared.answer, "llm_ms": 0.0}
        return

    ctx = prepared
    yield {"type": "stage", "label": f"Reranking {ctx.rerank_input_n} results…"}

    sources = [s.model_dump() for s in (ctx.bundle.sources if ctx.bundle else [])]
    debug = _make_debug(ctx.hits, ctx).model_dump() if include_debug else None
    yield {
        "type": "meta",
        "session_id": ctx.session_id,
        "sources": sources,
        "debug": debug,
        "retrieve_ms": ctx.retrieve_ms,
        "rerank_ms": ctx.rerank_ms,
    }

    if ctx.early_answer is not None:
        persist_turn(ctx.session_id, "user", question)
        persist_turn(ctx.session_id, "assistant", ctx.early_answer, sources=sources, debug=debug or {})
        yield {"type": "done", "answer": ctx.early_answer, "llm_ms": 0.0}
        return

    yield {"type": "stage", "label": "Generating answer…"}
    parts: list[str] = []
    llm_ms = 0.0
    llm_error = None
    for evt in stream_answer(ctx.query, ctx.bundle, ctx.plan.intent, ctx.memory):
        if evt["type"] == "token":
            parts.append(evt["text"])
            yield evt
        elif evt["type"] == "done":
            llm_ms = evt.get("llm_ms", 0.0)
            llm_error = evt.get("llm_error")
        elif evt["type"] == "error":
            yield evt
            return

    answer = "".join(parts)
    persist_turn(ctx.session_id, "user", question)
    persist_turn(
        ctx.session_id, "assistant", answer,
        sources=sources, metadata=ctx.metadata, debug=debug or {},
    )
    yield {"type": "done", "answer": answer, "llm_ms": llm_ms, "llm_error": llm_error}


def clear_session(session_id: str) -> None:
    reset_memory(session_id)
