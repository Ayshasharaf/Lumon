"""Request orchestrator: route → retrieve → prompt → LLM."""
from __future__ import annotations

import os
import re
import time
from typing import NamedTuple

import structlog
from llama_index.core import Settings

from lumon.api.state import state
from lumon.chat.guardrails import INJECTION_REFUSAL, is_prompt_injection
from lumon.chat.memory import ConversationMemory
from lumon.chat.router import ChatMode, RoutePlan, route
from lumon.ingest.indexer import FOLDER
from lumon.models.schemas import Source
from lumon.pipeline.prompt import build_prompt, generate_answer
from lumon.retrieval.hybrid import HybridRetriever


log = structlog.get_logger(__name__)

_GATE = (
    "I couldn't find relevant information in your files about that. "
    "Try rephrasing, or add the document to my_folder/."
)
_NO_DOCS = "No files indexed yet."

_memory: ConversationMemory | None = None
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


def build_chat_engine(index):
    del index
    global _memory, _retriever
    _memory = ConversationMemory()
    _retriever = HybridRetriever()
    return object()


def embedder_loaded() -> bool:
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


def _empty_result(
    retrieve_ms: float = 0.0,
    rerank_ms: float = 0.0,
    *,
    answer: str | None = None,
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
        metadata={},
    )


def _answer(
    index,
    query: str,
    plan: RoutePlan,
    *,
    source_filter: str | None = None,
) -> AskResult:
    hits, retrieve_ms, rerank_ms, reranked_n = _retriever.retrieve(
        index, query, source_filter=source_filter,
    )
    rerank_input_n = _retriever.last_rerank_input_n

    if source_filter and hits:
        filtered = [h for h in hits if h.source and source_filter.lower() in h.source.lower()]
        if filtered:
            hits = filtered

    if not hits:
        return _empty_result(retrieve_ms, rerank_ms)

    t0 = time.perf_counter()
    parents = state.parents
    parent_load_ms = (time.perf_counter() - t0) * 1000.0

    bundle = build_prompt(hits, parents)
    if bundle.parent_dedup_dropped:
        log.info("parent_dedup", parent_dedup_dropped=bundle.parent_dedup_dropped)

    answer, llm_ms, llm_error = generate_answer(
        query, bundle, plan.intent, _memory,
    )
    return AskResult(
        answer=answer,
        sources=bundle.sources,
        hits_n=len(hits),
        retrieve_ms=retrieve_ms,
        rerank_ms=rerank_ms,
        llm_ms=llm_ms,
        reranked_n=reranked_n,
        rerank_input_n=rerank_input_n,
        parent_dedup_dropped=bundle.parent_dedup_dropped,
        parent_load_ms=parent_load_ms,
        llm_error=llm_error,
        metadata={},
    )


def _list_indexed_files() -> list[str]:
    return [
        fname for _, _, fnames in os.walk(FOLDER)
        for fname in fnames if not fname.startswith(".")
    ]


def ask(
    engine,
    index,
    question: str,
    target_file: str | None = None,

) -> AskResult:
    del engine
    plan = route(question)

    if is_prompt_injection(question):
        return _empty_result(answer=INJECTION_REFUSAL)

    if plan.mode == ChatMode.LIST:
        found = _list_indexed_files()
        if found:
            body = f"I have {len(found)} file(s) indexed:\n" + "\n".join(f"• {fn}" for fn in found)
            return _empty_result(answer=body)
        return _empty_result(answer=_NO_DOCS)

    if plan.mode == ChatMode.SUMMARIZE:
        if target_file and not plan.summary_topic:
            plan = RoutePlan(mode=ChatMode.SUMMARIZE, intent=plan.intent, summary_topic=target_file)
        if not plan.summary_topic:
            found = _list_indexed_files()
            if found:
                hint = (
                    f"I have {len(found)} document(s). "
                    "Ask me to summarise a specific file or topic."
                )
                return _empty_result(answer=hint)
            return _empty_result(answer=_NO_DOCS)
        _memory.reset()
        topic_query = plan.summary_topic
        _memory.update(topic_query)
        source_filter = target_file or _extract_filename_from_query(topic_query)
        return _answer(index, topic_query, plan, source_filter=source_filter)

    expanded = _memory.expand_query(question)
    _memory.update(question)
    return _answer(index, expanded, plan, source_filter=target_file)