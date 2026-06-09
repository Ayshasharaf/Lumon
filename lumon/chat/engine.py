"""Request orchestrator: route → retrieve → enrich → prompt → LLM."""
from __future__ import annotations

import os
import time
from typing import NamedTuple

import structlog
from llama_index.core import Settings

from lumon.chat.guardrails import INJECTION_REFUSAL, is_prompt_injection
from lumon.chat.memory import ConversationMemory
from lumon.chat.router import ChatMode, Intent, RoutePlan, route
from lumon.ingest.indexer import FOLDER
from lumon.ingest.sync import load_parents
from lumon.models.schemas import Source
from lumon.pipeline.enrich import (
    EnrichmentResult,
    enrich_with_metadata,
    format_entities_answer,
    format_tasks_answer,
)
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
    enrichment_skipped: bool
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


def _should_extract(plan: RoutePlan, force_enrich: bool) -> bool:
    if force_enrich:
        return True
    return plan.intent in (Intent.TASKS, Intent.ENTITIES, Intent.QA, Intent.SUMMARIZE, Intent.LOCATE_DOC)


def _retrieve_and_enrich(
    index,
    query: str,
    plan: RoutePlan,
    *,
    force_enrich: bool = False,
    top_k: int | None = None,
    source_filter: str | None = None,
) -> tuple[EnrichmentResult, float, float, int, int]:
    hits, retrieve_ms, rerank_ms, reranked_n = _retriever.retrieve(
        index, query, top_k=top_k, source_filter=source_filter,
    )
    rerank_input_n = _retriever.last_rerank_input_n
    enriched = enrich_with_metadata(
        hits,
        run_extraction=_should_extract(plan, force_enrich),
    )
    return enriched, retrieve_ms, rerank_ms, reranked_n, rerank_input_n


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
        enrichment_skipped=True,
        llm_error=None,
        metadata={},
    )


def _load_parents_once() -> tuple[dict, float]:
    t0 = time.perf_counter()
    parents = load_parents()
    return parents, (time.perf_counter() - t0) * 1000.0


def _answer(
    index,
    query: str,
    plan: RoutePlan,
    *,
    force_enrich: bool = False,
    source_filter: str | None = None,
) -> AskResult:
    enriched, retrieve_ms, rerank_ms, reranked_n, rerank_input_n = _retrieve_and_enrich(
    index, query, plan, force_enrich=force_enrich, source_filter=source_filter,
    )

    # filter hits to specific file if requested
    if source_filter and enriched.hits:
        filtered = [h for h in enriched.hits if h.source and source_filter.lower() in h.source.lower()]
        if filtered:
            from lumon.pipeline.enrich import EnrichmentResult
            enriched = EnrichmentResult(
                hits=filtered,
                entities=enriched.entities,
                tasks=enriched.tasks,
                warnings=enriched.warnings,
                enrichment_skipped=enriched.enrichment_skipped,
            )

    if not enriched.hits:
        return _empty_result(retrieve_ms, rerank_ms)

    parents, parent_load_ms = _load_parents_once()
    bundle = build_prompt(enriched.hits, parents)
    if bundle.parent_dedup_dropped:
        log.info("parent_dedup", parent_dedup_dropped=bundle.parent_dedup_dropped)

    answer, llm_ms, llm_error = generate_answer(
        query, bundle, plan.intent, _memory,
    )
    return AskResult(
        answer=answer,
        sources=bundle.sources,
        hits_n=len(enriched.hits),
        retrieve_ms=retrieve_ms,
        rerank_ms=rerank_ms,
        llm_ms=llm_ms,
        reranked_n=reranked_n,
        rerank_input_n=rerank_input_n,
        parent_dedup_dropped=bundle.parent_dedup_dropped,
        parent_load_ms=parent_load_ms,
        enrichment_skipped=enriched.enrichment_skipped,
        llm_error=llm_error,
        metadata=enriched.as_metadata(),
    )


def _answer_structured(
    index,
    query: str,
    plan: RoutePlan,
    formatter,
    *,
    force_enrich: bool = False,
) -> AskResult:
    enriched, retrieve_ms, rerank_ms, reranked_n, rerank_input_n = _retrieve_and_enrich(
        index, query, plan, force_enrich=force_enrich,
    )
    if not enriched.hits:
        return _empty_result(retrieve_ms, rerank_ms)

    parents, parent_load_ms = _load_parents_once()
    bundle = build_prompt(enriched.hits, parents)
    answer = formatter(enriched)
    if _memory:
        _memory.add_turn(query, answer)
    return AskResult(
        answer=answer,
        sources=bundle.sources,
        hits_n=len(enriched.hits),
        retrieve_ms=retrieve_ms,
        rerank_ms=rerank_ms,
        llm_ms=0.0,
        reranked_n=reranked_n,
        rerank_input_n=rerank_input_n,
        parent_dedup_dropped=bundle.parent_dedup_dropped,
        parent_load_ms=parent_load_ms,
        enrichment_skipped=enriched.enrichment_skipped,
        llm_error=None,
        metadata=enriched.as_metadata(),
    )


def _list_indexed_files() -> list[str]:
    return [
        fname for _, _, fnames in os.walk(FOLDER)
        for fname in fnames if not fname.startswith(".")
    ]


def _plan_uses_llm(plan: RoutePlan) -> bool:
    if plan.mode in (ChatMode.LIST, ChatMode.STRUCTURED):
        return False
    if plan.mode == ChatMode.SUMMARIZE and not plan.summary_topic:
        return False
    return True


def ask(
    engine,
    index,
    question: str,
    *,
    force_enrich: bool = False,
) -> AskResult:
    del engine
    plan = route(question)

    if _plan_uses_llm(plan) and is_prompt_injection(question):
        return _empty_result(answer=INJECTION_REFUSAL)

    if plan.mode == ChatMode.LIST:
        found = _list_indexed_files()
        if found:
            body = f"I have {len(found)} file(s) indexed:\n" + "\n".join(f"• {fn}" for fn in found)
            return _empty_result(answer=body)
        return _empty_result(answer=_NO_DOCS)

    if plan.mode == ChatMode.SUMMARIZE:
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
        source_filter = topic_query if topic_query.lower().endswith(
            ('.docx', '.pdf', '.txt', '.md', '.csv')
        ) else None
        return _answer(index, topic_query, plan,
                       force_enrich=force_enrich,
                       source_filter=source_filter)

    if plan.mode == ChatMode.STRUCTURED:
        expanded = _memory.expand_query(question)
        _memory.update(question)
        if plan.structured_kind == "tasks":
            return _answer_structured(
                index, expanded, plan,
                lambda e: format_tasks_answer(e.tasks),
                force_enrich=force_enrich,
            )
        return _answer_structured(
            index, expanded, plan,
            lambda e: format_entities_answer(e.entities),
            force_enrich=force_enrich,
        )

    if plan.intent == Intent.LOCATE_DOC:
        expanded = _memory.expand_query(question)
        _memory.update(question)
        return _answer(index, expanded, plan, force_enrich=force_enrich)

    expanded = _memory.expand_query(question)
    _memory.update(question)
    return _answer(index, expanded, plan, force_enrich=force_enrich)
