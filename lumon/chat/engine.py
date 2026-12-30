"""Request orchestrator: route → retrieve → enrich → prompt → LLM."""
from __future__ import annotations

import os
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Iterator, NamedTuple

import structlog

from config.settings import settings
from lumon.chat.guardrails import INJECTION_REFUSAL, is_prompt_injection
from lumon.chat.agent import run_agentic_loop
from lumon.chat.cross_memory import index_exchange, recall_context
from lumon.chat.llm_router import route
from lumon.chat.tools_agent import run_tool_agent, should_use_tools
from lumon.chat.router import ChatMode, Intent, RoutePlan
from lumon.chat.sessions import get_memory, persist_turn, reset_memory
from lumon.ingest.indexer import FOLDER
from lumon.models.schemas import DebugHit, Hit, QueryDebug, RetrievalDebug, Source
from lumon.pipeline.draft import draft_mode_enabled
from lumon.pipeline.enrich import enrich_with_metadata, format_tasks_answer
from lumon.pipeline.prompt import PromptBundle, build_prompt, generate_answer, stream_answer
from lumon.pipeline.query_rewrite import expand_search_queries, rewrite_for_search
from lumon.retrieval.hybrid import HybridRetriever
from lumon.retrieval.query import (
    focus_query_for_retrieval,
    is_instruction_query,
    match_snippet,
    normalize_retrieval_query,
)
from lumon.retrieval.spellcheck import SpellResult, correct_query, suggest_did_you_mean
from lumon.retrieval.stats import RetrievalStats, merge_stats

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
    query_debug: QueryDebug = field(default_factory=QueryDebug)
    draft_mode: bool = False
    session_label: str | None = None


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
        r'([^\s]+\.(?:docx|pdf|txt|md|csv|pptx|html|xlsx))$',
        query.strip(),
        re.IGNORECASE,
    )
    if match:
        return match.group(1)
    match = re.search(
        r'([^\s/\\]+\.(?:docx|pdf|txt|md|csv|pptx|html|xlsx))',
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
    qd = ctx.query_debug
    return RetrievalDebug(
        hits=[_hit_to_debug(h, ctx.query) for h in hits],
        reranked_n=ctx.reranked_n,
        rerank_input_n=ctx.rerank_input_n,
        parent_dedup_dropped=ctx.bundle.parent_dedup_dropped if ctx.bundle else 0,
        retrieve_ms=round(ctx.retrieve_ms, 2),
        rerank_ms=round(ctx.rerank_ms, 2),
        query=qd if qd.search_query or qd.empty_hints else None,
        empty_reasons=qd.empty_reasons,
        empty_hints=qd.empty_hints,
        did_you_mean=qd.did_you_mean,
    )


def _build_empty_answer(
    question: str,
    qd: QueryDebug,
    stats: RetrievalStats,
) -> tuple[str, QueryDebug]:
    hints = stats.hint_messages()

    if qd.spell_changes:
        hints.insert(0, f"Spell-check applied: {', '.join(qd.spell_changes)}.")
    elif settings.spellcheck_enabled:
        suggestions = suggest_did_you_mean(qd.original or question)
        if suggestions:
            qd.did_you_mean = suggestions

    if qd.retried:
        hints.append("A second search with a reformulated query also found nothing.")

    qd.empty_reasons = stats.reasons()
    qd.empty_hints = hints

    lines = ["I couldn't find relevant information in your files about that."]
    if hints:
        lines.append("")
        for hint in hints:
            lines.append(f"• {hint.replace('**', '')}")

    if qd.did_you_mean:
        lines.append("")
        dym = qd.did_you_mean[0]
        lines.append(f'Did you mean: "{dym}"?')

    lines.append("")
    lines.append("Try rephrasing, check your search scope, or add the document in Knowledge base.")
    return "\n".join(lines), qd


def _empty_result(
    retrieve_ms: float = 0.0,
    rerank_ms: float = 0.0,
    *,
    answer: str | None = None,
    metadata: dict | None = None,
    session_id: str = "",
    query_debug: QueryDebug | None = None,
) -> AskResult:
    debug = None
    if query_debug and (query_debug.search_query or query_debug.empty_hints or query_debug.did_you_mean):
        debug = RetrievalDebug(
            query=query_debug,
            retrieve_ms=round(retrieve_ms, 2),
            rerank_ms=round(rerank_ms, 2),
            empty_reasons=query_debug.empty_reasons,
            empty_hints=query_debug.empty_hints,
            did_you_mean=query_debug.did_you_mean,
        )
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
        debug=debug,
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
) -> tuple[list[Hit], float, float, int, int, RetrievalStats]:
    hits, retrieve_ms, rerank_ms, reranked_n = _retriever.retrieve(
        index, query,
        source_filter=source_filter,
        scope_files=scope_files,
        scope_collection=scope_collection,
        scope_tags=scope_tags,
    )
    return hits, retrieve_ms, rerank_ms, reranked_n, _retriever.last_rerank_input_n, _retriever.last_stats


def _has_scope(
    *,
    source_filter: str | None,
    scope_files: list[str] | None,
    scope_collection: str | None,
    scope_tags: list[str] | None,
) -> bool:
    return bool(source_filter or scope_files or scope_collection or scope_tags)


def _merge_hits(*groups: list[Hit]) -> list[Hit]:
    best: dict[str, Hit] = {}
    for hits in groups:
        for h in hits:
            if h.id not in best or h.score > best[h.id].score:
                best[h.id] = h
    return sorted(best.values(), key=lambda x: x.score, reverse=True)


def _retrieve_scoped_batch(
    index,
    queries: list[str],
    *,
    source_filter: str | None = None,
    scope_files: list[str] | None = None,
    scope_collection: str | None = None,
    scope_tags: list[str] | None = None,
) -> tuple[list[Hit], float, float, int, int, RetrievalStats]:
    groups: list[list[Hit]] = []
    total_ms = 0.0
    total_rms = 0.0
    max_rn = 0
    max_in = 0
    combined = RetrievalStats()

    for q in queries:
        hits, r_ms, rr_ms, rn, rin, stats = _retrieve(
            index, q,
            source_filter=source_filter,
            scope_files=scope_files,
            scope_collection=scope_collection,
            scope_tags=scope_tags,
        )
        groups.append(hits)
        total_ms += r_ms
        total_rms += rr_ms
        max_rn = max(max_rn, rn)
        max_in = max(max_in, rin)
        combined = merge_stats(combined, stats)

    return _merge_hits(*groups), total_ms, total_rms, max_rn, max_in, combined


def _is_weak_retrieval(hits: list[Hit]) -> bool:
    if not hits:
        return True
    best = max(h.score for h in hits)
    return best < settings.rerank_min_score


def _pick_better_hits(
    primary: tuple[list[Hit], float, float, int, int],
    secondary: tuple[list[Hit], float, float, int, int],
) -> tuple[list[Hit], float, float, int, int, bool]:
    """Return the stronger hit set; bool indicates whether secondary was chosen."""
    p_hits, p_ms, p_rms, p_rn, p_in = primary
    s_hits, s_ms, s_rms, s_rn, s_in = secondary

    if not s_hits:
        return *primary, False
    if not p_hits:
        return *secondary, True

    p_best = max(h.score for h in p_hits)
    s_best = max(h.score for h in s_hits)
    if s_best > p_best + 0.02:
        return s_hits, p_ms + s_ms, p_rms + s_rms, s_rn, s_in, True
    return *primary, False


def _prepare_search_query(
    question: str,
    memory,
    *,
    skip_rewrite: bool = False,
    cross_context: str = "",
) -> tuple[str, QueryDebug]:
    """Expand memory, spell-check, and optionally LLM-rewrite before retrieval."""
    original = question.strip()
    expanded = memory.expand_query(original)
    spell: SpellResult = correct_query(expanded)
    base = normalize_retrieval_query(spell.corrected)

    qd = QueryDebug(
        original=original,
        expanded=expanded if expanded != original else "",
        spell_corrected=spell.corrected if spell.changed else "",
        search_query=base,
        spell_changes=[f"{a} → {b}" for a, b in spell.changes],
        topic_shift=memory.topic_shift(original),
    )

    instruction = is_instruction_query(original)
    if instruction:
        focused = focus_query_for_retrieval(original)
        if focused:
            qd.search_query = focused
            qd.rewritten = focused if focused.lower() != base.lower() else None
        skip_rewrite = True

    mem_ctx = memory.context_for_search(original)
    if cross_context:
        mem_ctx = f"{cross_context}\n{mem_ctx}" if mem_ctx else cross_context

    rewritten = None
    if not skip_rewrite and settings.query_rewrite_enabled:
        rewritten = rewrite_for_search(
            original,
            memory_context=mem_ctx,
        )
        if rewritten:
            qd.rewritten = rewritten
            qd.search_query = normalize_retrieval_query(rewritten)

    return qd.search_query or base, qd


def _retrieve_with_retry(
    index,
    question: str,
    memory,
    *,
    source_filter: str | None = None,
    scope_files: list[str] | None = None,
    scope_collection: str | None = None,
    scope_tags: list[str] | None = None,
    skip_rewrite: bool = False,
    cross_context: str = "",
) -> tuple[list[Hit], float, float, int, int, QueryDebug, RetrievalStats]:
    search_query, qd = _prepare_search_query(
        question, memory, skip_rewrite=skip_rewrite, cross_context=cross_context,
    )

    mem_ctx = memory.context_for_search(question)
    if cross_context:
        mem_ctx = f"{cross_context}\n{mem_ctx}" if mem_ctx else cross_context

    queries = [search_query]
    expand_q = focus_query_for_retrieval(question) if is_instruction_query(question) else question
    extras = expand_search_queries(
        expand_q,
        memory_context=mem_ctx,
        exclude=queries,
    )
    if extras:
        qd.multi_queries = extras
        queries.extend(extras)

    scoped = _has_scope(
        source_filter=source_filter,
        scope_files=scope_files,
        scope_collection=scope_collection,
        scope_tags=scope_tags,
    )

    p_hits, p_ms, p_rms, p_rn, p_in, combined_stats = _retrieve_scoped_batch(
        index, queries,
        source_filter=source_filter,
        scope_files=scope_files,
        scope_collection=scope_collection,
        scope_tags=scope_tags,
    )

    if not p_hits and scoped and settings.scope_fallback_enabled:
        qd.scope_fallback = True
        fb_hits, fb_ms, fb_rms, fb_rn, fb_in, fb_stats = _retrieve_scoped_batch(
            index, queries,
        )
        if fb_hits:
            if not qd.empty_hints:
                qd.empty_hints.append(
                    "Scoped search found nothing — expanded to all documents."
                )
            return fb_hits, p_ms + fb_ms, p_rms + fb_rms, fb_rn, fb_in, qd, merge_stats(combined_stats, fb_stats)

    scope_kw = dict(
        source_filter=source_filter if not qd.scope_fallback else None,
        scope_files=scope_files if not qd.scope_fallback else None,
        scope_collection=scope_collection if not qd.scope_fallback else None,
        scope_tags=scope_tags if not qd.scope_fallback else None,
    )

    def _agent_retrieve(q: str) -> list[Hit]:
        hits, *_ = _retrieve_scoped_batch(index, [q], **scope_kw)
        return hits

    agent = run_agentic_loop(question, p_hits, search_query, _agent_retrieve)
    if len(agent.steps) > 1:
        qd.agent_steps = agent.steps[1:]
    p_hits = agent.hits

    if not settings.reretrieval_enabled or not _is_weak_retrieval(p_hits):
        return p_hits, p_ms, p_rms, p_rn, p_in, qd, combined_stats

    retry_query = rewrite_for_search(
        question,
        memory_context=mem_ctx,
        reason="retry",
        failed_query=search_query,
    )
    if not retry_query:
        return p_hits, p_ms, p_rms, p_rn, p_in, qd, combined_stats

    retry_norm = normalize_retrieval_query(retry_query)
    if retry_norm.lower() == search_query.lower():
        return p_hits, p_ms, p_rms, p_rn, p_in, qd, combined_stats

    qd.retried = True
    qd.rewritten = retry_norm
    qd.search_query = retry_norm

    retry_queries = [retry_norm]
    retry_extras = expand_search_queries(
        question, memory_context=mem_ctx, exclude=[search_query, retry_norm],
    )
    retry_queries.extend(retry_extras)

    s_hits, s_ms, s_rms, s_rn, s_in, s_stats = _retrieve_scoped_batch(
        index, retry_queries,
        source_filter=source_filter if not qd.scope_fallback else None,
        scope_files=scope_files if not qd.scope_fallback else None,
        scope_collection=scope_collection if not qd.scope_fallback else None,
        scope_tags=scope_tags if not qd.scope_fallback else None,
    )
    combined_stats = merge_stats(combined_stats, s_stats)

    packed_primary = (p_hits, p_ms, p_rms, p_rn, p_in)
    packed_secondary = (s_hits, s_ms, s_rms, s_rn, s_in)
    hits, retrieve_ms, rerank_ms, reranked_n, rerank_input_n, used_retry = _pick_better_hits(
        packed_primary, packed_secondary,
    )
    if not used_retry:
        qd.retried = False
        qd.rewritten = qd.rewritten if qd.rewritten != retry_norm else ""
        qd.search_query = search_query
        combined_stats = merge_stats(combined_stats, RetrievalStats())

    return hits, retrieve_ms, rerank_ms, reranked_n, rerank_input_n, qd, combined_stats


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
    output_mode: str | None = None,
    session_label: str | None = None,
) -> RetrievalContext | AskResult:
    sid = session_id or str(uuid.uuid4())
    memory = get_memory(sid)
    plan = route(question)
    draft_mode = output_mode == "draft" or draft_mode_enabled(question)

    if is_prompt_injection(question):
        return _empty_result(answer=INJECTION_REFUSAL, session_id=sid)

    use_tools = should_use_tools(question)

    if plan.mode == ChatMode.LIST and not use_tools:
        found = _list_indexed_files()
        if found:
            body = f"I have {len(found)} file(s) indexed:\n" + "\n".join(f"• {fn}" for fn in found)
            return _empty_result(answer=body, session_id=sid)
        return _empty_result(answer=_NO_DOCS, session_id=sid)

    query = question
    source_filter = target_file
    skip_rewrite = False

    if plan.mode == ChatMode.SUMMARIZE and not use_tools:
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
        skip_rewrite = True
    elif plan.mode == ChatMode.STRUCTURED:
        memory.update(question)
        source_filter = target_file or _extract_filename_from_query(question)
    else:
        memory.update(question)

    cross_ctx = recall_context(question, exclude_session=sid)

    tool_tasks = []
    tool_want_tasks = False
    query_debug = QueryDebug(original=question.strip())
    retrieval_stats = RetrievalStats()
    retrieve_ms = rerank_ms = 0.0
    reranked_n = rerank_input_n = 0
    hits: list[Hit] = []

    if use_tools:
        ms_acc = [0.0]
        rms_acc = [0.0]
        rn_acc = [0]
        rin_acc = [0]

        def _tool_retrieve(q: str, source_filter: str | None = None) -> list[Hit]:
            th, tms, trms, trn, trin, st = _retrieve_scoped_batch(
                index, [q],
                source_filter=source_filter,
                scope_files=scope_files,
                scope_collection=scope_collection,
                scope_tags=scope_tags,
            )
            ms_acc[0] += tms
            rms_acc[0] += trms
            rn_acc[0] = max(rn_acc[0], trn)
            rin_acc[0] = max(rin_acc[0], trin)
            nonlocal retrieval_stats
            retrieval_stats = merge_stats(retrieval_stats, st)
            return th

        def _tool_tasks(thits: list[Hit], tq: str):
            return enrich_with_metadata(
                thits, run_extraction=True, question=tq, prefer_llm=True,
            ).tasks

        tool = run_tool_agent(
            question,
            retrieve_fn=_tool_retrieve,
            list_files_fn=_list_indexed_files,
            extract_tasks_fn=_tool_tasks,
        )
        query_debug.tool_steps = tool.steps
        retrieve_ms, rerank_ms = ms_acc[0], rms_acc[0]
        reranked_n, rerank_input_n = rn_acc[0], rin_acc[0]
        hits = tool.hits
        tool_tasks = tool.tasks
        tool_want_tasks = tool.want_tasks
        if tool.files and not hits and not any(
            s.startswith("SEARCH") or s.startswith("FILE") or s.startswith("TASKS") for s in tool.steps
        ):
            body = f"I have {len(tool.files)} file(s) indexed:\n" + "\n".join(f"• {fn}" for fn in tool.files)
            return _empty_result(answer=body, session_id=sid, query_debug=query_debug)

    if not use_tools or not hits:
        hits, retrieve_ms, rerank_ms, reranked_n, rerank_input_n, query_debug, retrieval_stats = _retrieve_with_retry(
        index,
        query if plan.mode == ChatMode.SUMMARIZE else question,
        memory,
        source_filter=source_filter,
        scope_files=scope_files,
        scope_collection=scope_collection,
        scope_tags=scope_tags,
        skip_rewrite=skip_rewrite,
        cross_context=cross_ctx,
    )
    query = query_debug.search_query or query

    t0 = time.perf_counter()
    from lumon.api.state import state
    parents = state.parents
    parent_load_ms = (time.perf_counter() - t0) * 1000.0

    run_extraction = force_enrich or plan.intent == Intent.TASKS or plan.mode == ChatMode.STRUCTURED
    prefer_llm = plan.mode == ChatMode.STRUCTURED or plan.intent == Intent.TASKS
    enrichment = enrich_with_metadata(
        hits, run_extraction=run_extraction, question=question, prefer_llm=prefer_llm,
    )
    metadata = enrichment.as_metadata()

    if not hits:
        empty_answer, query_debug = _build_empty_answer(question, query_debug, retrieval_stats)
        if query_debug.scope_fallback:
            empty_answer += "\n\n(Scoped search was expanded to all documents — still no matches.)"
        return _empty_result(
            retrieve_ms, rerank_ms, session_id=sid,
            answer=empty_answer, query_debug=query_debug,
        )

    bundle = build_prompt(hits, parents, index=index)
    early_answer = None
    if plan.mode == ChatMode.STRUCTURED:
        early_answer = format_tasks_answer(enrichment.tasks, method=enrichment.extraction_method)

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
        query_debug=query_debug,
        draft_mode=draft_mode,
        session_label=session_label,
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


def _persist_exchange(question: str, result: AskResult, *, session_label: str | None = None) -> None:
    persist_turn(result.session_id, "user", question, session_label=session_label)
    persist_turn(
        result.session_id, "assistant", result.answer,
        sources=[s.model_dump() for s in result.sources],
        metadata=result.metadata,
        debug=result.debug.model_dump() if result.debug else {},
    )
    index_exchange(result.session_id, question, result.answer)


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
    output_mode: str | None = None,
    session_label: str | None = None,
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
        output_mode=output_mode,
        session_label=session_label,
    )
    if isinstance(prepared, AskResult):
        if prepared.answer and prepared.session_id:
            persist_turn(prepared.session_id, "user", question, session_label=session_label)
            persist_turn(prepared.session_id, "assistant", prepared.answer)
        return prepared

    ctx = prepared
    if ctx.early_answer is not None:
        result = _context_to_result(ctx, ctx.early_answer, include_debug=include_debug)
        _persist_exchange(question, result, session_label=ctx.session_label)
        return result

    answer, llm_ms, llm_error = generate_answer(
        question, ctx.bundle, ctx.plan.intent, ctx.memory, draft=ctx.draft_mode,
    )
    result = _context_to_result(ctx, answer, llm_ms, llm_error, include_debug=include_debug)
    _persist_exchange(question, result, session_label=ctx.session_label)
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

    if settings.spellcheck_enabled:
        yield {"type": "stage", "label": "Checking spelling…"}
    if settings.query_rewrite_enabled:
        yield {"type": "stage", "label": "Preparing search query…"}
    if settings.agentic_retrieval_enabled:
        yield {"type": "stage", "label": "Searching documents (agentic)…"}
    else:
        yield {"type": "stage", "label": _search_stage_label(
            scope_files=scope_files, scope_collection=scope_collection,
        )}

    prepared = _prepare_context(index, question, **kwargs)

    if isinstance(prepared, AskResult):
        sources = [s.model_dump() for s in prepared.sources]
        persist_turn(prepared.session_id, "user", question, session_label=kwargs.get("session_label"))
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
    if ctx.query_debug.agent_steps:
        yield {"type": "stage", "label": f"Agent searched {len(ctx.query_debug.agent_steps) + 1} time(s)…"}
    if ctx.query_debug.retried:
        yield {"type": "stage", "label": "Searching again with reformulated query…"}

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
        persist_turn(ctx.session_id, "user", question, session_label=ctx.session_label)
        persist_turn(ctx.session_id, "assistant", ctx.early_answer, sources=sources, debug=debug or {})
        index_exchange(ctx.session_id, question, ctx.early_answer)
        yield {"type": "done", "answer": ctx.early_answer, "llm_ms": 0.0}
        return

    yield {"type": "stage", "label": "Generating answer…"}
    parts: list[str] = []
    llm_ms = 0.0
    llm_error = None
    for evt in stream_answer(
        question, ctx.bundle, ctx.plan.intent, ctx.memory, draft=ctx.draft_mode,
    ):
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
    persist_turn(ctx.session_id, "user", question, session_label=ctx.session_label)
    persist_turn(
        ctx.session_id, "assistant", answer,
        sources=sources, metadata=ctx.metadata, debug=debug or {},
    )
    index_exchange(ctx.session_id, question, answer)
    yield {"type": "done", "answer": answer, "llm_ms": llm_ms, "llm_error": llm_error}


def clear_session(session_id: str) -> None:
    reset_memory(session_id)
