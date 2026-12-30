"""LLM-based query rewriting for retrieval — typos, follow-ups, retry."""
from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError

import structlog
from llama_index.core import Settings
from llama_index.core.llms import ChatMessage, MessageRole

from config.settings import settings

log = structlog.get_logger(__name__)

_TIMEOUT = 12.0

_INITIAL_PROMPT = (
    "You rewrite user questions into short search queries for a document search engine. "
    "Fix spelling mistakes. Expand vague follow-ups (it, that, this) using conversation context. "
    "If the user asks about a NEW topic (different keyword), output ONLY that topic — do not mix "
    "with earlier subjects from the conversation. "
    "Keep filenames and proper nouns. Output ONLY the search query on one line — no quotes, "
    "no explanation."
)

_RETRY_PROMPT = (
    "A document search returned poor results. Rewrite the query using different keywords, "
    "synonyms, or simpler phrasing. Fix any spelling errors. "
    "Output ONLY one search query on one line — no quotes, no explanation."
)


def _strip_response(text: str) -> str:
    text = (text or "").strip()
    if text.startswith(("\"", "'", "`")) and text.endswith(("\"", "'", "`")) and len(text) > 2:
        text = text[1:-1].strip()
    text = re.sub(r"^(?:search query|query|answer)\s*:\s*", "", text, flags=re.I).strip()
    return text.split("\n", 1)[0].strip()


def _call_llm(system: str, user: str) -> str | None:
    if not getattr(Settings, "llm", None):
        return None
    try:
        raw = Settings.llm.chat([
            ChatMessage(role=MessageRole.SYSTEM, content=system),
            ChatMessage(role=MessageRole.USER, content=user),
        ])
        text = str(raw.message.content if hasattr(raw, "message") else raw)
        return _strip_response(text) or None
    except Exception as exc:
        log.warning("query_rewrite_failed", error=str(exc))
        return None


def rewrite_for_search(
    question: str,
    *,
    memory_context: str = "",
    reason: str = "initial",
    failed_query: str = "",
) -> str | None:
    """Return a search-optimized query, or None if rewrite is disabled or fails."""
    if not settings.query_rewrite_enabled:
        return None

    q = question.strip()
    if not q:
        return None

    if reason == "retry":
        system = _RETRY_PROMPT
        user = f"Original question: {q}\nFailed search query: {failed_query or q}\nBetter query:"
    else:
        system = _INITIAL_PROMPT
        parts = []
        if memory_context:
            parts.append(f"Recent conversation:\n{memory_context}\n")
        parts.append(f"User question: {q}\nSearch query:")
        user = "\n".join(parts)

    t0 = time.perf_counter()
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(_call_llm, system, user)
            result = fut.result(timeout=_TIMEOUT)
    except FuturesTimeoutError:
        log.warning("query_rewrite_timeout", ms=round((time.perf_counter() - t0) * 1000))
        return None

    if not result or result.lower() == q.lower():
        return None

    log.info(
        "query_rewritten",
        reason=reason,
        original=q[:80],
        rewritten=result[:80],
        ms=round((time.perf_counter() - t0) * 1000),
    )
    return result


_MULTI_QUERY_PROMPT = (
    "Generate 2 alternative search queries to find relevant document passages. "
    "Use different keywords or synonyms for the user's CURRENT question only. "
    "Do not mix in topics from earlier conversation unless the user explicitly links them. "
    "One query per line. No numbering or bullets."
)


def expand_search_queries(
    question: str,
    *,
    memory_context: str = "",
    exclude: list[str] | None = None,
) -> list[str]:
    """Return extra search queries for multi-query retrieval."""
    if not settings.multi_query_enabled:
        return []

    q = question.strip()
    if not q:
        return []

    skip = {s.lower() for s in (exclude or [])}
    parts = []
    if memory_context:
        parts.append(f"Context:\n{memory_context}\n")
    parts.append(f"Question: {q}\nAlternative queries:")
    user = "\n".join(parts)

    t0 = time.perf_counter()
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(_call_llm, _MULTI_QUERY_PROMPT, user)
            raw = fut.result(timeout=_TIMEOUT)
    except FuturesTimeoutError:
        log.warning("multi_query_timeout")
        return []

    if not raw:
        return []

    out: list[str] = []
    seen = set(skip)
    seen.add(q.lower())
    for line in raw.splitlines():
        query = _strip_response(line)
        key = query.lower()
        if query and key not in seen and len(query) >= 3:
            seen.add(key)
            out.append(query)
        if len(out) >= 2:
            break

    if out:
        log.info("multi_query_expanded", n=len(out), ms=round((time.perf_counter() - t0) * 1000))
    return out
