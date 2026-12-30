"""Agentic multi-hop retrieval — search, evaluate, refine (Cursor-style loop)."""
from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass, field

import structlog
from llama_index.core import Settings
from llama_index.core.llms import ChatMessage, MessageRole

from config.settings import settings
from lumon.models.schemas import Hit

log = structlog.get_logger(__name__)

_TIMEOUT = 12.0

_EVAL_SYSTEM = (
    "You evaluate document search results for a user question. "
    "Reply SUFFICIENT only if the passages explicitly answer the exact question, "
    "including the exact requested field, condition, value, and applicable state. "
    "Do not treat a related list of percentages or milestones as sufficient when "
    "the question asks for a specific contract-detail display value. "
    "Do not infer a missing mapping or UI value. "
    "If an exact requested fact or explicit mapping is missing, reply exactly: "
    "SEARCH: <short search query>\n"
    "Use one line only."
)


@dataclass
class AgentResult:
    hits: list[Hit] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)
    sufficient: bool = True


def _strip_eval(text: str) -> str:
    return (text or "").strip().split("\n", 1)[0].strip()


def _preview_hits(hits: list[Hit], max_hits: int = 4, chars: int = 200) -> str:
    lines: list[str] = []
    for i, h in enumerate(hits[:max_hits], 1):
        src = h.source or h.metadata.get("rel_path") or "?"
        snip = (h.text or "")[:chars].replace("\n", " ")
        lines.append(f"{i}. [{src}] {snip}")
    return "\n".join(lines) if lines else "(no passages retrieved)"


def evaluate_and_next_query(
    question: str,
    hits: list[Hit],
    queries_tried: list[str],
) -> tuple[bool, str | None]:
    """Return (sufficient, follow_up_query)."""
    if not settings.agentic_retrieval_enabled:
        return True, None
    if not getattr(Settings, "llm", None):
        return bool(hits), None

    tried = ", ".join(queries_tried[-5:]) if queries_tried else "(none)"
    user = (
        f"Question: {question}\n\n"
        f"Queries already tried: {tried}\n\n"
        f"Retrieved passages:\n{_preview_hits(hits)}\n\n"
        "Enough to answer?"
    )

    t0 = time.perf_counter()
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(
                Settings.llm.chat,
                [
                    ChatMessage(role=MessageRole.SYSTEM, content=_EVAL_SYSTEM),
                    ChatMessage(role=MessageRole.USER, content=user),
                ],
            )
            raw = fut.result(timeout=_TIMEOUT)
        text = _strip_eval(str(raw.message.content if hasattr(raw, "message") else raw))
        upper = text.upper()
        if upper.startswith("SUFFICIENT") or upper == "YES":
            log.info("agent_sufficient", ms=round((time.perf_counter() - t0) * 1000))
            return True, None
        m = re.match(r"^SEARCH:\s*(.+)$", text, re.I)
        if m:
            query = m.group(1).strip().strip("\"'")
            if query and query.lower() not in {q.lower() for q in queries_tried}:
                log.info("agent_search_more", query=query[:80], ms=round((time.perf_counter() - t0) * 1000))
                return False, query
        return bool(hits), None
    except FuturesTimeoutError:
        log.warning("agent_eval_timeout")
        return bool(hits), None
    except Exception as exc:
        log.warning("agent_eval_failed", error=str(exc))
        return bool(hits), None


def run_agentic_loop(
    question: str,
    initial_hits: list[Hit],
    initial_query: str,
    retrieve_fn,
) -> AgentResult:
    """
    Multi-hop retrieval: evaluate hits, optionally search again, merge results.
    `retrieve_fn(query) -> list[Hit]`
    """
    if not settings.agentic_retrieval_enabled:
        return AgentResult(hits=initial_hits, steps=[initial_query], sufficient=True)

    max_steps = max(1, settings.agentic_max_steps)
    queries_tried = [initial_query]
    merged = list(initial_hits)
    merged_ids = {h.id for h in merged}

    for step in range(max_steps):
        sufficient, next_q = evaluate_and_next_query(question, merged, queries_tried)
        if sufficient or not next_q or step >= max_steps - 1:
            return AgentResult(hits=merged, steps=queries_tried, sufficient=sufficient)

        queries_tried.append(next_q)
        new_hits = retrieve_fn(next_q)
        for h in new_hits:
            if h.id not in merged_ids:
                merged_ids.add(h.id)
                merged.append(h)
            else:
                for i, existing in enumerate(merged):
                    if existing.id == h.id and h.score > existing.score:
                        merged[i] = h
                        break

    merged.sort(key=lambda h: h.score, reverse=True)
    return AgentResult(hits=merged, steps=queries_tried, sufficient=False)
