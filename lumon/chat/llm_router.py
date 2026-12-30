"""LLM-based intent classification with keyword fallback."""
from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError

import structlog
from llama_index.core import Settings
from llama_index.core.llms import ChatMessage, MessageRole

from config.settings import settings
from lumon.chat.router import (
    ChatMode,
    Intent,
    RoutePlan,
    extract_summary_topic,
    route_keywords,
)

log = structlog.get_logger(__name__)

_TIMEOUT = 8.0

_SYSTEM = (
    "Classify the user message for a document assistant. "
    "Reply with exactly one word: list, summarize, tasks, or qa.\n"
    "- list: user wants to see indexed files/documents\n"
    "- summarize: user wants a summary of a topic or file\n"
    "- tasks: user wants action items, deadlines, assignments\n"
    "- qa: any other question about document content"
)

_LABEL_MAP = {
    "list": Intent.LIST_FILES,
    "files": Intent.LIST_FILES,
    "summarize": Intent.SUMMARIZE,
    "summarise": Intent.SUMMARIZE,
    "summary": Intent.SUMMARIZE,
    "tasks": Intent.TASKS,
    "task": Intent.TASKS,
    "qa": Intent.QA,
    "question": Intent.QA,
}


def _parse_intent(text: str) -> Intent | None:
    cleaned = re.sub(r"[^a-z]", "", (text or "").lower())
    for key, intent in _LABEL_MAP.items():
        if cleaned == key or cleaned.startswith(key):
            return intent
    first = (text or "").lower().split()[0] if text else ""
    return _LABEL_MAP.get(re.sub(r"[^a-z]", "", first))


def classify_with_llm(question: str) -> Intent | None:
    if not settings.llm_intent_router_enabled:
        return None
    if not getattr(Settings, "llm", None):
        return None

    q = question.strip()
    if not q:
        return None

    t0 = time.perf_counter()
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(
                Settings.llm.chat,
                [
                    ChatMessage(role=MessageRole.SYSTEM, content=_SYSTEM),
                    ChatMessage(role=MessageRole.USER, content=q),
                ],
            )
            raw = fut.result(timeout=_TIMEOUT)
        text = str(raw.message.content if hasattr(raw, "message") else raw)
        intent = _parse_intent(text)
        if intent:
            log.info("llm_intent", intent=intent.value, ms=round((time.perf_counter() - t0) * 1000))
        return intent
    except FuturesTimeoutError:
        log.warning("llm_intent_timeout")
        return None
    except Exception as exc:
        log.warning("llm_intent_failed", error=str(exc))
        return None


def _plan_from_intent(intent: Intent, question: str) -> RoutePlan:
    if intent == Intent.LIST_FILES:
        return RoutePlan(mode=ChatMode.LIST, intent=intent)
    if intent == Intent.TASKS:
        return RoutePlan(mode=ChatMode.STRUCTURED, intent=intent)
    if intent == Intent.SUMMARIZE:
        return RoutePlan(
            mode=ChatMode.SUMMARIZE,
            intent=intent,
            summary_topic=extract_summary_topic(question),
        )
    return RoutePlan(mode=ChatMode.QA, intent=Intent.QA)


def route(question: str) -> RoutePlan:
    """Route via LLM when enabled, else keyword router."""
    intent = classify_with_llm(question)
    if intent is not None:
        return _plan_from_intent(intent, question)
    return route_keywords(question)
