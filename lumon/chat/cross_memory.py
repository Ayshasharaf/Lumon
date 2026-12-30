"""Cross-session memory — recall relevant past conversations."""
from __future__ import annotations

import json
import math
from typing import Any

import structlog

from config.settings import settings
from lumon.db.metadata import recall_chat_memory, store_chat_memory

log = structlog.get_logger(__name__)


def _embed(text: str) -> list[float] | None:
    try:
        from llama_index.core import Settings

        model = getattr(Settings, "embed_model", None)
        if model is None:
            return None
        vec = model.get_text_embedding(text[:2000])
        return list(vec) if vec is not None else None
    except Exception as exc:
        log.warning("cross_memory_embed_failed", error=str(exc))
        return None


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def index_exchange(session_id: str, question: str, answer: str) -> None:
    """Store a Q&A pair for future cross-session recall."""
    if not settings.cross_session_memory_enabled:
        return
    vec = _embed(question)
    if not vec:
        return
    summary = " ".join(answer.split()[:40])
    store_chat_memory(session_id, question, summary, vec)


def recall_context(question: str, *, exclude_session: str | None = None, limit: int = 3) -> str:
    """Return formatted context from past sessions relevant to this question."""
    if not settings.cross_session_memory_enabled:
        return ""

    vec = _embed(question)
    if not vec:
        return ""

    entries = recall_chat_memory(exclude_session=exclude_session, limit=500)
    if not entries:
        return ""

    scored: list[tuple[float, dict[str, Any]]] = []
    for entry in entries:
        emb = entry.get("embedding")
        if isinstance(emb, str):
            try:
                emb = json.loads(emb)
            except json.JSONDecodeError:
                continue
        if not isinstance(emb, list):
            continue
        score = _cosine(vec, emb)
        if score >= settings.cross_session_min_score:
            scored.append((score, entry))

    scored.sort(key=lambda x: x[0], reverse=True)
    if not scored:
        return ""

    lines = ["Relevant past conversations:"]
    for score, entry in scored[:limit]:
        q = (entry.get("question") or "")[:200]
        a = (entry.get("answer_summary") or "")[:200]
        lines.append(f"- Q: {q}\n  A: {a}")
    log.info("cross_memory_recall", n=min(len(scored), limit))
    return "\n".join(lines)
