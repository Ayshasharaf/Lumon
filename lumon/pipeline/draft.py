"""Draft-mode detection and LLM instructions for client-ready copy."""
from __future__ import annotations

from lumon.retrieval.query import is_draft_query

_DRAFT_SYSTEM = (
    "You produce client-ready copy using ONLY the document passages provided. "
    "Output ONLY the requested artifact (email, message, ticket, handover) — "
    "no preamble such as 'Here is' or 'Based on the documents'. "
    "Never sign as Lumon or mention being an AI assistant. "
    "Never invent names, email addresses, phone numbers, or dates — "
    "use only facts from the passages; if missing, write [TBD] or omit. "
    "Do not include [filename, p.N] citation brackets in the draft text. "
    "Keep tone professional and concise."
)


def draft_mode_enabled(question: str) -> bool:
    return is_draft_query(question)


def draft_system_prompt() -> str:
    return _DRAFT_SYSTEM
