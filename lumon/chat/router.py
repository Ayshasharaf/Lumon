"""Intent detection and chat mode selection."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Intent(Enum):
    LIST_FILES = "list"
    SUMMARIZE = "summarize"
    TASKS = "tasks"
    QA = "qa"


class ChatMode(Enum):
    LIST = "list"
    SUMMARIZE = "summarize"
    STRUCTURED = "structured"
    QA = "qa"


_LIST_TRIGGERS = (
    "what files", "which files", "list files", "what documents",
    "files do you have", "what have you indexed",
    "what's indexed", "whats indexed",
)

_SUMMARY_TRIGGERS = (
    "summarize my documents", "summarize all", "summarize everything",
    "summarise my documents", "summarise all", "summarise everything",
    "what topics are covered", "what do my documents cover",
    "give me a summary", "give a summary",
    "tl;dr", "tldr",
)

_SUMMARY_PREFIXES = (
    "summarize the ", "summarise the ",
    "summarize ", "summarise ",
    "summary of ", "summary about ",
)

_TASK_TRIGGERS = (
    "what tasks", "which tasks", "list tasks", "action items",
    "to do", "todo", "to-do", "assigned to", "who is assigned",
    "who is responsible", "deadlines", "due dates", "open items",
    "what needs to be done", "pending tasks",
)

@dataclass(frozen=True)
class RoutePlan:
    mode: ChatMode
    intent: Intent
    summary_topic: str | None = None


def classify(question: str) -> Intent:
    q = question.lower().strip()
    if any(t in q for t in _LIST_TRIGGERS):
        return Intent.LIST_FILES
    if any(t in q for t in _TASK_TRIGGERS):
        return Intent.TASKS
    if any(q.startswith(p) for p in _SUMMARY_PREFIXES):
        return Intent.SUMMARIZE
    if any(t in q for t in _SUMMARY_TRIGGERS):
        return Intent.SUMMARIZE
    return Intent.QA


def extract_summary_topic(question: str) -> str | None:
    q = question.lower().strip()
    _GENERIC = {"my documents", "everything", "all", "them", ""}

    for prefix in (
        "give me a summary of", "give a summary of",
        "summarize the", "summarise the",
        "summary of", "summary about",
        "summarize", "summarise",
    ):
        if q.startswith(prefix):
            topic = question[len(prefix):].strip(" .")
            return None if topic.lower() in _GENERIC else (topic or None)

    return None


def route_keywords(question: str) -> RoutePlan:
    intent = classify(question)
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
    return RoutePlan(mode=ChatMode.QA, intent=intent)


def route(question: str) -> RoutePlan:
    """Keyword-based routing (used directly or as LLM fallback)."""
    return route_keywords(question)
