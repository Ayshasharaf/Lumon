"""Intent detection and chat mode selection."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Intent(Enum):
    LIST_FILES = "list"
    SUMMARIZE  = "summarize"
    QA         = "qa"


class ChatMode(Enum):
    LIST      = "list"
    SUMMARIZE = "summarize"
    QA        = "qa"


_LIST_TRIGGERS = (
    "what files", "which files", "list files", "what documents",
    "files do you have", "what have you indexed",
    "what's indexed", "whats indexed",
)

_SUMMARY_TRIGGERS = (
    "summarize my documents", "summarize all", "summarize everything",
    "what topics are covered", "what do my documents cover",
    "give me a summary", "give a summary",
    "summarize the", "summarise the",
    "summarize ", "summarise ",
    "summary of", "summary about",
    "what does it say about", "what do they say about",
    "what does the document say", "what does the file say",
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

    for phrase in (
        "what does it say about", "what do they say about",
        "what does the document say", "what does the file say",
        "what does", "what do",
    ):
        if q.startswith(phrase):
            topic = question[len(phrase):].strip(" .")
            return topic or None

    return None


def route(question: str) -> RoutePlan:
    intent = classify(question)
    if intent == Intent.LIST_FILES:
        return RoutePlan(mode=ChatMode.LIST, intent=intent)
    if intent == Intent.SUMMARIZE:
        return RoutePlan(
            mode=ChatMode.SUMMARIZE,
            intent=intent,
            summary_topic=extract_summary_topic(question),
        )
    return RoutePlan(mode=ChatMode.QA, intent=intent)