"""Intent detection and chat mode selection — no pipeline imports."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re as _re



class Intent(Enum):
    LIST_FILES = "list"
    LOCATE_DOC = "locate"
    SUMMARIZE = "summarize"
    TASKS = "tasks"
    ENTITIES = "entities"
    QA = "qa"


class ChatMode(Enum):
    LIST = "list"
    QA = "qa"
    SUMMARIZE = "summarize"
    STRUCTURED = "structured"


_LIST_TRIGGERS = (
    "what files", "which files", "list files", "what documents",
    "files do you have", "what have you indexed",
    "what's indexed", "whats indexed",
)

_LOCATE_TRIGGERS = (
    "which file", "what file", "which document", "what document",
    "any file about", "file about", "document about", "is there a file",
    "where is", "where does", "mentions", "talks about", "covers",
    "contains information about", "find the file", "do i have a file",
    "got a file",
)

_TASK_TRIGGERS = (
    "action items", "action item", "todo list", "to-do list",
    "what tasks", "any tasks", "open tasks", "my tasks",
    "deadlines", "due dates", "assigned to",
)

_ENTITY_TRIGGERS = (
    "who is mentioned", "who are mentioned", "what people",
    "who appears", "who is in", "named entities", "entities in",
    "what projects", "which projects", "people mentioned",
)

_SUMMARY_TRIGGERS = (
    "summarize my documents", "summarize all", "summarize everything",
    "what topics are covered", "what do my documents cover",
    "give me a summary", "give a summary",
    "summarize the", "summarise the",
    "summary of", "summary about",
    "what does it say about", "what do they say about",
    "what does the document say", "what does the file say",
)


@dataclass(frozen=True)
class RoutePlan:
    mode: ChatMode
    intent: Intent
    structured_kind: str | None = None  # tasks | entities when mode is STRUCTURED
    summary_topic: str | None = None


def classify(question: str) -> Intent:
    q = question.lower().strip()
    if any(t in q for t in _LIST_TRIGGERS):
        return Intent.LIST_FILES
    if any(t in q for t in _SUMMARY_TRIGGERS):
        return Intent.SUMMARIZE
    if any(t in q for t in _LOCATE_TRIGGERS):
        return Intent.LOCATE_DOC
    if any(t in q for t in _TASK_TRIGGERS):
        return Intent.TASKS
    if any(t in q for t in _ENTITY_TRIGGERS):
        return Intent.ENTITIES
    return Intent.QA


import re as _re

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

    # Fallback: catch "what does X say about Y" style
    for phrase in ("what does it say about", "what do they say about",
                   "what does the document say", "what does the file say",
                   "what does", "what do"):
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
    if intent == Intent.TASKS:
        return RoutePlan(mode=ChatMode.STRUCTURED, intent=intent, structured_kind="tasks")
    if intent == Intent.ENTITIES:
        return RoutePlan(mode=ChatMode.STRUCTURED, intent=intent, structured_kind="entities")
    return RoutePlan(mode=ChatMode.QA, intent=intent)
