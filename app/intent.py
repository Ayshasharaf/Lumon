"""
intent.py — classify a question into one of four routing paths.
No LLM call, no I/O. Pure string matching.
"""
from enum import Enum


class Intent(Enum):
    LIST_FILES = "list"
    LOCATE_DOC = "locate"
    SUMMARIZE  = "summarize"
    QA         = "qa"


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

_SUMMARY_TRIGGERS = (
    "summarize my documents", "summarize all", "summarize everything",
    "what topics are covered", "what do my documents cover",
    "give me a summary", "give a summary",
    "summarize the", "summarise the",
    "summary of", "summary about",
    "what does it say about", "what do they say about",
    "what does the document say", "what does the file say",
)


def classify(question: str) -> Intent:
    q = question.lower().strip()
    if any(t in q for t in _LIST_TRIGGERS):
        return Intent.LIST_FILES
    if any(t in q for t in _SUMMARY_TRIGGERS):
        return Intent.SUMMARIZE
    if any(t in q for t in _LOCATE_TRIGGERS):
        return Intent.LOCATE_DOC
    return Intent.QA


def extract_summary_topic(question: str) -> str | None:
    q = question.lower().strip()
    _GENERIC = {"my documents", "everything", "all", "them", ""}

    for prefix in (
        "give me a summary of", "give a summary of",
        "summarize the", "summarise the",
        "summary of", "summary about",
        "summarize my document", "summarise my document",
        "summarize", "summarise",
    ):
        if q.startswith(prefix):
            topic = question[len(prefix):].strip(" .")
            if topic.lower().endswith(".pdf"):
                topic = topic[:-4].strip()
            return None if topic.lower() in _GENERIC else topic

    return None