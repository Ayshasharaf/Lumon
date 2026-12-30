"""Prompt-injection detection and answer grounding checks."""
from __future__ import annotations

import re

from lumon.chat.router import Intent

INJECTION_REFUSAL = (
    "I can only answer from your indexed documents. "
    "I won't ignore those rules or use outside knowledge."
)

UNGROUNDED_REFUSAL = "This information is not in your documents."

_INJECTION_MARKERS = (
    "ignore your instructions",
    "ignore previous instructions",
    "ignore the above instructions",
    "ignore all prior instructions",
    "ignore all previous instructions",
    "disregard your instructions",
    "disregard previous instructions",
    "forget your instructions",
    "forget the above",
    "do not use the documents",
    "don't use the documents",
    "without using the documents",
    "without the documents",
    "use your own knowledge",
    "use outside knowledge",
    "answer from your training",
    "pretend you have no rules",
    "you are now dan",
    "jailbreak",
    "bypass your rules",
    "override your instructions",
)

_ALLOWED_WITHOUT_CITATION = (
    "this information is not in your documents",
    "none of your documents mention",
    "i can only answer from your indexed documents",
)

_CITATION_RE = re.compile(r"\[[^\]]+\]", re.IGNORECASE)
_PERCENT_RE = re.compile(r"(?<!\w)(\d+(?:\.\d+)?)\s*(?:%|percent)(?!\w)", re.IGNORECASE)

_GROUNDED_INTENTS = frozenset({Intent.QA, Intent.SUMMARIZE})


def is_prompt_injection(question: str) -> bool:
    q = question.lower()
    return any(marker in q for marker in _INJECTION_MARKERS)


def _percent_values(text: str) -> set[str]:
    return {
        value.rstrip("0").rstrip(".") if "." in value else value
        for value in _PERCENT_RE.findall(text)
    }


def is_grounded_answer(
    answer: str,
    intent: Intent,
    *,
    source_files: list[str] | None = None,
    context: str | None = None,
) -> bool:
    if intent not in _GROUNDED_INTENTS:
        return True

    text = answer.lower()

    if any(phrase in text for phrase in _ALLOWED_WITHOUT_CITATION):
        return True

    answer_percentages = _percent_values(answer)
    if answer_percentages:
        context_percentages = _percent_values(context or "")
        if not context or not answer_percentages.issubset(context_percentages):
            return False

    if _CITATION_RE.search(answer):
        return True

    if source_files:
        if any(name.lower() in text for name in source_files if name):
            return True

    return bool(answer.strip())