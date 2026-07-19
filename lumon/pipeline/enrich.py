"""Extract tasks from retrieved passages."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from lumon.models.schemas import Hit

_ACTION_RE = re.compile(
    r"\b(?:todo|to-do|action item|follow up|follow-up|deliver|prepare|complete|"
    r"submit|review|send|schedule|finalize|implement|ensure|coordinate|assign)\b",
    re.I,
)
_ASSIGNEE_RE = re.compile(
    r"(?:assigned to|owner|responsible|lead)\s*:?\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)",
    re.I,
)
_DUE_RE = re.compile(
    r"(?:due|deadline|by)\s*:?\s*("
    r"\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?"
    r"|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2}(?:,?\s+\d{4})?"
    r")",
    re.I,
)
_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+(.+)$", re.M)


@dataclass
class TaskItem:
    description: str
    assignee: str | None = None
    due_date: str | None = None
    source: str | None = None


@dataclass
class EnrichmentResult:
    tasks: list[TaskItem] = field(default_factory=list)

    def as_metadata(self) -> dict:
        return {
            "tasks": [
                {
                    "description": t.description,
                    "assignee": t.assignee,
                    "due_date": t.due_date,
                    "source": t.source,
                }
                for t in self.tasks
            ],
        }


def _task_from_line(line: str, source: str | None) -> TaskItem | None:
    text = line.strip(" -*•\t")
    if len(text) < 8:
        return None
    if not (_ACTION_RE.search(text) or _BULLET_RE.match(line)):
        return None

    assignee = None
    m = _ASSIGNEE_RE.search(text)
    if m:
        assignee = m.group(1).strip()

    due = None
    m = _DUE_RE.search(text)
    if m:
        due = m.group(1).strip()

    return TaskItem(description=text[:240], assignee=assignee, due_date=due, source=source)


def extract_tasks(hits: list[Hit]) -> list[TaskItem]:
    seen: set[str] = set()
    tasks: list[TaskItem] = []

    for hit in hits:
        source = hit.source
        for line in hit.text.splitlines():
            item = _task_from_line(line, source)
            if not item:
                continue
            key = item.description.lower()[:80]
            if key in seen:
                continue
            seen.add(key)
            tasks.append(item)

    return tasks[:20]


def enrich_with_metadata(hits: list[Hit], *, run_extraction: bool) -> EnrichmentResult:
    if not run_extraction or not hits:
        return EnrichmentResult()
    return EnrichmentResult(tasks=extract_tasks(hits))


def format_tasks_answer(tasks: list[TaskItem]) -> str:
    if not tasks:
        return "No action items found in your documents for that query."
    lines = [f"I found {len(tasks)} action item(s):\n"]
    for i, t in enumerate(tasks, 1):
        parts = [f"{i}. {t.description}"]
        if t.assignee:
            parts.append(f"   Assignee: {t.assignee}")
        if t.due_date:
            parts.append(f"   Due: {t.due_date}")
        if t.source:
            parts.append(f"   Source: {t.source}")
        lines.append("\n".join(parts))
    return "\n\n".join(lines)
