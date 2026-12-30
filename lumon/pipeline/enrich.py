"""Extract tasks from retrieved passages — regex and optional LLM."""
from __future__ import annotations

import json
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

_LLM_TIMEOUT = 20.0
_LLM_SYSTEM = (
    "Extract action items from the document passages. "
    "Return a JSON array of objects with keys: description (required), assignee, due_date, source. "
    "Max 20 items. Return [] if none. JSON only, no markdown."
)


@dataclass
class TaskItem:
    description: str
    assignee: str | None = None
    due_date: str | None = None
    source: str | None = None


@dataclass
class EnrichmentResult:
    tasks: list[TaskItem] = field(default_factory=list)
    extraction_method: str = "none"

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
            "extraction_method": self.extraction_method,
        }


def _task_from_line(line: str, source: str | None) -> TaskItem | None:
    text = line.strip(" -*•\t")
    if len(text) < 8:
        return None
    lower = text.lower()
    if lower.startswith(("this stage", "for completed", "the system has been")):
        return None
    if len(text) > 180 and text.count(".") >= 2 and not _BULLET_RE.match(line):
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


def extract_tasks_regex(hits: list[Hit]) -> list[TaskItem]:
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


def _parse_llm_tasks(raw: str, default_source: str | None) -> list[TaskItem]:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return []

    if not isinstance(data, list):
        return []

    tasks: list[TaskItem] = []
    seen: set[str] = set()
    for item in data:
        if not isinstance(item, dict):
            continue
        desc = str(item.get("description") or "").strip()
        if len(desc) < 5:
            continue
        key = desc.lower()[:80]
        if key in seen:
            continue
        seen.add(key)
        tasks.append(TaskItem(
            description=desc[:240],
            assignee=(str(item["assignee"]).strip() if item.get("assignee") else None),
            due_date=(str(item["due_date"]).strip() if item.get("due_date") else None),
            source=(str(item["source"]).strip() if item.get("source") else default_source),
        ))
    return tasks[:20]


def extract_tasks_llm(hits: list[Hit], question: str = "") -> list[TaskItem]:
    if not settings.llm_task_extraction_enabled or not getattr(Settings, "llm", None):
        return []

    blocks: list[str] = []
    for i, hit in enumerate(hits[:8], 1):
        src = hit.source or "unknown"
        blocks.append(f"[{i}] ({src})\n{hit.text[:800]}")

    if not blocks:
        return []

    user = f"Question: {question or 'Extract all action items'}\n\nPassages:\n" + "\n\n".join(blocks)
    t0 = time.perf_counter()
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(
                Settings.llm.chat,
                [
                    ChatMessage(role=MessageRole.SYSTEM, content=_LLM_SYSTEM),
                    ChatMessage(role=MessageRole.USER, content=user),
                ],
            )
            raw = fut.result(timeout=_LLM_TIMEOUT)
        text = str(raw.message.content if hasattr(raw, "message") else raw)
        tasks = _parse_llm_tasks(text, hits[0].source if hits else None)
        log.info("llm_task_extract", n=len(tasks), ms=round((time.perf_counter() - t0) * 1000))
        return tasks
    except FuturesTimeoutError:
        log.warning("llm_task_extract_timeout")
        return []
    except Exception as exc:
        log.warning("llm_task_extract_failed", error=str(exc))
        return []


def enrich_with_metadata(
    hits: list[Hit],
    *,
    run_extraction: bool,
    question: str = "",
    prefer_llm: bool = False,
) -> EnrichmentResult:
    if not run_extraction or not hits:
        return EnrichmentResult()

    if prefer_llm or settings.llm_task_extraction_enabled:
        llm_tasks = extract_tasks_llm(hits, question)
        if llm_tasks:
            return EnrichmentResult(tasks=llm_tasks, extraction_method="llm")
        if settings.llm_task_extraction_enabled:
            regex_tasks = extract_tasks_regex(hits)
            return EnrichmentResult(tasks=regex_tasks, extraction_method="regex_fallback")

    return EnrichmentResult(tasks=extract_tasks_regex(hits), extraction_method="regex")


def format_tasks_answer(tasks: list[TaskItem], *, method: str = "") -> str:
    if not tasks:
        return "No action items found in your documents for that query."
    header = f"I found {len(tasks)} action item(s)"
    if method == "llm":
        header += " (LLM extraction)"
    lines = [header + ":\n"]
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
