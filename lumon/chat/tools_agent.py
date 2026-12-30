"""Tool-using agent for compound questions (compare, list+search, tasks+draft)."""
from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass, field
from typing import Callable

import structlog
from llama_index.core import Settings
from llama_index.core.llms import ChatMessage, MessageRole

from config.settings import settings
from lumon.models.schemas import Hit

log = structlog.get_logger(__name__)

_TIMEOUT = 12.0
_FILE_RE = re.compile(
    r"([^\s/\\]+\.(?:docx|pdf|txt|md|csv|pptx|html|xlsx))",
    re.I,
)

_COMPARE = (
    "compare", "contrast", "versus", " vs ", " vs.", "difference between",
    "differences between", "both documents", "both files", "across my documents",
    "across the documents",
)
_COMPOUND = (
    " and then ", " then also ", " as well as ", " and also ",
    "also list", "also extract", "also summarise", "also summarize",
    "list files and", "list my files and",
)

_SYSTEM = (
    "You are Lumon's research agent. Do not answer the user. "
    "Pick exactly one action per turn, one line only.\n"
    "SEARCH: <query>\n"
    "FILE: <filename> | <query>\n"
    "LIST\n"
    "TASKS: <optional query>\n"
    "FINISH\n"
    "Use FILE when a specific document matters. Use LIST to discover filenames. "
    "Use TASKS for action items, owners, or deadlines. FINISH when evidence is enough. "
    "Never invent filenames. Never write the final answer."
)

RetrieveFn = Callable[..., list[Hit]]
ListFn = Callable[[], list[str]]
TasksFn = Callable[[list[Hit], str], list]


@dataclass
class ToolAgentResult:
    hits: list[Hit] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    tasks: list = field(default_factory=list)
    used: bool = False
    want_tasks: bool = False


def extract_filenames(question: str) -> list[str]:
    seen: list[str] = []
    for m in _FILE_RE.finditer(question or ""):
        name = m.group(1)
        key = name.lower()
        if key not in {x.lower() for x in seen}:
            seen.append(name)
    return seen


def should_use_tools(question: str) -> bool:
    if not getattr(settings, "agentic_tools_enabled", False):
        return False
    q = (question or "").strip().lower()
    if not q:
        return False
    if any(m in q for m in _COMPARE):
        return True
    if len(extract_filenames(question)) >= 2:
        return True
    if any(m in q for m in _COMPOUND):
        return True
    wants_list = any(t in q for t in ("list files", "what files", "which files", "what's indexed", "whats indexed"))
    wants_tasks = any(t in q for t in ("task", "deadline", "action item", "to-do", "todo", "assigned"))
    wants_summary = any(t in q for t in ("summarize", "summarise", "summary", "tl;dr", "tldr"))
    wants_draft = any(t in q for t in ("draft", "email", "whatsapp", "handover", "ticket"))
    intents = sum([wants_list, wants_tasks, wants_summary, wants_draft])
    return intents >= 2


def _strip_line(text: str) -> str:
    return (text or "").strip().split("\n", 1)[0].strip()


def parse_action(text: str) -> tuple[str, str]:
    line = _strip_line(text)
    upper = line.upper()
    if upper.startswith("FINISH") or upper.startswith("DONE") or upper == "SUFFICIENT":
        return "FINISH", ""
    if upper == "LIST" or upper.startswith("LIST"):
        return "LIST", ""
    m = re.match(r"^(SEARCH|FILE|TASKS)\s*:\s*(.*)$", line, re.I)
    if m:
        return m.group(1).upper(), m.group(2).strip().strip("\"'")
    if upper.startswith("SEARCH "):
        return "SEARCH", line[7:].strip()
    return "FINISH", ""


def _plan_next(question: str, transcript: str) -> str:
    if not getattr(Settings, "llm", None):
        return "FINISH"
    user = (
        f"User request: {question}\n\n"
        f"What you have done so far:\n{transcript or '(nothing yet)'}\n\n"
        "Next action?"
    )
    t0 = time.perf_counter()
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(
                Settings.llm.chat,
                [
                    ChatMessage(role=MessageRole.SYSTEM, content=_SYSTEM),
                    ChatMessage(role=MessageRole.USER, content=user),
                ],
            )
            raw = fut.result(timeout=_TIMEOUT)
        text = str(raw.message.content if hasattr(raw, "message") else raw)
        log.info("tool_plan", action=_strip_line(text)[:80], ms=round((time.perf_counter() - t0) * 1000))
        return text
    except FuturesTimeoutError:
        log.warning("tool_plan_timeout")
        return "FINISH"
    except Exception as exc:
        log.warning("tool_plan_failed", error=str(exc))
        return "FINISH"


def _merge_hits(existing: list[Hit], new: list[Hit]) -> list[Hit]:
    best: dict[str, Hit] = {h.id: h for h in existing}
    for h in new:
        if h.id not in best or h.score > best[h.id].score:
            best[h.id] = h
    return sorted(best.values(), key=lambda x: x.score, reverse=True)


def _preview(hits: list[Hit], n: int = 3) -> str:
    if not hits:
        return "(no passages)"
    parts = []
    for h in hits[:n]:
        src = h.source or "?"
        snip = (h.text or "")[:120].replace("\n", " ")
        parts.append(f"- [{src}] {snip}")
    return "\n".join(parts)


def _parse_file_arg(argument: str, question: str) -> tuple[str | None, str]:
    if "|" in argument:
        left, right = argument.split("|", 1)
        return left.strip() or None, right.strip() or question
    names = extract_filenames(argument)
    if names:
        rest = argument
        for name in names:
            rest = re.sub(re.escape(name), " ", rest, flags=re.I)
        rest = rest.strip(" :-")
        return names[0], rest or question
    return argument.strip() or None, question


def run_tool_agent(
    question: str,
    *,
    retrieve_fn: RetrieveFn,
    list_files_fn: ListFn,
    extract_tasks_fn: TasksFn | None = None,
) -> ToolAgentResult:
    if not should_use_tools(question):
        return ToolAgentResult()

    max_steps = max(1, getattr(settings, "agentic_max_steps", 3))
    result = ToolAgentResult(used=True)
    transcript_parts: list[str] = []
    named = extract_filenames(question)

    def observe(label: str, detail: str) -> None:
        result.steps.append(label)
        transcript_parts.append(f"{label}: {detail}")

    # Seed: search each named file so "compare A.pdf and B.pdf" works without a planner.
    for name in named[:3]:
        hits = retrieve_fn(question, source_filter=name)
        result.hits = _merge_hits(result.hits, hits)
        observe(f"FILE {name}", f"{len(hits)} hit(s)")

    for _ in range(max_steps):
        action, argument = parse_action(_plan_next(question, "\n".join(transcript_parts)))
        if action == "FINISH":
            observe("FINISH", "enough evidence")
            break

        if action == "LIST":
            files = list_files_fn() or []
            result.files = files
            preview = ", ".join(files[:12]) if files else "(none)"
            observe("LIST", f"{len(files)} file(s): {preview}")
            continue

        if action == "TASKS":
            result.want_tasks = True
            query = argument or question
            hits = retrieve_fn(query)
            result.hits = _merge_hits(result.hits, hits)
            tasks = extract_tasks_fn(hits, query) if extract_tasks_fn else []
            result.tasks = tasks or result.tasks
            observe("TASKS", f"{len(tasks)} item(s), {len(hits)} hit(s)")
            continue

        if action == "FILE":
            fname, query = _parse_file_arg(argument, question)
            hits = retrieve_fn(query, source_filter=fname)
            result.hits = _merge_hits(result.hits, hits)
            observe(f"FILE {fname or '?'}", f"{len(hits)} hit(s)")
            continue

        query = argument or question
        hits = retrieve_fn(query)
        result.hits = _merge_hits(result.hits, hits)
        observe(f"SEARCH {query[:60]}", f"{len(hits)} hit(s)\n{_preview(hits)}")

    return result
