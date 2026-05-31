"""
enrichment.py — post-retrieval processing: confidence, entities, tasks.

Runs after HybridRetriever; consumed by chat.py and returned in API metadata.
"""
import os
from dataclasses import dataclass, field

from app.confidence import ConfidenceScorer
from app.entities import Entity, EntityIndexBuilder
from app.tasks import Task, TaskIndex, TaskPriority, TaskStatus


@dataclass
class EnrichmentResult:
    hits: list[dict]
    entities: list[dict] = field(default_factory=list)
    tasks: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    confidence_summary: dict = field(default_factory=dict)

    def as_metadata(self) -> dict:
        return {
            "entities": self.entities,
            "tasks": self.tasks,
            "warnings": self.warnings,
            "confidence": self.confidence_summary,
        }


def _entity_to_dict(entity: Entity) -> dict:
    return {
        "name": entity.name,
        "type": entity.entity_type,
        "mentions": entity.mentions,
        "confidence": round(entity.confidence, 2),
        "sources": [
            {"file": src, "page": page}
            for src, page in entity.sources
        ],
    }


def _task_to_dict(task: Task) -> dict:
    return {
        "description": task.description,
        "status": task.status.value,
        "priority": task.priority.value,
        "owner": task.owner,
        "deadline": task.deadline,
        "source": task.source,
        "page": task.page,
        "confidence": round(task.confidence, 2),
    }


def enrich_hits(query: str, hits: list[dict]) -> EnrichmentResult:
    """Annotate confidence, extract entities/tasks; optionally filter weak hits."""
    if not hits:
        return EnrichmentResult(hits=[])

    scorer = ConfidenceScorer()
    min_conf = float(os.getenv("CONFIDENCE_MIN", "0"))

    annotated: list[dict] = []
    warnings: list[str] = []
    scores: list[float] = []

    for hit in hits:
        cs = scorer.score_hit(hit, query, hits)
        scores.append(cs.overall)
        annotated.append({**hit, "confidence": cs.__dict__})
        for flag in cs.flags:
            msg = f"{hit.get('source', 'unknown')}: {flag}"
            if msg not in warnings:
                warnings.append(msg)

    filtered = annotated
    if min_conf > 0:
        filtered = [
            h for h in annotated
            if h["confidence"]["overall"] >= min_conf
        ]
        if not filtered and annotated:
            warnings.append(
                "All matches were below the confidence threshold; using the best match."
            )
            filtered = [max(annotated, key=lambda h: h["confidence"]["overall"])]

    entity_builder = EntityIndexBuilder()
    entity_builder.add_hits(filtered)

    task_index = TaskIndex()
    task_index.add_hits(filtered)

    return EnrichmentResult(
        hits=filtered,
        entities=[_entity_to_dict(e) for e in entity_builder.index.entities.values()],
        tasks=[_task_to_dict(t) for t in task_index.tasks],
        warnings=warnings,
        confidence_summary={
            "min": round(min(scores), 2) if scores else 0,
            "max": round(max(scores), 2) if scores else 0,
            "avg": round(sum(scores) / len(scores), 2) if scores else 0,
            "count": len(annotated),
        },
    )


def format_tasks_answer(tasks: list[dict]) -> str:
    """Structured reply for task-focused questions."""
    open_statuses = {TaskStatus.OPEN.value, TaskStatus.IN_PROGRESS.value, TaskStatus.UNKNOWN.value}
    open_tasks = [t for t in tasks if t.get("status") in open_statuses]
    if not open_tasks:
        return "No action items were found in the retrieved passages."

    lines = ["Action items from your documents:"]
    for t in open_tasks[:25]:
        line = f"• {t['description']}"
        if t.get("owner"):
            line += f" (assigned: {t['owner']})"
        if t.get("deadline"):
            line += f" — due {t['deadline']}"
        if t.get("priority") not in (TaskPriority.UNKNOWN.value, TaskPriority.MEDIUM.value):
            line += f" [{t['priority']} priority]"
        if t.get("source"):
            page = t.get("page")
            cite = t["source"] + (f", p.{page}" if page else "")
            line += f" [{cite}]"
        lines.append(line)
    return "\n".join(lines)


def format_entities_answer(entities: list[dict]) -> str:
    """Structured reply for entity-focused questions."""
    if not entities:
        return "No named people, projects, or dates were found in the retrieved passages."

    by_type: dict[str, list[dict]] = {}
    for e in entities:
        by_type.setdefault(e["type"], []).append(e)

    lines = ["Entities mentioned in your documents:"]
    for etype in ("PERSON", "PROJECT", "DATE", "TOPIC"):
        group = by_type.get(etype, [])
        if not group:
            continue
        lines.append(f"\n{etype.title()}:")
        for e in sorted(group, key=lambda x: x["name"])[:15]:
            srcs = e.get("sources") or []
            src_hint = ""
            if srcs:
                s = srcs[0]
                src_hint = f" — {s['file']}"
                if s.get("page"):
                    src_hint += f", p.{s['page']}"
            lines.append(f"• {e['name']}{src_hint}")
    return "\n".join(lines)
