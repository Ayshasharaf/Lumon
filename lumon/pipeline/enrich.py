"""
Optional entity/task extraction after retrieval.

Scoring is handled solely by the cross-encoder in lumon.retrieval.hybrid (Hit.score).
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional

from lumon.models.schemas import Hit


# --- entities ---


@dataclass
class Entity:
    """Extracted entity with metadata."""
    name: str
    entity_type: str  # "PERSON", "PROJECT", "DATE", "TOPIC", "LOCATION"
    sources: list[tuple[str, int]] = field(default_factory=list)  # [(filename, page)]
    mentions: int = 0
    confidence: float = 0.8


@dataclass
class EntityIndex:
    """Cross-document entity reference index."""
    entities: dict[str, Entity] = field(default_factory=dict)
    # Quick lookup by type
    by_type: dict[str, list[Entity]] = field(default_factory=lambda: defaultdict(list))
    # By source file
    by_source: dict[str, list[Entity]] = field(default_factory=lambda: defaultdict(list))


class EntityExtractor:
    """Extract entities from text using heuristics and patterns."""

    def __init__(self):
        # Common name prefixes
        self._name_prefixes = {"mr", "mrs", "ms", "dr", "prof", "sir", "lady"}

        # Project keywords (case-insensitive)
        self._project_keywords = {
            "project",
            "initiative",
            "program",
            "workstream",
            "workgroup",
            "team",
            "task force",
            "effort",
            "milestone",
            "sprint",
        }

        # Topic keywords
        self._topic_keywords = {
            "strategy",
            "planning",
            "design",
            "implementation",
            "review",
            "analysis",
            "research",
            "evaluation",
            "meeting",
            "discussion",
        }

    def extract_from_text(
        self,
        text: str,
        source: str = "unknown",
        page=None,
        hit_score: float = 1.0,
    ) -> list[Entity]:
        """
        Extract entities from a text chunk.

        Args:
            text: Text to extract from
            source: Source filename
            page: Page number

        Returns:
            List of Entity objects
        """
        entities = []

        # Extract people
        for person in self._extract_people(text):
            entities.append(
                Entity(
                    name=person,
                    entity_type="PERSON",
                    sources=[(source, page)] if page else [(source, 0)],
                    confidence=round(0.7 * hit_score, 3),
                )
            )

        # Extract projects
        for project in self._extract_projects(text):
            entities.append(
                Entity(
                    name=project,
                    entity_type="PROJECT",
                    sources=[(source, page)] if page else [(source, 0)],
                    confidence=round(0.6 * hit_score, 3),
                )
            )

        # Extract dates
        for date_str in self._extract_dates(text):
            entities.append(
                Entity(
                    name=date_str,
                    entity_type="DATE",
                    sources=[(source, page)] if page else [(source, 0)],
                    confidence=round(0.85 * hit_score, 3),
                )
            )

        # Extract topics
        for topic in self._extract_topics(text):
            entities.append(
                Entity(
                    name=topic,
                    entity_type="TOPIC",
                    sources=[(source, page)] if page else [(source, 0)],
                    confidence=round(0.5 * hit_score, 3),
                )
            )

        return entities

    def _extract_people(self, text: str) -> list[str]:
        """
        Extract likely person names using heuristics.

        Looks for: Title + Capitalized Words, or repeated capitalized sequences.
        """
        people = []

        # Pattern: "Mr. John Smith", "Dr. Sarah Johnson"
        title_pattern = (
            r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sir|Lady)\.\s+"
            r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)"
        )

        for match in re.finditer(title_pattern, text):
            name = match.group(1).strip()
            if name and len(name) > 2:
                people.append(name)

        # Pattern: Capitalized words that repeat (likely names)
        # "John mentioned that John thinks..." → John
        capitalized = re.findall(r"\b([A-Z][a-z]+)\b", text)

        freq = {}
        for word in capitalized:
            if word not in {"The", "A", "I", "In", "On", "At", "This", "That"}:
                freq[word] = freq.get(word, 0) + 1

        # If appears 2+ times, likely a person name
        for name, count in freq.items():
            if count >= 2 and len(name) > 2:
                people.append(name)

        return list(set(people))

    def _extract_projects(self, text: str) -> list[str]:
        """Extract project/initiative names."""
        projects = []

        # Look for project keywords followed by proper nouns
        for keyword in self._project_keywords:
            pattern = rf"\b{keyword}\s+(['\"])?([A-Z][A-Za-z0-9\s\-_'\"]*)\1?"
            for match in re.finditer(pattern, text, re.IGNORECASE):
                proj_name = match.group(2).strip()
                if proj_name and len(proj_name) > 2 and len(proj_name) < 100:
                    projects.append(proj_name)

        # All-caps acronyms (PROJECT, INITIATIVE)
        acronyms = re.findall(r"\b[A-Z][A-Z0-9]{2,}\b", text)
        for acr in acronyms:
            if len(acr) <= 10:
                projects.append(acr)

        return list(set(projects))

    def _extract_dates(self, text: str) -> list[str]:
        """Extract date references."""
        dates = []

        # Patterns: Jan 15, 2024 | 2024-01-15 | Q1 2024 | FY2024
        patterns = [
            r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4}",
            r"\b\d{4}-\d{2}-\d{2}",
            r"\b(?:Q[1-4]|FY)\s*\d{4}",
            r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4}",
        ]

        for pattern in patterns:
            dates.extend(re.findall(pattern, text, re.IGNORECASE))

        return list(set(dates))

    def _extract_topics(self, text: str) -> list[str]:
        """Extract discussion topics."""
        topics = []

        # Look for topic keywords
        for keyword in self._topic_keywords:
            count = len(re.findall(rf"\b{keyword}\b", text, re.IGNORECASE))
            if count > 0:
                topics.append(keyword.capitalize())

        return list(set(topics))


class EntityIndexBuilder:
    """Build cross-document entity index."""

    def __init__(self):
        self.extractor = EntityExtractor()
        self.index = EntityIndex()

    def add_hits(self, hits: list[dict]) -> None:
        """Add entities from retriever hits to index."""
        for hit in hits:
            text = hit.get("text", "")
            source = hit.get("source", "unknown")
            page = hit.get("page")
            hit_score = float(hit.get("score", 1.0))   # add this
            entities = self.extractor.extract_from_text(text, source, page, hit_score=hit_score)
            self._merge_entities(entities)

    def _merge_entities(self, entities: list[Entity]) -> None:
        """Merge extracted entities into index, deduplicating."""
        for entity in entities:
            key = (entity.name.lower(), entity.entity_type)

            if key not in self.index.entities:
                self.index.entities[key] = entity
                self.index.by_type[entity.entity_type].append(entity)
                if entity.sources:
                    source_name = entity.sources[0][0]
                    self.index.by_source[source_name].append(entity)
            else:
                # Merge: update sources
                existing = self.index.entities[key]
                existing.sources.extend(entity.sources)
                existing.sources = list(set(existing.sources))  # deduplicate
                existing.mentions += 1

    def get_entities_by_type(self, entity_type: str) -> list[Entity]:
        """Get all entities of a specific type."""
        return self.index.by_type.get(entity_type, [])

    def get_entities_by_source(self, source: str) -> list[Entity]:
        """Get all entities mentioned in a source."""
        return self.index.by_source.get(source, [])

    def find_entity(self, name: str) -> Optional[Entity]:
        """Look up entity by name (case-insensitive)."""
        key = (name.lower(), None)
        for (stored_name, etype), entity in self.index.entities.items():
            if stored_name == name.lower():
                return entity
        return None

    def entities_for_hit(self, hit: dict) -> list[Entity]:
        """Get all entities mentioned in a hit."""
        text = hit.get("text", "")
        source = hit.get("source", "unknown")
        return self.extractor.extract_from_text(text, source, hit.get("page"))

    def summarize(self) -> dict:
        """Return summary stats."""
        return {
            "total_entities": len(self.index.entities),
            "by_type": {etype: len(ents) for etype, ents in self.index.by_type.items()},
            "by_source": {src: len(ents) for src, ents in self.index.by_source.items()},
        }

# --- tasks ---


class TaskStatus(Enum):
    """Task completion status."""
    OPEN = "open"
    IN_PROGRESS = "in_progress"
    BLOCKED = "blocked"
    DONE = "done"
    UNKNOWN = "unknown"


class TaskPriority(Enum):
    """Task priority level."""
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    UNKNOWN = "unknown"


@dataclass
class Task:
    """Extracted task/action item."""
    description: str
    status: TaskStatus = TaskStatus.UNKNOWN
    priority: TaskPriority = TaskPriority.UNKNOWN
    owner: Optional[str] = None  # Person responsible
    deadline: Optional[str] = None  # Date string
    project: Optional[str] = None  # Associated project
    source: Optional[str] = None  # Document source
    page: Optional[int] = None
    confidence: float = 0.5


class TaskExtractor:
    """Extract tasks from text using heuristics and patterns."""

    def __init__(self):
        # Task starter keywords
        self._task_starters = {
            "task:", "action:", "do:", "must:", "should:", "need to:", "will:",
            "assigned to:", "responsible for:", "deliverable:", "todo:", "to-do:",
            "follow up:", "follow-up:", "next:", "then:", "implement:", "develop:",
            "create:", "build:", "design:", "review:", "analyze:", "investigate:"
        }

        # Priority keywords
        self._priority_keywords = {
            "critical": TaskPriority.CRITICAL,
            "urgent": TaskPriority.CRITICAL,
            "high": TaskPriority.HIGH,
            "important": TaskPriority.HIGH,
            "priority": TaskPriority.HIGH,
            "medium": TaskPriority.MEDIUM,
            "normal": TaskPriority.MEDIUM,
            "low": TaskPriority.LOW,
            "nice-to-have": TaskPriority.LOW,
            "optional": TaskPriority.LOW,
        }

        # Status keywords
        self._status_keywords = {
            "open": TaskStatus.OPEN,
            "todo": TaskStatus.OPEN,
            "in progress": TaskStatus.IN_PROGRESS,
            "wip": TaskStatus.IN_PROGRESS,
            "blocked": TaskStatus.BLOCKED,
            "on hold": TaskStatus.BLOCKED,
            "done": TaskStatus.DONE,
            "completed": TaskStatus.DONE,
            "finished": TaskStatus.DONE,
            "closed": TaskStatus.DONE,
        }

    def extract_from_text(
        self, text: str, source: str = "unknown", page: Optional[int] = None
    ) -> list[Task]:
        """
        Extract tasks from text.

        Args:
            text: Text to extract from
            source: Source filename
            page: Page number

        Returns:
            List of Task objects
        """
        tasks = []

        # Split by line and look for task patterns
        lines = text.split("\n")
        for i, line in enumerate(lines):
            task = self._parse_line_as_task(line, source, page)
            if task:
                # Try to infer context from surrounding lines
                if i > 0:
                    task.owner = task.owner or self._extract_owner(lines[i - 1])
                if i < len(lines) - 1:
                    task.deadline = task.deadline or self._extract_deadline(lines[i + 1])

                tasks.append(task)

        # Also look for bullet lists
        tasks.extend(self._extract_from_bullets(text, source, page))

        return tasks

    def _parse_line_as_task(self, line: str, source: str, page: Optional[int]) -> Optional[Task]:
        """Try to parse a single line as a task."""
        stripped = line.strip()
        if not stripped or len(stripped) < 5:
            return None

        # Check for task starter keywords
        starter_found = False
        for starter in self._task_starters:
            if stripped.lower().startswith(starter):
                starter_found = True
                # Remove starter
                description = stripped[len(starter):].strip()
                break

        if not starter_found:
            # Still check for bullet/checkbox patterns
            if stripped.startswith(("- ", "* ", "[ ]", "[x]", "•")):
                description = re.sub(r"^[\-\*\[\]\•\s]+", "", stripped).strip()
            else:
                return None

        if not description or len(description) < 3:
            return None

        # Extract metadata
        status = self._extract_status(description)
        priority = self._extract_priority(description)
        owner = self._extract_owner(description)
        deadline = self._extract_deadline(description)

        return Task(
            description=description,
            status=status,
            priority=priority,
            owner=owner,
            deadline=deadline,
            source=source,
            page=page,
            confidence=0.6,
        )

    def _extract_from_bullets(self, text: str, source: str, page: Optional[int]) -> list[Task]:
        """Extract tasks from bullet lists."""
        tasks = []
        # Regex for bullet lists
        bullet_pattern = r"^[\s]*[\-\*\•]\s+(.+)$"
        for match in re.finditer(bullet_pattern, text, re.MULTILINE):
            line = match.group(1).strip()
            if len(line) > 5 and not line[0].isupper() or "task" in line.lower():
                task = Task(
                    description=line,
                    status=self._extract_status(line),
                    priority=self._extract_priority(line),
                    owner=self._extract_owner(line),
                    deadline=self._extract_deadline(line),
                    source=source,
                    page=page,
                    confidence=0.5,
                )
                tasks.append(task)
        return tasks

    def _extract_status(self, text: str) -> TaskStatus:
        """Detect task status from text."""
        text_lower = text.lower()
        for keyword, status in self._status_keywords.items():
            if keyword in text_lower:
                return status
        return TaskStatus.UNKNOWN

    def _extract_priority(self, text: str) -> TaskPriority:
        """Detect task priority from text."""
        text_lower = text.lower()
        for keyword, priority in self._priority_keywords.items():
            if keyword in text_lower:
                return priority
        return TaskPriority.UNKNOWN

    def _extract_owner(self, text: str) -> Optional[str]:
        """Extract task owner/assignee from text."""
        # Pattern: "assigned to John" or "@john" or "john's task"
        patterns = [
            r"assigned to\s+([A-Z][a-z]+)",
            r"@([A-Z][a-z]+)",
            r"([A-Z][a-z]+)'s\s+task",
            r"for\s+([A-Z][a-z]+)",
        ]
        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                return match.group(1)
        return None

    def _extract_deadline(self, text: str) -> Optional[str]:
        """Extract deadline/due date from text."""
        # Patterns: "due Jan 15", "deadline: 2024-01-15", "by Friday"
        patterns = [
            r"due\s+(?:to|by)?\s*([\w\s,]+?)(?:[.;,]|$)",
            r"deadline[:\s]+([^.;,]+)",
            r"by\s+([\w\s]+?)(?:[.;,]|$)",
        ]
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                date_str = match.group(1).strip()
                if date_str and len(date_str) < 50:
                    return date_str
        return None


class TaskIndex:
    """Index and search tasks across documents."""

    def __init__(self):
        self.extractor = TaskExtractor()
        self.tasks: list[Task] = []

    def add_hits(self, hits: list[dict]) -> None:
        """Extract tasks from retriever hits."""
        for hit in hits:
            text = hit.get("text", "")
            source = hit.get("source", "unknown")
            page = hit.get("page")
            hit_score = float(hit.get("score", 1.0))
            extracted = self.extractor.extract_from_text(text, source, page,)
            self.tasks.extend(extracted)

    def get_open_tasks(self) -> list[Task]:
        """Get all unfinished tasks."""
        return [
            t for t in self.tasks
            if t.status in (TaskStatus.OPEN, TaskStatus.IN_PROGRESS, TaskStatus.UNKNOWN)
        ]

    def get_tasks_by_owner(self, owner: str) -> list[Task]:
        """Get tasks assigned to a person."""
        return [t for t in self.tasks if t.owner and t.owner.lower() == owner.lower()]

    def get_high_priority_tasks(self) -> list[Task]:
        """Get critical and high-priority tasks."""
        return [
            t for t in self.tasks
            if t.priority in (TaskPriority.CRITICAL, TaskPriority.HIGH)
        ]

    def get_overdue_tasks(self) -> list[Task]:
        """Get tasks past their deadline (heuristic)."""
        # Stub: would need proper date parsing
        return []

    def summary(self) -> dict:
        """Return summary stats."""
        open_tasks = self.get_open_tasks()
        high_priority = self.get_high_priority_tasks()

        return {
            "total_tasks": len(self.tasks),
            "open": len(open_tasks),
            "in_progress": sum(1 for t in self.tasks if t.status == TaskStatus.IN_PROGRESS),
            "done": sum(1 for t in self.tasks if t.status == TaskStatus.DONE),
            "high_priority": len(high_priority),
            "by_owner": self._count_by_owner(),
        }

    def _count_by_owner(self) -> dict[str, int]:
        """Count tasks by owner."""
        counts = {}
        for task in self.tasks:
            if task.owner:
                counts[task.owner] = counts.get(task.owner, 0) + 1
        return counts

# --- enrichment API ---
@dataclass
class EnrichmentResult:
    hits: list[Hit]

    entities: list[dict] = field(default_factory=list)

    tasks: list[dict] = field(default_factory=list)

    warnings: list[str] = field(default_factory=list)

    enrichment_skipped: bool = False


    def as_metadata(self) -> dict:

        return {

            "entities": self.entities,

            "tasks": self.tasks,

            "warnings": self.warnings,

        }


def _hit_for_extraction(hit: Hit) -> dict:

    return hit.to_pipeline_dict()


def _entity_to_dict(entity: Entity) -> dict:

    return {

        "name": entity.name,

        "type": entity.entity_type,

        "mentions": entity.mentions,

        "confidence": round(entity.confidence, 2),

        "sources": [{"file": src, "page": page} for src, page in entity.sources],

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


def enrich_hits(

    hits: list[Hit],

    *,

    run_extraction: bool = False,

) -> list[Hit]:

    """Pass-through hits; optional entity/task extraction via enrich_with_metadata."""

    return enrich_with_metadata(hits, run_extraction=run_extraction).hits


def enrich_with_metadata(

    hits: list[Hit],

    *,

    run_extraction: bool = False,

) -> EnrichmentResult:

    if not hits:

        return EnrichmentResult(hits=[], enrichment_skipped=not run_extraction)


    entities: list[dict] = []

    tasks: list[dict] = []

    if run_extraction:

        dict_hits = [_hit_for_extraction(h) for h in hits]

        entity_builder = EntityIndexBuilder()

        entity_builder.add_hits(dict_hits)

        entities = [_entity_to_dict(e) for e in entity_builder.index.entities.values()]


        task_index = TaskIndex()

        task_index.add_hits(dict_hits)

        tasks = [_task_to_dict(t) for t in task_index.tasks]


    return EnrichmentResult(

        hits=hits,

        entities=entities,

        tasks=tasks,

        enrichment_skipped=not run_extraction,

    )


def format_tasks_answer(tasks: list[dict]) -> str:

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


