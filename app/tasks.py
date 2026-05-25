"""
tasks.py — extract and track tasks, action items, and deadlines.

Responsibilities:
  - Extract task/action items from documents
  - Identify deadlines and priority levels
  - Link tasks to owners and projects
  - Surface unfinished tasks for follow-up
"""
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Optional
from enum import Enum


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

            extracted = self.extractor.extract_from_text(text, source, page)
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
