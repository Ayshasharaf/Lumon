"""
entities.py — extract and track entities (people, projects, dates, topics).

Responsibilities:
  - Extract named entities from queries and documents
  - Build entity index across documents
  - Link entities to sources for cross-document reference
  - Support entity-based filtering and exploration
"""
import re
from dataclasses import dataclass, field
from collections import defaultdict
from typing import Optional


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
            "project", "initiative", "program", "workstream", "workgroup",
            "team", "task force", "effort", "milestone", "sprint"
        }
        # Topic keywords
        self._topic_keywords = {
            "strategy", "planning", "design", "implementation", "review",
            "analysis", "research", "evaluation", "meeting", "discussion"
        }

    def extract_from_text(self, text: str, source: str = "unknown", page: Optional[int] = None) -> list[Entity]:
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
            entities.append(Entity(
                name=person,
                entity_type="PERSON",
                sources=[(source, page)] if page else [(source, 0)],
                confidence=0.7,
            ))

        # Extract projects
        for project in self._extract_projects(text):
            entities.append(Entity(
                name=project,
                entity_type="PROJECT",
                sources=[(source, page)] if page else [(source, 0)],
                confidence=0.6,
            ))

        # Extract dates
        for date_str in self._extract_dates(text):
            entities.append(Entity(
                name=date_str,
                entity_type="DATE",
                sources=[(source, page)] if page else [(source, 0)],
                confidence=0.85,
            ))

        # Extract topics
        for topic in self._extract_topics(text):
            entities.append(Entity(
                name=topic,
                entity_type="TOPIC",
                sources=[(source, page)] if page else [(source, 0)],
                confidence=0.5,
            ))

        return entities

    def _extract_people(self, text: str) -> list[str]:
        """
        Extract likely person names using heuristics.

        Looks for: Title + Capitalized Words, or repeated capitalized sequences
        """
        people = []

        # Pattern: "Mr. John Smith", "Dr. Sarah Johnson"
        title_pattern = r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sir|Lady)\.\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)"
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

            entities = self.extractor.extract_from_text(text, source, page)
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
