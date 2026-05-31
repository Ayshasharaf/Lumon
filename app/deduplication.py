"""
deduplication.py — remove duplicate or near-duplicate results.

Responsibilities:
  - Detect exact duplicates (same text)
  - Detect near-duplicates (similar content, different sources)
  - Merge duplicate results while preserving source attribution
  - Configurable similarity threshold
"""
import hashlib
from dataclasses import dataclass
from typing import Optional


@dataclass
class DeduplicationResult:
    """Result of deduplication."""
    unique_hits: list[dict]  # Deduplicated results
    merged_count: int  # How many duplicates merged?
    merge_log: list[str]  # Explanation of merges


class ResultDeduplicator:
    """Detect and merge duplicate retriever results."""

    def __init__(self, similarity_threshold: float = 0.85):
        """
        Args:
            similarity_threshold: Jaccard similarity (0.0-1.0) to consider duplicates
        """
        self.similarity_threshold = max(0.0, min(1.0, similarity_threshold))

    def deduplicate(self, hits: list[dict]) -> DeduplicationResult:
        """
        Remove duplicates from hit list.

        Args:
            hits: Retriever output (list of dicts)

        Returns:
            DeduplicationResult with unique hits and merge log
        """
        if not hits:
            return DeduplicationResult([], 0, [])

        unique_hits = []
        merged_count = 0
        merge_log = []

        seen_keys = set()

        for hit in hits:
            hit_key = self._make_key(hit)

            # Check exact match first
            if hit_key in seen_keys:
                merged_count += 1
                merge_log.append(f"Exact duplicate: {hit.get('source', 'unknown')}")
                continue

            # Check near-duplicates against unique hits so far
            duplicate_idx = None
            for i, existing in enumerate(unique_hits):
                if self._are_duplicates(hit, existing):
                    duplicate_idx = i
                    break

            if duplicate_idx is not None:
                # Merge: combine sources
                merged_hit = self._merge_hits(unique_hits[duplicate_idx], hit)
                unique_hits[duplicate_idx] = merged_hit
                merged_count += 1
                merge_log.append(
                    f"Near-duplicate merged: {hit.get('source')} → "
                    f"{unique_hits[duplicate_idx].get('source')}"
                )
            else:
                unique_hits.append(hit)
                seen_keys.add(hit_key)

        return DeduplicationResult(unique_hits, merged_count, merge_log)

    def _make_key(self, hit: dict) -> str:
        """Generate hash key for exact dedup."""
        text = (hit.get("text") or "").strip()
        return hashlib.md5(text.encode()).hexdigest()

    def _are_duplicates(self, hit1: dict, hit2: dict) -> bool:
        """Check if two hits are duplicates (or near-duplicates)."""
        text1 = (hit1.get("text") or "").strip()
        text2 = (hit2.get("text") or "").strip()

        if not text1 or not text2:
            return False

        # Exact match
        if text1 == text2:
            return True

        # Near-duplicate: Jaccard similarity
        similarity = self._jaccard_similarity(text1, text2)
        return similarity >= self.similarity_threshold

    def _jaccard_similarity(self, text1: str, text2: str) -> float:
        """
        Compute Jaccard similarity between two texts.

        Jaccard(A, B) = |A ∩ B| / |A ∪ B|

        Uses word-level tokens.
        """
        set1 = set(text1.lower().split())
        set2 = set(text2.lower().split())

        if not set1 or not set2:
            return 0.0

        intersection = len(set1 & set2)
        union = len(set1 | set2)

        return intersection / union if union > 0 else 0.0

    def _merge_hits(self, hit1: dict, hit2: dict) -> dict:
        """
        Merge two duplicate hits.

        Keeps: text from hit1, combines sources from both
        """
        merged = hit1.copy()

        # Combine sources
        sources = []
        for hit in (hit1, hit2):
            src = hit.get("source")
            page = hit.get("page")
            if src:
                sources.append(f"{src}{'(p.' + str(page) + ')' if page else ''}")

        if sources:
            merged["_merged_sources"] = sources
            merged["_duplicate_count"] = 2

        # Use higher score
        score1 = hit1.get("score", 0.0)
        score2 = hit2.get("score", 0.0)
        merged["score"] = max(score1, score2)

        return merged


class SourceDeduplicator:
    """Deduplicate at the source level (reduce redundant files)."""

    def __init__(self):
        pass

    def group_by_source(self, hits: list[dict]) -> dict[str, list[dict]]:
        """Group hits by source file."""
        grouped = {}
        for hit in hits:
            source = hit.get("source", "unknown")
            if source not in grouped:
                grouped[source] = []
            grouped[source].append(hit)
        return grouped

    def deduplicate_within_source(self, hits: list[dict]) -> list[dict]:
        """Remove duplicate hits from the same source file."""
        deduped_by_source = []
        for source, source_hits in self.group_by_source(hits).items():
            deduped = self._deduplicate_group(source_hits)
            deduped_by_source.extend(deduped)
        return deduped_by_source

    @staticmethod
    def _deduplicate_group(hits: list[dict]) -> list[dict]:
        """Remove duplicates within a single source."""
        seen_texts = set()
        unique = []
        for hit in hits:
            text_key = hashlib.md5((hit.get("text") or "").encode()).hexdigest()
            if text_key not in seen_texts:
                unique.append(hit)
                seen_texts.add(text_key)
        return unique


class DuplicateAggregator:
    """Aggregate duplicate results for summary view."""

    @staticmethod
    def create_aggregate(duplicates: list[dict]) -> dict:
        """
        Create a single aggregated result from duplicates.

        Returns a dict with:
          - Consolidated text (first/best)
          - All source files
          - Average score
        """
        if not duplicates:
            return {}

        # Use first/best
        primary = duplicates[0]

        # Collect all sources
        all_sources = set()
        for hit in duplicates:
            src = hit.get("source")
            if src:
                all_sources.add(src)

        # Average score
        scores = [h.get("score", 0.0) for h in duplicates]
        avg_score = sum(scores) / len(scores) if scores else 0.0

        return {
            "text": primary.get("text"),
            "sources": sorted(list(all_sources)),
            "num_duplicates": len(duplicates),
            "score": avg_score,
            "original_hits": duplicates,
        }
