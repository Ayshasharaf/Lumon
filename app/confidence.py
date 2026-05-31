"""
confidence.py — assess result reliability and relevance confidence.

Responsibilities:
  - Score result relevance (0.0 to 1.0)
  - Identify high-confidence vs low-confidence results
  - Flag potentially unreliable results for user feedback
  - Provide confidence metadata for response filtering
"""
import math
from dataclasses import dataclass
from typing import Optional


@dataclass
class ConfidenceScore:
    """Result confidence assessment."""
    overall: float  # 0.0 to 1.0
    relevance: float  # How well does it match the query?
    source_quality: float  # Is the source authoritative?
    recency: float  # Is it recent vs old?
    consensus: float  # Do multiple retrieval methods agree?
    flags: list[str]  # ["low_match", "single_source", "outdated"]
    explanation: str


class ConfidenceScorer:
    """Assess hit quality and relevance confidence."""

    def __init__(self):
        # Tuning constants
        self._relevance_threshold = 0.3
        self._low_confidence_threshold = 0.5
        self._consensus_weight = 0.25

    def score_hit(self, hit: dict, query: str, all_hits: list[dict]) -> ConfidenceScore:
        """
        Score a single retrieval hit.

        Args:
            hit: Retriever output dict with 'text', 'source', 'score', etc.
            query: Original user query
            all_hits: All results (for consensus checking)

        Returns:
            ConfidenceScore with overall + component scores
        """
        relevance = self._score_relevance(hit, query)
        source_quality = self._score_source_quality(hit)
        recency = self._score_recency(hit)
        consensus = self._score_consensus(hit, all_hits)

        # Weighted average
        overall = (
            relevance * 0.40
            + source_quality * 0.20
            + recency * 0.15
            + consensus * self._consensus_weight
        )

        flags = self._generate_flags(relevance, source_quality, recency, consensus)
        explanation = self._explain_confidence(relevance, source_quality, recency, consensus)

        return ConfidenceScore(
            overall=max(0.0, min(1.0, overall)),
            relevance=relevance,
            source_quality=source_quality,
            recency=recency,
            consensus=consensus,
            flags=flags,
            explanation=explanation,
        )

    def _score_relevance(self, hit: dict, query: str) -> float:
        """
        Score how relevant the hit is to the query.

        Uses: reranker score + text-query overlap
        """
        # Reranker score (already 0-1 from sigmoid in retriever.py)
        reranker_score = hit.get("score", 0.3)

        # Text-query overlap: how many query terms appear in hit?
        query_terms = set(w.lower() for w in query.split() if len(w) > 2)
        hit_text = (hit.get("text") or "").lower()
        overlap = sum(1 for term in query_terms if term in hit_text)
        overlap_ratio = overlap / max(len(query_terms), 1) if query_terms else 0.5

        # Combine
        relevance = 0.6 * reranker_score + 0.4 * overlap_ratio
        return max(0.0, min(1.0, relevance))

    def _score_source_quality(self, hit: dict) -> float:
        """
        Score source reliability.

        Heuristics:
          - PDF > text files (more formal)
          - Named sources > unknown
          - Longer parent chunks > short hits
        """
        source = (hit.get("source") or "").lower()
        text_len = len(hit.get("text") or "")

        # File type bonus
        file_bonus = 0.2 if source.endswith(".pdf") else 0.0

        # Named source bonus
        named_bonus = 0.15 if source and source != "unknown" else 0.0

        # Text length heuristic (too short = low confidence)
        if text_len < 50:
            length_score = 0.3
        elif text_len < 200:
            length_score = 0.6
        else:
            length_score = 0.9

        quality = length_score + file_bonus + named_bonus
        return max(0.0, min(1.0, quality))

    def _score_recency(self, hit: dict) -> float:
        """
        Score result recency (stub for metadata support).

        Currently returns neutral score; extend when document
        dates/versions are available in metadata.
        """
        # TODO: Use hit.get("modified_at") when indexer tracks dates
        # For now, assume all indexed docs are equally recent
        return 0.8

    def _score_consensus(self, hit: dict, all_hits: list[dict]) -> float:
        """
        Score agreement across retrieval methods.

        If hit appears in both vector + BM25 results, boost confidence.
        Uses: presence across multiple pipelines.
        """
        if hit.get("_from_vector") and hit.get("_from_bm25"):
            return 1.0
        if hit.get("_from_vector") or hit.get("_from_bm25"):
            return 0.55

        if not all_hits:
            return 0.5

        hit_key = self._hit_key(hit)
        # Simple heuristic: if hit is in top 50% of results, it had high consensus
        rank = next(
            (i for i, h in enumerate(all_hits) if self._hit_key(h) == hit_key),
            len(all_hits),
        )
        rank_percentile = 1.0 - (rank / max(len(all_hits), 1))
        return max(0.3, min(1.0, rank_percentile))

    def _generate_flags(
        self, relevance: float, source_quality: float, recency: float, consensus: float
    ) -> list[str]:
        """Generate human-readable confidence flags."""
        flags = []
        if relevance < 0.35:
            flags.append("low_relevance")
        if source_quality < 0.4:
            flags.append("low_quality_source")
        if recency < 0.5:
            flags.append("potentially_outdated")
        if consensus < 0.4:
            flags.append("single_source_only")
        return flags

    def _explain_confidence(
        self, relevance: float, source_quality: float, recency: float, consensus: float
    ) -> str:
        """Generate brief explanation of confidence score."""
        parts = []
        if relevance > 0.7:
            parts.append("highly relevant match")
        elif relevance > 0.5:
            parts.append("moderately relevant")
        else:
            parts.append("weakly relevant")

        if source_quality > 0.7:
            parts.append("reliable source")
        elif source_quality > 0.4:
            parts.append("reasonable source")
        else:
            parts.append("low-quality source")

        if consensus > 0.6:
            parts.append("confirmed by multiple methods")
        else:
            parts.append("found in single retrieval method")

        return "; ".join(parts)

    @staticmethod
    def _hit_key(hit: dict) -> str:
        """Generate unique key for a hit (for dedup)."""
        import hashlib

        text = (hit.get("text") or "").strip()
        return hashlib.md5(text.encode()).hexdigest()


class ConfidenceFilter:
    """Filter results by confidence threshold."""

    def __init__(self, threshold: float = 0.5):
        """
        Args:
            threshold: Confidence score (0.0-1.0) to keep hits above.
        """
        self.threshold = max(0.0, min(1.0, threshold))
        self.scorer = ConfidenceScorer()

    def filter_hits(self, hits: list[dict], query: str) -> tuple[list[dict], list[dict]]:
        """
        Split hits into high-confidence and low-confidence.

        Returns:
            (high_conf_hits, low_conf_hits) tuples of (hit, score)
        """
        scored = [
            (hit, self.scorer.score_hit(hit, query, hits)) for hit in hits
        ]

        high_conf = [(h, s) for h, s in scored if s.overall >= self.threshold]
        low_conf = [(h, s) for h, s in scored if s.overall < self.threshold]

        return high_conf, low_conf

    def annotate_hits(self, hits: list[dict], query: str) -> list[dict]:
        """Add confidence metadata to each hit."""
        return [
            {
                **hit,
                "confidence": self.scorer.score_hit(hit, query, hits).__dict__,
            }
            for hit in hits
        ]
