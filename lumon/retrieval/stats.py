"""Retrieval outcome diagnostics for empty-state messaging."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RetrievalStats:
    no_candidates: bool = False
    scope_excluded_all: bool = False
    candidates_before_scope: int = 0
    rerank_gate_rejected: bool = False
    best_rerank_score: float | None = None
    rerank_candidates: int = 0

    def reasons(self) -> list[str]:
        out: list[str] = []
        if self.no_candidates:
            out.append("no_index_matches")
        if self.scope_excluded_all:
            out.append("scope_filter")
        if self.rerank_gate_rejected:
            out.append("rerank_gate")
        return out

    def hint_messages(self) -> list[str]:
        hints: list[str] = []
        if self.scope_excluded_all:
            hints.append(
                "Your file or collection filter excluded all matches — try **All collections** "
                "or remove the scope filter."
            )
        if self.no_candidates:
            hints.append(
                "Nothing in the index matched this query — the topic may not be in your documents, "
                "or wording may be too different."
            )
        if self.rerank_gate_rejected:
            score = f"{self.best_rerank_score:.2f}" if self.best_rerank_score is not None else "low"
            hints.append(
                f"Some possible matches were found but scored below the confidence threshold "
                f"(best: {score}). Try lowering **Rerank min score** in Settings, or rephrase."
            )
        return hints


def merge_stats(primary: RetrievalStats, secondary: RetrievalStats) -> RetrievalStats:
    """Combine stats from two retrieval passes (re-retrieval)."""
    return RetrievalStats(
        no_candidates=primary.no_candidates and secondary.no_candidates,
        scope_excluded_all=primary.scope_excluded_all or secondary.scope_excluded_all,
        candidates_before_scope=max(
            primary.candidates_before_scope, secondary.candidates_before_scope,
        ),
        rerank_gate_rejected=primary.rerank_gate_rejected or secondary.rerank_gate_rejected,
        best_rerank_score=_max_score(primary.best_rerank_score, secondary.best_rerank_score),
        rerank_candidates=max(primary.rerank_candidates, secondary.rerank_candidates),
    )


def _max_score(a: float | None, b: float | None) -> float | None:
    if a is None:
        return b
    if b is None:
        return a
    return max(a, b)
