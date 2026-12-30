"""Tests for empty-state diagnostics and did-you-mean."""
from lumon.chat.engine import _build_empty_answer
from lumon.models.schemas import QueryDebug
from lumon.retrieval.spellcheck import suggest_did_you_mean
from lumon.retrieval.stats import RetrievalStats


def test_build_empty_answer_scope_hint():
    qd = QueryDebug(original="budget", search_query="budget")
    stats = RetrievalStats(scope_excluded_all=True, candidates_before_scope=5)
    answer, out = _build_empty_answer("budget", qd, stats)
    assert "couldn't find" in answer.lower()
    assert out.empty_reasons == ["scope_filter"]
    assert any("filter" in h.lower() for h in out.empty_hints)


def test_build_empty_answer_rerank_gate():
    qd = QueryDebug(original="refunds", search_query="refunds")
    stats = RetrievalStats(rerank_gate_rejected=True, best_rerank_score=0.08)
    answer, out = _build_empty_answer("refunds", qd, stats)
    assert "rerank" in answer.lower() or "threshold" in answer.lower()
    assert "rerank_gate" in out.empty_reasons


def test_suggest_did_you_mean(monkeypatch):
    monkeypatch.setattr(
        "lumon.retrieval.spellcheck.load_corpus_vocabulary",
        lambda: {"deadline", "report", "quarterly"},
    )
    suggestions = suggest_did_you_mean("deadlnie report")
    assert suggestions
    assert "deadline" in suggestions[0].lower()
