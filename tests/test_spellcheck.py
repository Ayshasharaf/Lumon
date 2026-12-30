"""Tests for query spell correction."""
from lumon.retrieval.spellcheck import correct_query, invalidate_vocab_cache


def test_correct_query_preserves_summarize(monkeypatch):
    monkeypatch.setattr(
        "lumon.retrieval.spellcheck.load_corpus_vocabulary",
        lambda: {"main", "topics", "covered", "summaries", "report"},
    )
    monkeypatch.setattr("lumon.retrieval.spellcheck._load_spell_checker", lambda: None)
    result = correct_query("Summarize the main topics covered", enabled=True)
    assert "Summarize" in result.corrected or "summarize" in result.corrected.lower()
    assert "Summaries" not in result.corrected


def test_correct_query_no_vocab_unchanged(monkeypatch):
    monkeypatch.setattr(
        "lumon.retrieval.spellcheck.load_corpus_vocabulary",
        lambda: set(),
    )
    result = correct_query("deadline report", enabled=True)
    assert result.corrected == "deadline report"
    assert not result.changed


def test_correct_query_fixes_typo_against_vocab(monkeypatch):
    monkeypatch.setattr(
        "lumon.retrieval.spellcheck.load_corpus_vocabulary",
        lambda: {"deadline", "report", "quarterly", "budget"},
    )
    monkeypatch.setattr("lumon.retrieval.spellcheck._load_spell_checker", lambda: None)
    result = correct_query("deadlnie report", enabled=True)
    assert "deadline" in result.corrected
    assert result.changed


def test_correct_query_disabled(monkeypatch):
    monkeypatch.setattr(
        "lumon.retrieval.spellcheck.load_corpus_vocabulary",
        lambda: {"deadline"},
    )
    result = correct_query("deadlnie", enabled=False)
    assert result.corrected == "deadlnie"


def test_invalidate_vocab_cache():
    invalidate_vocab_cache()
