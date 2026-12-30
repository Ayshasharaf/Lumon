"""Tests for Tier 3 agentic loop and orphan repair."""
from unittest.mock import MagicMock

from lumon.chat.agent import evaluate_and_next_query, run_agentic_loop
from lumon.ingest.orphans import clear_orphan_warnings, get_orphan_warnings, record_orphan_warning, repair_orphans
from lumon.models.schemas import Hit


def test_agentic_loop_merges_hits(monkeypatch):
    monkeypatch.setattr("lumon.chat.agent.settings.agentic_retrieval_enabled", True)
    monkeypatch.setattr("lumon.chat.agent.settings.agentic_max_steps", 2)
    monkeypatch.setattr(
        "lumon.chat.agent.evaluate_and_next_query",
        lambda q, h, tried: (False, "budget forecast") if len(tried) < 2 else (True, None),
    )

    initial = [Hit(id="1", text="a", score=0.5)]
    extra = [Hit(id="2", text="b", score=0.8)]

    def retrieve_fn(q):
        return extra if "forecast" in q else []

    result = run_agentic_loop("question", initial, "question", retrieve_fn)
    assert len(result.hits) == 2
    assert len(result.steps) >= 2


def test_evaluate_sufficient_when_disabled(monkeypatch):
    monkeypatch.setattr("lumon.chat.agent.settings.agentic_retrieval_enabled", False)
    ok, nq = evaluate_and_next_query("q", [], [])
    assert ok is True
    assert nq is None


def test_repair_orphans():
    clear_orphan_warnings()
    record_orphan_warning("doc-1")
    index = MagicMock()
    result = repair_orphans(index)
    assert "doc-1" in result["repaired"]
    assert get_orphan_warnings() == []
    index.delete_ref_doc.assert_called_once_with("doc-1", delete_from_docstore=True)
