"""Tests for Tier 2 retrieval features."""
from lumon.chat.engine import _merge_hits, _has_scope
from lumon.models.schemas import Hit


def test_merge_hits_keeps_best_score():
    a = Hit(id="1", text="a", score=0.5)
    b = Hit(id="1", text="a", score=0.9)
    c = Hit(id="2", text="c", score=0.7)
    merged = _merge_hits([a], [b, c])
    assert len(merged) == 2
    assert merged[0].score == 0.9


def test_has_scope_detects_filters():
    assert _has_scope(source_filter="report.pdf", scope_files=None, scope_collection=None, scope_tags=None)
    assert _has_scope(source_filter=None, scope_files=["a.pdf"], scope_collection=None, scope_tags=None)
    assert not _has_scope(source_filter=None, scope_files=None, scope_collection=None, scope_tags=None)


def test_route_keywords_unchanged():
    from lumon.chat.router import route_keywords, Intent
    plan = route_keywords("Summarize the budget report")
    assert plan.intent == Intent.SUMMARIZE
