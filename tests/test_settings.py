from config.settings_store import validate_updates, SETTING_DEFS


def test_validate_unknown_key():
    coerced, errors = validate_updates({"not_a_key": 1})
    assert errors
    assert not coerced


def test_validate_retrieval_numbers():
    coerced, errors = validate_updates({"vector_top_k": 20, "rerank_min_score": 0.15})
    assert not errors
    assert coerced["vector_top_k"] == 20
    assert coerced["rerank_min_score"] == 0.15


def test_validate_skips_masked_password():
    coerced, errors = validate_updates({"llm_api_key": "••••••••"})
    assert not errors
    assert "llm_api_key" not in coerced


def test_schema_has_sections():
    sections = {d.section for d in SETTING_DEFS}
    assert "llm" in sections
    assert "retrieval" in sections
