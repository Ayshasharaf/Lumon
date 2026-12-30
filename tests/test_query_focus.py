from lumon.retrieval.query import focus_query_for_retrieval, is_draft_query, is_instruction_query


def test_is_instruction_query():
    assert is_instruction_query(
        "Using only documents in my indexed documents, draft a professional email for the client"
    )
    assert not is_instruction_query("what about sprint")


def test_is_draft_query_short_presets():
    assert is_draft_query("draft a professional client email about the migration")
    assert is_draft_query("draft a short whatsapp update for the client")
    assert not is_draft_query("what is the migration timeline?")


def test_focus_query_strips_boilerplate():
    q = (
        "Using only documents in my indexed documents, draft a professional email for the client: "
        "subject line + body, under 150 words"
    )
    focused = focus_query_for_retrieval(q)
    assert "client" in focused.lower()
