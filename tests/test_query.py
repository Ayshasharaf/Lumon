from lumon.retrieval.query import compact_alnum, literal_match, literal_terms, match_snippet, normalize_retrieval_query, search_variants


def test_compact_alnum_normalizes_spacing_and_punctuation():
    assert compact_alnum("meet up") == "meetup"
    assert compact_alnum("meet-up") == "meetup"
    assert compact_alnum("meetup point") == "meetuppoint"


def test_literal_match_requires_all_words_for_multi_word_query():
    yes, strong = literal_match("UI pickup&drop -> meet up point for users", "meetup point")
    assert yes
    assert strong

    no, _ = literal_match("cancellation fee is 20 OMR refund amount", "meetup point")
    assert not no


def test_literal_terms_uses_compact_form():
    assert "meetuppoint" in [compact_alnum(t) for t in literal_terms("meetup point")]


def test_match_snippet_centers_on_match():
    text = "aaa " * 20 + "meet up point here" + " bbb" * 20
    snip = match_snippet(text, "meetup point")
    assert "meet up point" in snip


def test_normalize_strips_conversational_wrapper():
    assert normalize_retrieval_query("what did I say about meetup point") == "meetup point"
