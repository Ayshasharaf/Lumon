"""Tests for conversational memory."""
from lumon.chat.memory import ConversationMemory, _is_topic_shift, _is_vague


def test_vague_follow_up_with_pronoun():
    assert _is_vague("what about that?")


def test_specific_question_not_vague():
    assert not _is_vague("What is the quarterly revenue forecast?")


def test_single_keyword_not_vague():
    assert not _is_vague("sprint")
    assert not _is_vague("meeting")


def test_topic_shift_meeting_to_sprint():
    assert _is_topic_shift("sprint", "what about the meeting schedule")


def test_expand_query_does_not_blend_new_topic():
    mem = ConversationMemory()
    mem.update("What about the meeting schedule?")
    mem.add_turn("What about the meeting schedule?", "The meeting is on Friday.")
    expanded = mem.expand_query("sprint")
    assert expanded == "sprint"
    assert not mem.is_follow_up("sprint")


def test_expand_query_uses_last_topic_for_pronoun():
    mem = ConversationMemory()
    mem.update("What are the refund deadlines in the contract?")
    expanded = mem.expand_query("tell me more about that")
    assert "refund" in expanded.lower()
    assert "deadlines" in expanded.lower()


def test_context_for_search_empty_on_topic_shift():
    mem = ConversationMemory()
    mem.add_turn("What about meetings?", "Meetings are weekly.")
    assert mem.context_for_search("sprint") == ""


def test_recent_context_after_turns():
    mem = ConversationMemory()
    mem.add_turn("Who owns the budget?", "Finance team owns it.")
    ctx = mem.recent_context()
    assert "User:" in ctx
    assert "budget" in ctx.lower()
