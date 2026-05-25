"""
memory.py — conversational state.

Responsibilities:
  - Track the last meaningful topic for query expansion
  - Wrap LlamaIndex ChatMemoryBuffer
  - Expand short/vague follow-up queries with the saved topic
  - Verify that expansion actually adds new information before applying it
"""
import os
from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.core.memory import ChatMemoryBuffer


# ── Filler words stripped when deciding if a query is "vague" ────────────────
_FILLER = {
    "what", "which", "where", "when", "how", "why", "who",
    "is", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "can", "could", "will", "would", "should", "may", "might",
    "the", "a", "an", "this", "that", "these", "those",
    "it", "its", "they", "them", "their", "i", "my", "me", "we", "our",
    "you", "your", "he", "she", "his", "her",
    "tell", "give", "show", "find", "get", "list", "explain",
    "describe", "provide", "look", "want", "need",
    "about", "and", "or", "of", "to", "in", "for", "on", "at",
    "from", "with", "by", "as", "into", "onto",
    "any", "some", "more", "also", "please", "just", "me",
    "information", "info",
}

_VAGUE_THRESHOLD = 2   # fewer content words than this → vague
_TOPIC_MAX_WORDS = 5   # cap saved topic length


def _content_words(text: str) -> list[str]:
    return [w for w in text.lower().split() if w not in _FILLER and len(w) > 2]


def _is_vague(question: str) -> bool:
    return len(_content_words(question)) < _VAGUE_THRESHOLD


def _expansion_adds_value(question: str, topic: str) -> bool:
    """
    Return True only if appending `topic` to `question` introduces at least one
    content word that is not already present in the question.

    Without this check, a topic like "budget" appended to "what is the budget"
    produces "what is the budget budget" — no new signal, just noise.

    Examples:
      question="tell me more", topic="budget allocation"  → True  (new words)
      question="what about budget", topic="budget"        → False (no new words)
      question="hm", topic="Q3 budget allocation"        → True  (all new)
    """
    question_words = set(_content_words(question))
    topic_words    = set(_content_words(topic))
    return bool(topic_words - question_words)


class ConversationMemory:
    """Holds chat history buffer + last topic for query expansion."""

    def __init__(self):
        limit = max(200, int(os.getenv("MEMORY_TOKEN_LIMIT", 280)))
        self._buffer = ChatMemoryBuffer.from_defaults(token_limit=limit)
        self._last_topic: str = ""

    # ── Public API ────────────────────────────────────────────────────────────

    def expand_query(self, question: str) -> str:
        """
        Append saved topic to short/vague follow-ups — but only when the
        topic actually adds new content words not already in the question.
        """
        if not self._last_topic:
            return question

        if not _is_vague(question):
            return question

        if not _expansion_adds_value(question, self._last_topic):
            # Topic would be redundant — skip expansion to avoid noisy queries
            return question

        return f"{question} {self._last_topic}"

    def update(self, question: str) -> None:
        """Save topic from the *original* question (before expansion)."""
        words = _content_words(question)
        if len(words) >= _VAGUE_THRESHOLD:
            self._last_topic = " ".join(words[:_TOPIC_MAX_WORDS])

    def add_turn(self, question: str, answer: str) -> None:
        self._buffer.put(ChatMessage(role=MessageRole.USER,    content=question))
        self._buffer.put(ChatMessage(role=MessageRole.ASSISTANT, content=answer))

    def history(self) -> list[ChatMessage]:
        if hasattr(self._buffer, "get_all"):
            return [m for m in self._buffer.get_all() if m.role != MessageRole.SYSTEM]
        return []

    def reset(self) -> None:
        limit = max(200, int(os.getenv("MEMORY_TOKEN_LIMIT", 280)))
        self._buffer = ChatMemoryBuffer.from_defaults(token_limit=limit)
        self._last_topic = ""