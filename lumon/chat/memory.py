"""Conversational state — topic tracking and chat history buffer."""
from __future__ import annotations

from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.core.memory import ChatMemoryBuffer

from config.settings import settings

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

_VAGUE_THRESHOLD = 2
_TOPIC_MAX_WORDS = 5


def _content_words(text: str) -> list[str]:
    return [w for w in text.lower().split() if w not in _FILLER and len(w) > 2]


def _is_vague(question: str) -> bool:
    return len(_content_words(question)) < _VAGUE_THRESHOLD


class ConversationMemory:
    def __init__(self) -> None:
        self._buffer = ChatMemoryBuffer.from_defaults(token_limit=settings.memory_token_limit)
        self._last_topic: str = ""

    def expand_query(self, question: str) -> str:
        if any(question.lower().endswith(ext) for ext in (".docx", ".pdf", ".txt", ".md", ".csv")):
            return question
        if self._last_topic and _is_vague(question):
            return f"{question} {self._last_topic}"
        return question

    def update(self, question: str) -> None:
        words = _content_words(question)
        if len(words) >= _VAGUE_THRESHOLD:
            self._last_topic = " ".join(words[:_TOPIC_MAX_WORDS])

    def add_turn(self, question: str, answer: str) -> None:
        self._buffer.put(ChatMessage(role=MessageRole.USER, content=question))
        self._buffer.put(ChatMessage(role=MessageRole.ASSISTANT, content=answer))

    def history(self) -> list[ChatMessage]:
        if hasattr(self._buffer, "get_all"):
            return [m for m in self._buffer.get_all() if m.role != MessageRole.SYSTEM]
        return []

    def reset(self) -> None:
        self._buffer = ChatMemoryBuffer.from_defaults(token_limit=settings.memory_token_limit)
        self._last_topic = ""

        