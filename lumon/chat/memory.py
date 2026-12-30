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

_VAGUE_PRONOUNS = frozenset({
    "it", "its", "that", "this", "these", "those", "them", "same", "one", "there",
})

_VAGUE_THRESHOLD = 2
_TOPIC_MAX_WORDS = 8
_CONTEXT_TURNS = 4
_MIN_STANDALONE_WORD_LEN = 4


def _content_words(text: str) -> list[str]:
    out: list[str] = []
    for raw in text.lower().split():
        w = raw.strip("?.!,\"'")
        if w not in _FILLER and len(w) > 2:
            out.append(w)
    return out


def _topic_words(topic: str) -> set[str]:
    return set(_content_words(topic))


def _is_topic_shift(question: str, last_topic: str) -> bool:
    """True when the user is clearly asking about something different."""
    if not last_topic:
        return False
    q_words = set(_content_words(question))
    if not q_words:
        return False
    prev = _topic_words(last_topic)
    if not prev:
        return bool(q_words)
    overlap = q_words & prev
    # New standalone keyword with no overlap → topic change (e.g. meeting → sprint)
    if len(q_words) == 1 and not overlap:
        return True
    # Mostly new words and little overlap
    if len(q_words) >= 2 and len(overlap) <= max(0, len(q_words) // 3):
        new_only = q_words - prev
        if len(new_only) >= 2:
            return True
    return False


def _is_vague(question: str) -> bool:
    words = _content_words(question)
    # Single substantive term ("sprint", "meeting") is a valid search query — not vague
    if len(words) == 1 and len(words[0]) >= _MIN_STANDALONE_WORD_LEN:
        return False
    if len(words) < _VAGUE_THRESHOLD:
        return True
    tokens = question.lower().split()
    if any(t.rstrip("?.!,") in _VAGUE_PRONOUNS for t in tokens):
        return len(words) < 4
    return False


class ConversationMemory:
    def __init__(self) -> None:
        self._buffer = ChatMemoryBuffer.from_defaults(token_limit=settings.memory_token_limit)
        self._last_topic: str = ""
        self._last_answer_snippet: str = ""

    def is_follow_up(self, question: str) -> bool:
        """True only when this message should inherit the previous search topic."""
        if not self._last_topic:
            return False
        if _is_topic_shift(question, self._last_topic):
            return False
        return _is_vague(question)

    def topic_shift(self, question: str) -> bool:
        return bool(self._last_topic and _is_topic_shift(question, self._last_topic))

    def expand_query(self, question: str) -> str:
        if any(question.lower().endswith(ext) for ext in (".docx", ".pdf", ".txt", ".md", ".csv", ".xlsx")):
            return question
        if not self.is_follow_up(question):
            return question
        expanded = f"{question} {self._last_topic}"
        if self._last_answer_snippet:
            expanded = f"{expanded} {self._last_answer_snippet}"
        return expanded

    def update(self, question: str) -> None:
        words = _content_words(question)
        if not words:
            return
        if self._last_topic and _is_topic_shift(question, self._last_topic):
            self._last_answer_snippet = ""
        if len(words) >= 1:
            self._last_topic = " ".join(words[:_TOPIC_MAX_WORDS])

    def note_answer(self, answer: str) -> None:
        snippet = " ".join(answer.split()[:12])
        if snippet:
            self._last_answer_snippet = snippet

    def recent_context(self, max_turns: int = _CONTEXT_TURNS) -> str:
        history = self.history()
        if not history:
            return ""
        lines: list[str] = []
        for msg in history[-max_turns * 2:]:
            role = "User" if msg.role == MessageRole.USER else "Assistant"
            text = str(msg.content or "").strip()
            if text:
                lines.append(f"{role}: {text[:300]}")
        return "\n".join(lines)

    def context_for_search(self, question: str) -> str:
        """
        Memory for query rewrite / multi-query.
        Omit prior turns on topic shift so retrieval is not poisoned by the old subject.
        """
        if not self.is_follow_up(question):
            return ""
        return self.recent_context(max_turns=2)

    def add_turn(self, question: str, answer: str) -> None:
        self._buffer.put(ChatMessage(role=MessageRole.USER, content=question))
        self._buffer.put(ChatMessage(role=MessageRole.ASSISTANT, content=answer))
        self.note_answer(answer)

    def history(self) -> list[ChatMessage]:
        if hasattr(self._buffer, "get_all"):
            return [m for m in self._buffer.get_all() if m.role != MessageRole.SYSTEM]
        return []

    def reset(self) -> None:
        self._buffer = ChatMemoryBuffer.from_defaults(token_limit=settings.memory_token_limit)
        self._last_topic = ""
        self._last_answer_snippet = ""
