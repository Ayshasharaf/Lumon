"""Session-backed conversation memory with SQLite persistence."""
from __future__ import annotations

from lumon.chat.memory import ConversationMemory
from lumon.db.metadata import add_message, delete_session, ensure_session, get_session_messages

_memories: dict[str, ConversationMemory] = {}


def get_memory(session_id: str) -> ConversationMemory:
    if session_id not in _memories:
        mem = ConversationMemory()
        for turn in get_session_messages(session_id):
            if turn["role"] == "user":
                mem.update(turn["content"])
            if turn["role"] in ("user", "assistant"):
                if turn["role"] == "user":
                    # Pairs restored on assistant turns
                    pass
        _restore_buffer(mem, session_id)
        _memories[session_id] = mem
    return _memories[session_id]


def _restore_buffer(mem: ConversationMemory, session_id: str) -> None:
    from llama_index.core.llms import ChatMessage, MessageRole

    turns = get_session_messages(session_id)
    pending_user: str | None = None
    for turn in turns:
        if turn["role"] == "user":
            pending_user = turn["content"]
            mem.update(turn["content"])
        elif turn["role"] == "assistant" and pending_user:
            mem.add_turn(pending_user, turn["content"])
            pending_user = None


def reset_memory(session_id: str) -> None:
    delete_session(session_id)
    _memories.pop(session_id, None)


def persist_turn(
    session_id: str,
    role: str,
    content: str,
    *,
    sources: list | None = None,
    metadata: dict | None = None,
    debug: dict | None = None,
) -> None:
    ensure_session(session_id)
    add_message(session_id, role, content, sources=sources, metadata=metadata, debug=debug)
