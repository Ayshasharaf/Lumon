"""Chat session API — history persistence and export."""
from __future__ import annotations

import json

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import PlainTextResponse

from lumon.chat.engine import clear_session
from lumon.db.metadata import delete_session, get_session_messages, list_sessions

router = APIRouter()


@router.get("/chat/sessions")
def sessions(limit: int = Query(20, ge=1, le=100)):
    return {"sessions": list_sessions(limit)}


@router.get("/chat/{session_id}")
def get_chat(session_id: str):
    messages = get_session_messages(session_id)
    return {"session_id": session_id, "messages": messages}


@router.delete("/chat/{session_id}")
def remove_chat(session_id: str):
    delete_session(session_id)
    clear_session(session_id)
    return {"ok": True, "session_id": session_id}


@router.get("/chat/{session_id}/export")
def export_chat(session_id: str, format: str = Query("md", pattern="^(md|json)$")):
    messages = get_session_messages(session_id)
    if not messages:
        raise HTTPException(status_code=404, detail="Session not found or empty.")

    if format == "json":
        return {"session_id": session_id, "messages": messages}

    lines = [f"# Lumon chat export\n", f"Session: `{session_id}`\n"]
    for m in messages:
        role = "You" if m["role"] == "user" else "Lumon"
        lines.append(f"## {role}\n\n{m['content']}\n")
        if m.get("sources"):
            srcs = ", ".join(
                f"{s.get('file', '?')}" + (f" p.{s['page']}" if s.get("page") else "")
                for s in m["sources"]
            )
            lines.append(f"*Sources: {srcs}*\n")
    body = "\n".join(lines)
    return PlainTextResponse(body, media_type="text/markdown")
