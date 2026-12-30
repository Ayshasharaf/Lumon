"""SQLite metadata — files, tags, collections, chat history."""
from __future__ import annotations

import json
import os
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

from config.settings import settings

_lock = threading.Lock()
_conn: sqlite3.Connection | None = None

_SCHEMA = """
CREATE TABLE IF NOT EXISTS files (
    path TEXT PRIMARY KEY,
    basename TEXT NOT NULL,
    collection TEXT DEFAULT '',
    size_bytes INTEGER DEFAULT 0,
    file_hash TEXT DEFAULT '',
    indexed_at TEXT,
    page_count INTEGER DEFAULT 0,
    chunk_count INTEGER DEFAULT 0,
    parent_count INTEGER DEFAULT 0,
    ocr_pages INTEGER DEFAULT 0,
    status TEXT DEFAULT 'pending'
);
CREATE TABLE IF NOT EXISTS tags (
    name TEXT PRIMARY KEY
);
CREATE TABLE IF NOT EXISTS file_tags (
    file_path TEXT NOT NULL,
    tag TEXT NOT NULL,
    PRIMARY KEY (file_path, tag),
    FOREIGN KEY (file_path) REFERENCES files(path) ON DELETE CASCADE,
    FOREIGN KEY (tag) REFERENCES tags(name) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS chat_sessions (
    id TEXT PRIMARY KEY,
    title TEXT DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chat_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    sources_json TEXT DEFAULT '[]',
    metadata_json TEXT DEFAULT '{}',
    debug_json TEXT DEFAULT '{}',
    created_at TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES chat_sessions(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON chat_messages(session_id, id);
CREATE INDEX IF NOT EXISTS idx_files_collection ON files(collection);
CREATE TABLE IF NOT EXISTS chat_memory (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    question TEXT NOT NULL,
    answer_summary TEXT DEFAULT '',
    embedding_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chat_memory_session ON chat_memory(session_id);
"""


def _db_path() -> str:
    path = os.path.abspath(settings.db_file)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    return path


def reset_db() -> None:
    """Close the connection (e.g. before storage/ is wiped). Re-opens on next use."""
    global _conn
    with _lock:
        if _conn is not None:
            try:
                _conn.close()
            except Exception:
                pass
            _conn = None


def _connect() -> sqlite3.Connection:
    global _conn
    _migrate_legacy_db()
    conn = sqlite3.connect(_db_path(), check_same_thread=False, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(_SCHEMA)
    _migrate_schema(conn)
    conn.commit()
    _conn = conn
    return conn


def _ensure_conn() -> sqlite3.Connection:
    """Return a live connection, reopening after reset_db() or close."""
    global _conn
    if _conn is not None:
        try:
            _conn.execute("SELECT 1")
            return _conn
        except sqlite3.ProgrammingError:
            _conn = None
    return _connect()


def init_db() -> None:
    with _lock:
        _ensure_conn()


def _migrate_legacy_db() -> None:
    """Move metadata DB out of storage/ if an old copy exists."""
    legacy = os.path.join(os.path.abspath(settings.persist_dir), "lumon.db")
    target = _db_path()
    if os.path.isfile(legacy) and not os.path.isfile(target):
        import shutil
        shutil.copy2(legacy, target)


def _migrate_schema(conn: sqlite3.Connection) -> None:
    cols = {r[1] for r in conn.execute("PRAGMA table_info(files)")}
    if "stage" not in cols:
        conn.execute("ALTER TABLE files ADD COLUMN stage TEXT DEFAULT ''")
    if "failure_reason" not in cols:
        conn.execute("ALTER TABLE files ADD COLUMN failure_reason TEXT DEFAULT ''")


def _truncate(text: str, n: int = 60) -> str:
    s = (text or "").strip().replace("\n", " ")
    if len(s) <= n:
        return s
    return s[: n - 1] + "…"


def get_db() -> sqlite3.Connection:
    with _lock:
        return _ensure_conn()


@contextmanager
def db_tx() -> Iterator[sqlite3.Connection]:
    with _lock:
        conn = _ensure_conn()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise


@contextmanager
def db_read() -> Iterator[sqlite3.Connection]:
    """Hold the DB lock for read queries (safe during reindex reset_db)."""
    with _lock:
        yield _ensure_conn()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def upsert_file(
    path: str,
    *,
    basename: str,
    collection: str = "",
    size_bytes: int = 0,
    file_hash: str = "",
    page_count: int = 0,
    chunk_count: int = 0,
    parent_count: int = 0,
    ocr_pages: int = 0,
    status: str = "indexed",
    stage: str = "",
    failure_reason: str = "",
) -> None:
    with db_tx() as conn:
        conn.execute(
            """
            INSERT INTO files (path, basename, collection, size_bytes, file_hash,
                               indexed_at, page_count, chunk_count, parent_count, ocr_pages,
                               status, stage, failure_reason)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(path) DO UPDATE SET
                basename=excluded.basename,
                collection=excluded.collection,
                size_bytes=excluded.size_bytes,
                file_hash=excluded.file_hash,
                indexed_at=excluded.indexed_at,
                page_count=excluded.page_count,
                chunk_count=excluded.chunk_count,
                parent_count=excluded.parent_count,
                ocr_pages=excluded.ocr_pages,
                status=excluded.status,
                stage=excluded.stage,
                failure_reason=excluded.failure_reason
            """,
            (path, basename, collection, size_bytes, file_hash, _now(),
             page_count, chunk_count, parent_count, ocr_pages, status, stage, failure_reason),
        )


def delete_file_meta(path: str) -> None:
    with db_tx() as conn:
        conn.execute("DELETE FROM files WHERE path = ?", (path,))


def list_files_meta() -> list[dict[str, Any]]:
    with db_read() as conn:
        rows = conn.execute(
            """
            SELECT f.*, GROUP_CONCAT(ft.tag, ',') AS tags
            FROM files f
            LEFT JOIN file_tags ft ON ft.file_path = f.path
            GROUP BY f.path
            ORDER BY f.path COLLATE NOCASE
            """
        ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["tags"] = [t for t in (d.pop("tags") or "").split(",") if t]
        out.append(d)
    return out


def list_collections() -> list[dict[str, Any]]:
    with db_read() as conn:
        rows = conn.execute(
            """
            SELECT collection AS name, COUNT(*) AS file_count
            FROM files
            WHERE collection != ''
            GROUP BY collection
            ORDER BY collection COLLATE NOCASE
            """
        ).fetchall()
    return [dict(r) for r in rows]


def set_file_tags(path: str, tags: list[str]) -> list[str]:
    clean = sorted({t.strip().lower() for t in tags if t.strip()})
    with db_tx() as conn:
        conn.execute("DELETE FROM file_tags WHERE file_path = ?", (path,))
        for tag in clean:
            conn.execute("INSERT OR IGNORE INTO tags (name) VALUES (?)", (tag,))
            conn.execute(
                "INSERT OR REPLACE INTO file_tags (file_path, tag) VALUES (?, ?)",
                (path, tag),
            )
    return clean


def files_for_tags(tags: list[str]) -> list[str]:
    if not tags:
        return []
    placeholders = ",".join("?" * len(tags))
    with db_read() as conn:
        rows = conn.execute(
            f"""
            SELECT file_path FROM file_tags
            WHERE tag IN ({placeholders})
            GROUP BY file_path
            HAVING COUNT(DISTINCT tag) = ?
            """,
            [*tags, len(tags)],
        ).fetchall()
    return [r["file_path"] for r in rows]


def ensure_session(session_id: str, title: str = "") -> None:
    now = _now()
    with db_tx() as conn:
        conn.execute(
            """
            INSERT INTO chat_sessions (id, title, created_at, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET updated_at=excluded.updated_at
            """,
            (session_id, title, now, now),
        )


def add_message(
    session_id: str,
    role: str,
    content: str,
    *,
    sources: list | None = None,
    metadata: dict | None = None,
    debug: dict | None = None,
    session_label: str | None = None,
) -> int:
    ensure_session(session_id)
    with db_tx() as conn:
        if role == "user":
            row = conn.execute(
                "SELECT title FROM chat_sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
            if row and not (row["title"] or "").strip():
                from lumon.retrieval.query import session_display_title
                title = session_label or session_display_title(content)
                conn.execute(
                    "UPDATE chat_sessions SET title = ? WHERE id = ?",
                    (_truncate(title, 60), session_id),
                )
        cur = conn.execute(
            """
            INSERT INTO chat_messages
                (session_id, role, content, sources_json, metadata_json, debug_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                role,
                content,
                json.dumps(sources or []),
                json.dumps(metadata or {}),
                json.dumps(debug or {}),
                _now(),
            ),
        )
        conn.execute(
            "UPDATE chat_sessions SET updated_at = ? WHERE id = ?",
            (_now(), session_id),
        )
        return int(cur.lastrowid)


def get_session_messages(session_id: str) -> list[dict[str, Any]]:
    with db_read() as conn:
        rows = conn.execute(
            """
            SELECT role, content, sources_json, metadata_json, debug_json, created_at
            FROM chat_messages
            WHERE session_id = ?
            ORDER BY id
            """,
            (session_id,),
        ).fetchall()
    out = []
    for r in rows:
        out.append({
            "role": r["role"],
            "content": r["content"],
            "sources": json.loads(r["sources_json"] or "[]"),
            "metadata": json.loads(r["metadata_json"] or "{}"),
            "debug": json.loads(r["debug_json"] or "{}"),
            "created_at": r["created_at"],
        })
    return out


def store_chat_memory(
    session_id: str,
    question: str,
    answer_summary: str,
    embedding: list[float],
) -> None:
    with db_tx() as conn:
        conn.execute(
            """
            INSERT INTO chat_memory (session_id, question, answer_summary, embedding_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (session_id, question, answer_summary, json.dumps(embedding), _now()),
        )


def recall_chat_memory(
    *,
    exclude_session: str | None = None,
    limit: int = 500,
) -> list[dict[str, Any]]:
    with db_read() as conn:
        if exclude_session:
            rows = conn.execute(
                """
                SELECT session_id, question, answer_summary, embedding_json, created_at
                FROM chat_memory
                WHERE session_id != ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (exclude_session, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT session_id, question, answer_summary, embedding_json, created_at
                FROM chat_memory
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
    return [
        {
            "session_id": r["session_id"],
            "question": r["question"],
            "answer_summary": r["answer_summary"],
            "embedding": r["embedding_json"],
            "created_at": r["created_at"],
        }
        for r in rows
    ]


def delete_session(session_id: str) -> None:
    with db_tx() as conn:
        conn.execute("DELETE FROM chat_sessions WHERE id = ?", (session_id,))


def list_sessions(limit: int = 20) -> list[dict[str, Any]]:
    with db_read() as conn:
        rows = conn.execute(
            """
            SELECT s.id, s.title, s.created_at, s.updated_at,
                   (SELECT content FROM chat_messages m
                    WHERE m.session_id = s.id AND m.role = 'user'
                    ORDER BY m.id ASC LIMIT 1) AS first_user,
                   (SELECT content FROM chat_messages m
                    WHERE m.session_id = s.id
                    ORDER BY m.id DESC LIMIT 1) AS last_msg
            FROM chat_sessions s
            ORDER BY s.updated_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    out = []
    for r in rows:
        title = (r["title"] or "").strip() or _truncate(r["first_user"]) or "New chat"
        out.append({
            "session_id": r["id"],
            "title": title,
            "updated_at": r["updated_at"],
            "preview": _truncate(r["last_msg"] or r["first_user"], 80),
        })
    return out
