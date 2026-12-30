"""Public API and retrieval contracts."""
from __future__ import annotations

import hashlib
from typing import Any

from pydantic import BaseModel, Field


def text_id(text: str) -> str:
    return hashlib.md5((text or "").strip().encode()).hexdigest()


class Hit(BaseModel):
    id: str
    text: str
    score: float = 0.0
    parent_id: str | None = None
    source: str | None = None
    metadata: dict = Field(default_factory=dict)

  # ── Pipeline interop (retriever / dedup use dict-shaped payloads) ──

    def to_pipeline_dict(self) -> dict[str, Any]:
        return {
            "key": self.id,
            "id": self.id,
            "text": self.text,
            "score": self.score,
            "parent_id": self.parent_id,
            "source": self.source,
            "page": self.metadata.get("page"),
            **self.metadata,
        }

    @classmethod
    def from_pipeline_dict(cls, data: dict[str, Any]) -> Hit:
        reserved = {"key", "id", "text", "score", "parent_id", "source", "page", "metadata"}
        meta = dict(data.get("metadata") or {})
        for key, value in data.items():
            if key not in reserved:
                meta[key] = value
        if "page" in data and data["page"] is not None:
            meta["page"] = data["page"]
        return cls(
            id=data.get("id") or data.get("key") or text_id(data.get("text", "")),
            text=data["text"],
            score=float(data.get("score", 0.0)),
            parent_id=data.get("parent_id"),
            source=data.get("source"),
            metadata=meta,
        )

    def with_updates(self, **kwargs: Any) -> Hit:
        data = self.model_dump()
        meta = dict(data.pop("metadata", {}))
        for key, value in kwargs.items():
            if key in ("id", "text", "score", "parent_id", "source"):
                data[key] = value
            else:
                meta[key] = value
        data["metadata"] = meta
        return Hit(**data)


class Source(BaseModel):
    file: str
    rel_path: str | None = None
    page: int | None = None
    parent_id: str | None = None
    chunk_index: int | None = None
    chunk_id: str | None = None


class DebugHit(BaseModel):
    id: str
    source: str | None = None
    rel_path: str | None = None
    page: int | None = None
    score: float = 0.0
    rrf_score: float | None = None
    from_vector: bool = False
    from_bm25: bool = False
    text_preview: str = ""


class QueryDebug(BaseModel):
    original: str = ""
    expanded: str = ""
    spell_corrected: str = ""
    rewritten: str = ""
    search_query: str = ""
    spell_changes: list[str] = Field(default_factory=list)
    retried: bool = False
    did_you_mean: list[str] = Field(default_factory=list)
    empty_hints: list[str] = Field(default_factory=list)
    empty_reasons: list[str] = Field(default_factory=list)
    scope_fallback: bool = False
    multi_queries: list[str] = Field(default_factory=list)
    agent_steps: list[str] = Field(default_factory=list)
    tool_steps: list[str] = Field(default_factory=list)
    topic_shift: bool = False


class RetrievalDebug(BaseModel):
    hits: list[DebugHit] = Field(default_factory=list)
    reranked_n: int = 0
    rerank_input_n: int = 0
    parent_dedup_dropped: int = 0
    retrieve_ms: float = 0.0
    rerank_ms: float = 0.0
    query: QueryDebug | None = None
    empty_reasons: list[str] = Field(default_factory=list)
    empty_hints: list[str] = Field(default_factory=list)
    did_you_mean: list[str] = Field(default_factory=list)


class AskResponse(BaseModel):
    answer: str
    sources: list[Source] = Field(default_factory=list)
    hits_n: int = 0
    retrieve_ms: float = 0.0
    rerank_ms: float = 0.0
    llm_ms: float = 0.0
    llm_error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    debug: RetrievalDebug | None = None
    session_id: str | None = None
