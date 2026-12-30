"""Persistent settings schema, load/save, and runtime apply."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
SETTINGS_FILE = _PROJECT_ROOT / "lumon_settings.json"


@dataclass(frozen=True)
class SettingDef:
    key: str
    label: str
    section: str
    field_type: str  # text | password | number | float | select
    default: Any
    hint: str = ""
    min_val: float | None = None
    max_val: float | None = None
    options: tuple[str, ...] = ()
    requires_reindex: bool = False
    requires_model_reload: bool = False


SETTING_DEFS: tuple[SettingDef, ...] = (
    # LLM
    SettingDef("llm_model", "Model", "llm", "text", None, "OpenAI-compatible model id"),
    SettingDef("llm_base_url", "Base URL", "llm", "text", None, "e.g. http://127.0.0.1:1234/v1"),
    SettingDef("llm_api_key", "API Key", "llm", "password", None, "Local servers often accept any value"),
    SettingDef("llm_temperature", "Temperature", "llm", "float", 0.1, min_val=0.0, max_val=2.0),
    SettingDef("llm_max_tokens", "Max tokens", "llm", "number", 2048, min_val=50, max_val=8192),
    SettingDef("llm_context_window", "Context window", "llm", "number", 8192, min_val=2048, max_val=128000),
    SettingDef("llm_call_timeout", "Call timeout (s)", "llm", "float", 30.0, min_val=5.0, max_val=600.0),
    # Embedding
    SettingDef(
        "embed_model_name", "Embedding model", "embedding", "select",
        "BAAI/bge-base-en-v1.5",
        options=(
            "BAAI/bge-base-en-v1.5",
            "BAAI/bge-small-en-v1.5",
            "sentence-transformers/all-MiniLM-L6-v2",
            "sentence-transformers/all-mpnet-base-v2",
        ),
        requires_reindex=True,
        requires_model_reload=True,
    ),
    SettingDef(
        "embed_device", "Device", "embedding", "select", "",
        options=("", "cpu", "cuda", "mps"),
        hint="Auto-detect when empty",
        requires_model_reload=True,
    ),
    SettingDef("embed_batch_size", "Batch size", "embedding", "number", 0, min_val=0, max_val=256,
               hint="0 = auto by device"),
    # Reranker
    SettingDef(
        "reranker_model_name", "Reranker model", "reranker", "select",
        "BAAI/bge-reranker-base",
        options=("BAAI/bge-reranker-base", "BAAI/bge-reranker-v2-m3", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
        requires_model_reload=True,
    ),
    # Chunking
    SettingDef("parent_chunk_size", "Parent chunk size", "chunking", "number", 512, min_val=128, max_val=2048,
               requires_reindex=True),
    SettingDef("parent_chunk_overlap", "Parent overlap", "chunking", "number", 64, min_val=0, max_val=256,
               requires_reindex=True),
    SettingDef("child_chunk_size", "Child chunk size", "chunking", "number", 128, min_val=64, max_val=512,
               requires_reindex=True),
    SettingDef("child_chunk_overlap", "Child overlap", "chunking", "number", 16, min_val=0, max_val=128,
               requires_reindex=True),
    # Retrieval
    SettingDef("vector_top_k", "Vector top-K", "retrieval", "number", 20, min_val=5, max_val=50),
    SettingDef("bm25_top_n", "BM25 top-N", "retrieval", "number", 30, min_val=5, max_val=50),
    SettingDef("rerank_top_k", "Rerank top-K", "retrieval", "number", 6, min_val=1, max_val=20),
    SettingDef("rerank_min_score", "Rerank min score", "retrieval", "float", 0.08, min_val=0.0, max_val=1.0),
    SettingDef("rerank_input_cap", "Rerank input cap", "retrieval", "number", 15, min_val=3, max_val=30),
    SettingDef("memory_token_limit", "Memory tokens", "retrieval", "number", 1200, min_val=200, max_val=4000),
    SettingDef("spellcheck_enabled", "Spell-check queries", "retrieval", "select", "true",
               options=("true", "false"), hint="Fix typos using indexed vocabulary"),
    SettingDef("query_rewrite_enabled", "LLM query rewrite", "retrieval", "select", "true",
               options=("true", "false"), hint="Rewrite questions for better search before retrieval"),
    SettingDef("reretrieval_enabled", "Re-search on weak results", "retrieval", "select", "true",
               options=("true", "false"), hint="Search again with LLM-reformulated query if first pass is weak"),
    SettingDef("llm_intent_router_enabled", "LLM intent router", "retrieval", "select", "true",
               options=("true", "false"), hint="Classify list/summarize/tasks/qa via LLM instead of keywords only"),
    SettingDef("scope_fallback_enabled", "Scope fallback", "retrieval", "select", "true",
               options=("true", "false"), hint="If scoped search finds nothing, search all documents"),
    SettingDef("multi_query_enabled", "Multi-query search", "retrieval", "select", "true",
               options=("true", "false"), hint="Run 2–3 LLM query variants and merge results"),
    SettingDef("llm_task_extraction_enabled", "LLM task extraction", "retrieval", "select", "false",
               options=("true", "false"), hint="Use LLM for action items (slower, more accurate than regex)"),
    SettingDef("agentic_retrieval_enabled", "Agentic search loop", "retrieval", "select", "true",
               options=("true", "false"), hint="LLM evaluates results and searches again if needed (Cursor-style)"),
    SettingDef("agentic_tools_enabled", "Agentic tools (compare / multi-step)", "retrieval", "select", "true",
               options=("true", "false"), hint="For compare/compound questions: list files, search per file, extract tasks, then answer"),
    SettingDef("agentic_max_steps", "Agentic max steps", "retrieval", "number", 3, min_val=1, max_val=5),
    SettingDef("cross_session_memory_enabled", "Cross-session memory", "retrieval", "select", "true",
               options=("true", "false"), hint="Recall relevant past chats from other sessions"),
    SettingDef("cross_session_min_score", "Memory min similarity", "retrieval", "float", 0.55,
               min_val=0.3, max_val=0.95),
    SettingDef("ocr_enabled", "OCR scanned PDFs", "ocr", "select", "false",
               options=("false", "true"), hint="Requires Tesseract installed locally", requires_reindex=True),
    SettingDef("ocr_lang", "OCR language", "ocr", "text", "eng"),
)

SECTION_LABELS = {
    "llm": "Language model",
    "embedding": "Embeddings",
    "reranker": "Reranker",
    "chunking": "Chunking",
    "retrieval": "Retrieval tuning",
    "ocr": "OCR (local)",
}

LOCAL_RECOMMENDATIONS = {
    "summary": "All models run locally — documents never leave your machine.",
    "llm": {
        "provider": "LM Studio or Ollama",
        "models": [
            "llama-3.1-8b-instruct",
            "qwen2.5-7b-instruct",
            "mistral-7b-instruct-v0.3",
        ],
        "base_url": "http://127.0.0.1:1234/v1",
        "notes": "Use any OpenAI-compatible local server. 7B–8B models balance speed and quality.",
    },
    "embedding": {
        "recommended": "BAAI/bge-base-en-v1.5",
        "alternatives": ["BAAI/bge-small-en-v1.5 (faster, less accurate)"],
        "notes": "Downloaded once from HuggingFace, runs on your CPU/GPU.",
    },
    "reranker": {
        "recommended": "BAAI/bge-reranker-base",
        "notes": "Biggest quality boost after hybrid search. Fully local.",
    },
    "retrieval_defaults": {
        "vector_top_k": 20,
        "bm25_top_n": 30,
        "rerank_top_k": 6,
        "rerank_min_score": 0.15,
        "rerank_input_cap": 15,
        "parent_chunk_size": 512,
        "parent_chunk_overlap": 64,
        "child_chunk_size": 128,
        "child_chunk_overlap": 16,
        "memory_token_limit": 1200,
        "spellcheck_enabled": "true",
        "query_rewrite_enabled": "true",
        "reretrieval_enabled": "true",
        "llm_intent_router_enabled": "true",
        "scope_fallback_enabled": "true",
        "multi_query_enabled": "true",
        "llm_task_extraction_enabled": "false",
        "agentic_retrieval_enabled": "true",
        "agentic_tools_enabled": "true",
        "agentic_max_steps": 3,
        "cross_session_memory_enabled": "true",
        "cross_session_min_score": 0.55,
    },
}

_DEF_BY_KEY = {d.key: d for d in SETTING_DEFS}


def load_saved() -> dict[str, Any]:
    if not SETTINGS_FILE.exists():
        return {}
    try:
        with open(SETTINGS_FILE, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def save_settings(values: dict[str, Any]) -> None:
    with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
        json.dump(values, f, indent=2, sort_keys=True)


def get_llm_model_history() -> list[str]:
    saved = load_saved()
    raw = saved.get("_llm_model_history", [])
    if not isinstance(raw, list):
        return []
    return [str(x) for x in raw if x][:20]


def append_llm_model_history(model_id: str) -> None:
    mid = (model_id or "").strip()
    if not mid:
        return
    saved = load_saved()
    history = [h for h in get_llm_model_history() if h != mid]
    history.insert(0, mid)
    saved["_llm_model_history"] = history[:20]
    save_settings(saved)


def _coerce(defn: SettingDef, raw: Any) -> Any:
    if defn.field_type == "float":
        return float(raw)
    if defn.field_type == "number":
        return int(raw)
    if defn.field_type == "select" and defn.key == "embed_device":
        return str(raw).strip().lower()
    return str(raw).strip() if raw is not None else defn.default


def validate_updates(updates: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Return coerced updates and validation errors."""
    coerced: dict[str, Any] = {}
    errors: list[str] = []

    for key, raw in updates.items():
        defn = _DEF_BY_KEY.get(key)
        if not defn:
            errors.append(f"Unknown setting: {key}")
            continue
        if defn.field_type == "password" and raw in ("", "••••••••"):
            continue
        try:
            val = _coerce(defn, raw)
        except (TypeError, ValueError):
            errors.append(f"{defn.label}: invalid value")
            continue

        if defn.field_type in ("number", "float") and defn.min_val is not None:
            if val < defn.min_val or (defn.max_val is not None and val > defn.max_val):
                errors.append(f"{defn.label}: must be between {defn.min_val} and {defn.max_val}")
                continue

        if defn.field_type == "select" and defn.options and defn.key not in ("embed_device", "ocr_enabled"):
            if val not in defn.options:
                errors.append(f"{defn.label}: must be one of {', '.join(defn.options)}")
                continue

        if defn.key == "embed_device" and val and val not in ("cpu", "cuda", "mps"):
            errors.append(f"{defn.label}: must be cpu, cuda, mps, or empty")
            continue

        if defn.key == "ocr_enabled":
            coerced[key] = str(raw).lower() in ("true", "1", "yes")
            continue

        if defn.key in ("spellcheck_enabled", "query_rewrite_enabled", "reretrieval_enabled",
                        "llm_intent_router_enabled", "scope_fallback_enabled", "multi_query_enabled",
                        "llm_task_extraction_enabled", "agentic_retrieval_enabled",
                        "agentic_tools_enabled", "cross_session_memory_enabled"):
            coerced[key] = str(raw).lower() in ("true", "1", "yes")
            continue

        coerced[key] = val

    return coerced, errors


def public_view(settings_obj: Any) -> dict:
    """Build API payload: schema + current values."""
    saved = load_saved()
    sections: dict[str, list[dict]] = {k: [] for k in SECTION_LABELS}

    for defn in SETTING_DEFS:
        current = getattr(settings_obj, defn.key, None)
        if defn.key == "llm_api_key" and current:
            display = "••••••••"
        elif defn.key == "ocr_enabled":
            display = "true" if current else "false"
        elif defn.key in ("spellcheck_enabled", "query_rewrite_enabled", "reretrieval_enabled",
                          "llm_intent_router_enabled", "scope_fallback_enabled", "multi_query_enabled",
                          "llm_task_extraction_enabled", "agentic_retrieval_enabled",
                          "agentic_tools_enabled", "cross_session_memory_enabled"):
            display = "true" if current else "false"
        else:
            display = current if current is not None else defn.default

        sections[defn.section].append({
            "key": defn.key,
            "label": defn.label,
            "type": defn.field_type,
            "value": display,
            "hint": defn.hint,
            "options": list(defn.options) if defn.options else None,
            "min": defn.min_val,
            "max": defn.max_val,
            "requires_reindex": defn.requires_reindex,
            "requires_model_reload": defn.requires_model_reload,
        })

    return {
        "sections": [
            {"id": sid, "label": SECTION_LABELS[sid], "fields": sections[sid]}
            for sid in SECTION_LABELS
        ],
        "saved_at": saved.get("_saved_at"),
        "settings_file": str(SETTINGS_FILE.name),
        "recommendations": LOCAL_RECOMMENDATIONS,
        "llm_model_history": get_llm_model_history(),
    }


def apply_to_settings(settings_obj: Any, coerced: dict[str, Any]) -> dict[str, bool]:
    """Apply coerced updates to runtime settings. Returns flags."""
    flags = {"requires_reindex": False, "requires_model_reload": False}

    for key, val in coerced.items():
        defn = _DEF_BY_KEY[key]
        if defn.key == "embed_device" and not val:
            val = settings_obj._detect_embed_device()
        if defn.key == "embed_batch_size" and int(val) <= 0:
            setattr(settings_obj, "embed_device", getattr(settings_obj, "embed_device", "cpu"))
            val = settings_obj._default_embed_batch()

        old = getattr(settings_obj, key, None)
        setattr(settings_obj, key, val)

        if old != val:
            if defn.requires_reindex:
                flags["requires_reindex"] = True
            if defn.requires_model_reload:
                flags["requires_model_reload"] = True

    # Persist all known keys
    persisted = {d.key: getattr(settings_obj, d.key, None) for d in SETTING_DEFS}
    from datetime import datetime, timezone
    persisted["_saved_at"] = datetime.now(timezone.utc).isoformat()
    save_settings(persisted)
    return flags
