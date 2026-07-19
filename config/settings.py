"""Central configuration — the only module that reads os.getenv()."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_PROJECT_ROOT / ".env")


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)).strip())
    except ValueError:
        return default


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)).strip())
    except ValueError:
        return default


@dataclass
class Settings:
    # Paths
    folder: str = "./my_folder"
    persist_dir: str = "./storage"
    db_file: str = "./lumon.db"
    tracked_file: str = field(default="")
    parents_file: str = field(default="")
    bm25_index_file: str = field(default="")
    bm25_corpus_file: str = field(default="")

    # Indexing
    loader_version: int = 5
    parent_chunk_size: int = 512
    parent_chunk_overlap: int = 64
    child_chunk_size: int = 128
    child_chunk_overlap: int = 16

    # Retrieval — tuned for recall + precision balance
    vector_top_k: int = 20
    bm25_top_n: int = 30
    rrf_k: int = 60
    rrf_max: int = 24
    rerank_input_cap: int = 15
    rerank_top_k: int = 6
    rerank_min_score: float = 0.15
    dedup_similarity_threshold: float = 0.85

    # OCR (local Tesseract — optional)
    ocr_enabled: bool = False
    ocr_lang: str = "eng"

    # Server
    host: str = "127.0.0.1"
    port: int = 8000

    # Models — local-first defaults (HuggingFace + OpenAI-compatible LLM)
    embed_model_name: str = "BAAI/bge-base-en-v1.5"
    reranker_model_name: str = "BAAI/bge-reranker-base"
    llm_model: str | None = None
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    llm_timeout: float = 600.0
    llm_call_timeout: float = 30.0
    llm_context_window: int = 8192
    llm_max_tokens: int = 512
    llm_temperature: float = 0.1
    embed_device: str = ""
    embed_batch_size: int = 0

    # Memory
    memory_token_limit: int = 400

    def __post_init__(self) -> None:
        self.refresh_paths()
        if not self.llm_model:
            self.llm_model = os.getenv("LLM_MODEL")
        if not self.llm_base_url:
            self.llm_base_url = os.getenv("LLM_BASE_URL")
        if not self.llm_api_key:
            self.llm_api_key = os.getenv("LLM_API_KEY")
        if not self.embed_device:
            self.embed_device = self._detect_embed_device()
        if self.embed_batch_size <= 0:
            self.embed_batch_size = self._default_embed_batch()
        self.llm_timeout = _float("LLM_TIMEOUT", self.llm_timeout)
        self.llm_call_timeout = _float("LLM_CALL_TIMEOUT", self.llm_call_timeout)
        self.llm_context_window = _int("LLM_CONTEXT_WINDOW", self.llm_context_window)
        self.llm_max_tokens = _int("LLM_MAX_TOKENS", self.llm_max_tokens)
        self.llm_temperature = _float("LLM_TEMPERATURE", self.llm_temperature)
        self.rerank_min_score = _float("RERANK_MIN_SCORE", self.rerank_min_score)
        self.memory_token_limit = max(200, _int("MEMORY_TOKEN_LIMIT", self.memory_token_limit))
        self.vector_top_k = max(5, _int("VECTOR_TOP_K", self.vector_top_k))
        self.bm25_top_n = max(5, _int("BM25_TOP_N", self.bm25_top_n))
        self.rerank_top_k = max(1, _int("RERANK_TOP_K", self.rerank_top_k))
        self.rerank_input_cap = max(3, _int("RERANK_INPUT_CAP", self.rerank_input_cap))
        self.ocr_enabled = os.getenv("OCR_ENABLED", str(self.ocr_enabled)).strip().lower() in ("1", "true", "yes")
        self.ocr_lang = os.getenv("OCR_LANG", self.ocr_lang)
        self.host = os.getenv("LUMON_HOST", self.host)
        self.port = max(1, _int("LUMON_PORT", self.port))
        explicit = os.getenv("EMBED_DEVICE", "").strip().lower()
        if explicit in ("cpu", "cuda", "mps"):
            self.embed_device = explicit
        self._apply_saved_overrides()

    def _apply_saved_overrides(self) -> None:
        from config.settings_store import SETTING_DEFS, load_saved

        saved = load_saved()
        for defn in SETTING_DEFS:
            if defn.key not in saved:
                continue
            val = saved[defn.key]
            if defn.key == "embed_device" and not val:
                continue
            if defn.key == "embed_batch_size" and int(val) <= 0:
                continue
            setattr(self, defn.key, val)

        for env_key, attr, as_int in (
            ("EMBED_MODEL", "embed_model_name", False),
            ("RERANKER_MODEL", "reranker_model_name", False),
            ("PARENT_CHUNK_SIZE", "parent_chunk_size", True),
            ("PARENT_CHUNK_OVERLAP", "parent_chunk_overlap", True),
            ("CHILD_CHUNK_SIZE", "child_chunk_size", True),
            ("CHILD_CHUNK_OVERLAP", "child_chunk_overlap", True),
        ):
            raw = os.getenv(env_key, "").strip()
            if not raw:
                continue
            setattr(self, attr, _int(env_key, getattr(self, attr)) if as_int else raw)

    def refresh_paths(self) -> None:
        self.tracked_file = os.getenv("TRACKED_FILE", "./tracked_files.json")
        self.db_file = os.getenv("LUMON_DB", self.db_file)
        self.parents_file = os.path.join(self.persist_dir, "parents.json")
        self.bm25_index_file = os.path.join(self.persist_dir, "bm25_index.pkl")
        self.bm25_corpus_file = os.path.join(self.persist_dir, "bm25_corpus.pkl")

    @staticmethod
    def _detect_embed_device() -> str:
        explicit = os.getenv("EMBED_DEVICE", "").strip().lower()
        if explicit in ("cpu", "cuda", "mps"):
            return explicit
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda"
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                return "mps"
        except ImportError:
            pass
        return "cpu"

    def _default_embed_batch(self) -> int:
        if self.embed_device == "cuda":
            return max(1, _int("EMBED_BATCH_SIZE", 64))
        if self.embed_device == "mps":
            return max(1, _int("EMBED_BATCH_SIZE", 32))
        return max(1, _int("EMBED_BATCH_SIZE", 12))


settings = Settings(
    folder=os.getenv("LUMON_FOLDER", "./my_folder"),
    persist_dir=os.getenv("LUMON_PERSIST_DIR", "./storage"),
)
