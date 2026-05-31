"""Index orchestration — load, sync, and persist document indices."""
import os
import shutil

import structlog
from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage

from config.settings import settings
from lumon.ingest.chunking import documents_to_nodes, load_documents_from_paths
from lumon.ingest.orphans import record_orphan_warning
from lumon.ingest.sync import (
    all_files,
    get_file_hash,
    load_parents,
    load_tracked,
    rebuild_bm25,
    save_parents,
    save_tracked,
)

log = structlog.get_logger(__name__)

_models_initialized = False

# Patchable path aliases (tests override these on lumon.ingest.indexer).
FOLDER = settings.folder
PERSIST_DIR = settings.persist_dir
TRACKED_FILE = settings.tracked_file
PARENTS_FILE = settings.parents_file
BM25_INDEX_FILE = settings.bm25_index_file
BM25_CORPUS_FILE = settings.bm25_corpus_file
LOADER_VERSION = settings.loader_version


def refresh_exports() -> None:
    """Sync module-level path aliases from settings."""
    global FOLDER, PERSIST_DIR, TRACKED_FILE, PARENTS_FILE
    global BM25_INDEX_FILE, BM25_CORPUS_FILE, LOADER_VERSION
    FOLDER = settings.folder
    PERSIST_DIR = settings.persist_dir
    TRACKED_FILE = settings.tracked_file
    PARENTS_FILE = settings.parents_file
    BM25_INDEX_FILE = settings.bm25_index_file
    BM25_CORPUS_FILE = settings.bm25_corpus_file
    LOADER_VERSION = settings.loader_version


def init_models() -> None:
    """Configure LlamaIndex LLM and embedding models (call once at startup)."""
    global _models_initialized
    if _models_initialized:
        return

    from llama_index.core import Settings
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    from llama_index.llms.openai_like import OpenAILike

    llm_max = settings.llm_max_tokens
    Settings.llm = OpenAILike(
        model=settings.llm_model,
        api_base=settings.llm_base_url,
        api_key=settings.llm_api_key,
        is_chat_model=True,
        timeout=settings.llm_timeout,
        context_window=settings.llm_context_window,
        max_tokens=None if llm_max <= 0 else llm_max,
        temperature=settings.llm_temperature,
    )
    Settings.embed_model = HuggingFaceEmbedding(
        model_name=settings.embed_model_name,
        device=settings.embed_device,
        embed_batch_size=settings.embed_batch_size,
    )
    _models_initialized = True
    log.info("models_initialized", embed_device=settings.embed_device)


def _remove_parents_for_sources(parents: dict, sources: set[str]) -> dict:
    for pid in [p for p, d in parents.items() if d.get("source") in sources]:
        del parents[pid]
    return parents


def _sources_from_paths(paths: list[str]) -> set[str]:
    return {os.path.basename(p) for p in paths}


def _build_index_from_files(files: list[str]):
    os.makedirs(FOLDER, exist_ok=True)
    if not files:
        index = VectorStoreIndex([])
        parents = {}
    else:
        documents = load_documents_from_paths(files)
        children, parents = documents_to_nodes(documents)
        index = VectorStoreIndex(nodes=children) if children else VectorStoreIndex([])
    save_parents(parents)
    rebuild_bm25(index)
    return index


def _persist_index(index) -> None:
    os.makedirs(PERSIST_DIR, exist_ok=True)
    index.storage_context.persist(persist_dir=PERSIST_DIR)


def _ensure_auxiliary(index) -> None:
    if not os.path.exists(PARENTS_FILE) or not os.path.exists(BM25_INDEX_FILE):
        rebuild_bm25(index)


def load_or_create_index():
    tracked = load_tracked()
    if tracked.get("_loader_v") != LOADER_VERSION:
        if os.path.isdir(PERSIST_DIR):
            log.info("indexer_version_changed", action="clear_storage")
            shutil.rmtree(PERSIST_DIR)
        save_tracked({})
        tracked = {}

    if os.path.exists(PERSIST_DIR) and os.listdir(PERSIST_DIR):
        log.info("index_load_existing")
        storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
        index = load_index_from_storage(storage_context)
        _ensure_auxiliary(index)
        return index

    log.info("index_build_scratch")
    files = all_files()
    index = _build_index_from_files(files)
    _persist_index(index)
    save_tracked({f: get_file_hash(f) for f in files})
    return index


def sync_new_files(index):
    tracked = load_tracked()
    new_files = [
        f for f in all_files()
        if f not in tracked or tracked[f] != get_file_hash(f)
    ]

    if new_files:
        log.info("index_sync_start", file_count=len(new_files))
        parents = load_parents()
        changed_sources = _sources_from_paths(new_files)

        for fpath in new_files:
            try:
                index.delete_ref_doc(fpath, delete_from_docstore=True)
            except Exception as exc:
                log.warning("delete_ref_doc_failed", doc_id=fpath, error=str(exc))
                record_orphan_warning(fpath)
            tracked[fpath] = get_file_hash(fpath)

        parents = _remove_parents_for_sources(parents, changed_sources)
        docs = load_documents_from_paths(new_files)
        children, new_parents = documents_to_nodes(docs)
        parents.update(new_parents)

        for node in children:
            index.insert(node)

        save_parents(parents)
        _persist_index(index)
        rebuild_bm25(index)
        save_tracked(tracked)
        log.info("index_sync_done")
    else:
        log.info("index_up_to_date")

    return index
