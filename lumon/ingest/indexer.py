"""Index orchestration — load, sync, and persist document indices."""
import os
import shutil

import structlog
from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage

from config.settings import settings
from lumon.ingest.chunking import documents_to_nodes, indexing_stats, load_documents_from_paths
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
from lumon.db.metadata import delete_file_meta, reset_db, upsert_file
from lumon.ingest.status import clear_file_status, set_file_status

log = structlog.get_logger(__name__)

_models_initialized = False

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


def reload_models() -> None:
    """Re-initialize LLM and embedding models after settings change."""
    global _models_initialized
    _models_initialized = False
    init_models()


def _clear_storage() -> None:
    """Wipe vector index files. SQLite lives outside storage/ — reset handle if needed."""
    reset_db()
    if os.path.isdir(PERSIST_DIR):
        shutil.rmtree(PERSIST_DIR)


def rebuild_index_from_scratch(progress_cb=None):
    """Clear persisted index and rebuild from all files in my_folder/."""
    os.makedirs(FOLDER, exist_ok=True)
    _clear_storage()
    save_tracked({})
    files = all_files()
    total = len(files)

    if progress_cb:
        progress_cb(0, max(total, 1), "preparing")

    if not files:
        index = VectorStoreIndex([])
        parents: dict = {}
    else:
        index = VectorStoreIndex([])
        parents = {}
        all_documents = []
        all_children = []

        for i, fpath in enumerate(files):
            rel = os.path.relpath(fpath, FOLDER).replace("\\", "/")
            if progress_cb:
                progress_cb(i, total, rel)
            documents = load_documents_from_paths([fpath])
            children, new_parents = documents_to_nodes(documents)
            parents.update(new_parents)
            all_documents.extend(documents)
            all_children.extend(children)
            for node in children:
                index.insert(node)

        if progress_cb:
            progress_cb(total, total, "building index")
        if all_documents:
            _record_files_metadata(all_documents, all_children, parents)

    save_parents(parents)
    rebuild_bm25(index)
    _persist_index(index)
    save_tracked({f: get_file_hash(f) for f in files})
    if progress_cb:
        progress_cb(total, total, "done")
    return index


def _remove_parents_for_sources(parents: dict, sources: set[str]) -> dict:
    for pid in [p for p, d in parents.items() if d.get("source") in sources]:
        del parents[pid]
    return parents


def _sources_from_paths(paths: list[str]) -> set[str]:
    return {os.path.basename(p) for p in paths}


def _record_files_metadata(documents, children, parents) -> None:
    by_rel: dict[str, list] = {}
    for doc in documents:
        rel = doc.metadata.get("rel_path") or os.path.basename(doc.metadata.get("file_path", "unknown"))
        by_rel.setdefault(rel, []).append(doc)

    for rel, docs in by_rel.items():
        rel_children = [c for c in children if (c.metadata or {}).get("rel_path") == rel]
        rel_parents = {k: v for k, v in parents.items() if v.get("rel_path") == rel or v.get("source") == os.path.basename(rel)}
        stats = indexing_stats(docs, rel_children, rel_parents)
        fpath = docs[0].metadata.get("file_path") or os.path.join(FOLDER, rel)
        upsert_file(
            rel,
            basename=os.path.basename(rel),
            collection=stats.get("collection", ""),
            size_bytes=os.path.getsize(fpath) if os.path.isfile(fpath) else 0,
            file_hash=get_file_hash(fpath) if os.path.isfile(fpath) else "",
            page_count=stats["page_count"],
            chunk_count=stats["chunk_count"],
            parent_count=stats["parent_count"],
            ocr_pages=stats["ocr_pages"],
            status="indexed",
        )


def _build_index_from_files(files: list[str]):
    os.makedirs(FOLDER, exist_ok=True)
    if not files:
        index = VectorStoreIndex([])
        parents = {}
        children = []
        documents = []
    else:
        documents = load_documents_from_paths(files)
        children, parents = documents_to_nodes(documents)
        index = VectorStoreIndex(nodes=children) if children else VectorStoreIndex([])
    save_parents(parents)
    rebuild_bm25(index)
    if documents:
        _record_files_metadata(documents, children, parents)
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
        log.info("indexer_version_changed", action="clear_storage")
        _clear_storage()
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


def _sync_one_file(index, fpath: str, parents: dict) -> tuple[list, list, dict]:
    """Index a single file with pipeline stage reporting."""
    rel = os.path.relpath(fpath, FOLDER).replace("\\", "/")
    basename = os.path.basename(rel)
    set_file_status(rel, status="processing", stage="parsing")
    upsert_file(rel, basename=basename, status="processing", stage="parsing")

    try:
        index.delete_ref_doc(fpath, delete_from_docstore=True)
    except Exception as exc:
        log.warning("delete_ref_doc_failed", doc_id=fpath, error=str(exc))
        record_orphan_warning(fpath)

    parents = _remove_parents_for_sources(parents, {basename})

    set_file_status(rel, status="processing", stage="chunking")
    upsert_file(rel, basename=basename, status="processing", stage="chunking")
    docs = load_documents_from_paths([fpath])
    children, new_parents = documents_to_nodes(docs)
    parents.update(new_parents)

    set_file_status(rel, status="processing", stage="embedding")
    upsert_file(rel, basename=basename, status="processing", stage="embedding")
    for node in children:
        index.insert(node)

    set_file_status(rel, status="processing", stage="writing")
    upsert_file(rel, basename=basename, status="processing", stage="writing")
    save_parents(parents)
    _record_files_metadata(docs, children, parents)
    clear_file_status(rel)
    return docs, children, parents


def sync_new_files(index):
    tracked = load_tracked()
    current = set(all_files())
    tracked_paths = {k for k in tracked if k != "_loader_v"}

    removed = tracked_paths - current
    if removed:
        log.info("index_sync_removed", file_count=len(removed))
        parents = load_parents()
        removed_sources = _sources_from_paths(list(removed))
        for fpath in removed:
            try:
                index.delete_ref_doc(fpath, delete_from_docstore=True)
            except Exception as exc:
                log.warning("delete_ref_doc_failed", doc_id=fpath, error=str(exc))
                record_orphan_warning(fpath)
            tracked.pop(fpath, None)
            rel = os.path.relpath(fpath, FOLDER).replace("\\", "/")
            delete_file_meta(rel)
        parents = _remove_parents_for_sources(parents, removed_sources)
        save_parents(parents)

    new_files = [
        f for f in current
        if f not in tracked or tracked[f] != get_file_hash(f)
    ]

    if new_files:
        log.info("index_sync_start", file_count=len(new_files))
        parents = load_parents()
        failed: list[str] = []

        for fpath in new_files:
            rel = os.path.relpath(fpath, FOLDER).replace("\\", "/")
            set_file_status(rel, status="queued")
            upsert_file(rel, basename=os.path.basename(rel), status="queued")

        for fpath in new_files:
            rel = os.path.relpath(fpath, FOLDER).replace("\\", "/")
            try:
                _sync_one_file(index, fpath, parents)
                tracked[fpath] = get_file_hash(fpath)
            except Exception as exc:
                reason = str(exc)[:200] or "Indexing failed"
                log.exception("index_file_failed", path=fpath, error=reason)
                set_file_status(rel, status="failed", reason=reason)
                upsert_file(
                    rel,
                    basename=os.path.basename(rel),
                    status="failed",
                    failure_reason=reason,
                )
                failed.append(rel)

        save_parents(parents)
        _persist_index(index)
        rebuild_bm25(index)
        save_tracked(tracked)
        log.info("index_sync_done", failed=len(failed))
    elif removed:
        _persist_index(index)
        rebuild_bm25(index)
        save_tracked(tracked)
        log.info("index_sync_done", action="removed_only")
    else:
        log.info("index_up_to_date")

    return index
    