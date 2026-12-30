"""File tracking, parent store, BM25 maintenance, background sync, and folder watcher."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import pickle
import threading
import time
from datetime import datetime, timezone
from typing import Callable

import structlog
from llama_index.core.schema import TextNode
from rank_bm25 import BM25Okapi
from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

from config.settings import settings

log = structlog.get_logger(__name__)

_SYNC_ALL = "__sync_all__"
_index_lock = threading.Lock()


def _paths():
    """Lazy import so tests can patch lumon.ingest.indexer path aliases."""
    from lumon.ingest.indexer import (
        BM25_CORPUS_FILE,
        BM25_INDEX_FILE,
        FOLDER,
        PARENTS_FILE,
        PERSIST_DIR,
        TRACKED_FILE,
    )
    return FOLDER, PERSIST_DIR, TRACKED_FILE, PARENTS_FILE, BM25_INDEX_FILE, BM25_CORPUS_FILE


def get_file_hash(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def load_tracked() -> dict:
    _, _, tracked_file, _, _, _ = _paths()
    if os.path.exists(tracked_file):
        with open(tracked_file, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_tracked(tracked: dict) -> None:
    _, _, tracked_file, _, _, _ = _paths()
    out = {k: v for k, v in tracked.items() if k != "_loader_v"}
    out["_loader_v"] = settings.loader_version
    with open(tracked_file, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)


def all_files() -> list[str]:
    folder, _, _, _, _, _ = _paths()
    result: list[str] = []
    for root, _, files in os.walk(folder):
        for fname in files:
            if not fname.startswith("."):
                result.append(os.path.join(root, fname))
    return result


def load_parents() -> dict:
    _, _, _, parents_file, _, _ = _paths()
    if os.path.exists(parents_file):
        with open(parents_file, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_parents(parents: dict) -> None:
    _, persist_dir, _, parents_file, _, _ = _paths()
    os.makedirs(persist_dir, exist_ok=True)
    with open(parents_file, "w", encoding="utf-8") as f:
        json.dump(parents, f, ensure_ascii=False)


def _iter_child_nodes(index):
    for node in index.docstore.docs.values():
        if isinstance(node, TextNode) and node.metadata.get("parent_id"):
            yield node


def rebuild_bm25(index) -> None:
    from lumon.retrieval.hybrid import tokenize

    _, persist_dir, _, _, bm25_index_file, bm25_corpus_file = _paths()
    corpus: list[str] = []
    for node in _iter_child_nodes(index):
        text = (node.get_content(metadata_mode="none") or "").strip()
        if text:
            corpus.append(text)

    os.makedirs(persist_dir, exist_ok=True)
    bm25 = BM25Okapi([tokenize(doc) for doc in corpus]) if corpus else None
    with open(bm25_index_file, "wb") as f:
        pickle.dump(bm25, f)
    with open(bm25_corpus_file, "wb") as f:
        pickle.dump(corpus, f)

    from lumon.retrieval.spellcheck import invalidate_vocab_cache
    invalidate_vocab_cache()


class IndexWorker:
    """Background indexing queue — sync runs off request / watcher threads."""

    def __init__(self) -> None:
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._task: asyncio.Task | None = None
        self._processing = False
        self.last_sync_at: datetime | None = None
        self._get_index: Callable[[], object] | None = None
        self._reload_bm25: Callable[[], None] | None = None
        self._sync_fn: Callable[[object], object] | None = None

    @property
    def is_indexing(self) -> bool:
        return self._processing or (not self._queue.empty())

    def configure(
        self,
        *,
        get_index: Callable[[], object],
        sync_fn: Callable[[object], object],
        reload_bm25: Callable[[], None],
    ) -> None:
        self._get_index = get_index
        self._sync_fn = sync_fn
        self._reload_bm25 = reload_bm25

    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._task = asyncio.create_task(self._drain_loop(), name="index-worker")

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    def enqueue_path(self, path: str) -> None:
        """Thread-safe: call from watcher thread or async upload handler."""
        self._submit(path)

    def enqueue_sync_all(self) -> None:
        """Schedule a full folder sync (non-blocking)."""
        self._submit(_SYNC_ALL)

    def _submit(self, item: str) -> None:
        if self._loop is None:
            raise RuntimeError("IndexWorker not started")
        self._loop.call_soon_threadsafe(self._queue.put_nowait, item)

    async def _drain_loop(self) -> None:
        while True:
            first = await self._queue.get()
            batch = {first}
            while True:
                try:
                    batch.add(self._queue.get_nowait())
                except asyncio.QueueEmpty:
                    break
            await asyncio.to_thread(self._run_sync, batch)

    def _run_sync(self, batch: set[str]) -> None:
        if not self._get_index or not self._sync_fn:
            return
        paths = [p for p in batch if p != _SYNC_ALL]
        self._processing = True
        try:
            with _index_lock:
                index = self._get_index()
                log.info(
                    "index_sync_start",
                    trigger="background",
                    paths=paths or None,
                    batch_size=len(batch),
                )
                self._sync_fn(index)
                if self._reload_bm25:
                    self._reload_bm25()
                self.last_sync_at = datetime.now(timezone.utc)
            log.info(
                "index_sync_done",
                paths=paths or None,
                last_sync_at=self.last_sync_at.isoformat(),
            )
        except Exception:
            log.exception("index_sync_failed", paths=paths or None)
        finally:
            self._processing = False


class FolderHandler(FileSystemEventHandler):
    def __init__(self, enqueue_fn: Callable[[str], None], enqueue_all_fn: Callable[[], None] | None = None):
        self._enqueue = enqueue_fn
        self._enqueue_all = enqueue_all_fn
        self._last_event = 0

    def on_created(self, event):
        if not event.is_directory:
            self._handle(event.src_path, "created")

    def on_modified(self, event):
        if not event.is_directory:
            self._handle(event.src_path, "modified")

    def on_deleted(self, event):
        if not event.is_directory:
            log.info("watcher_event", event_type="deleted", path=event.src_path)
            if self._enqueue_all:
                self._enqueue_all()
            else:
                self._handle(event.src_path, "deleted")

    def _handle(self, path: str, event_type: str):
        now = time.time()
        if now - self._last_event < 2:
            return
        self._last_event = now
        log.info("watcher_event", event_type=event_type, path=path)
        self._enqueue(path)


def start_watcher(folder: str, enqueue_fn: Callable[[str], None], enqueue_all_fn: Callable[[], None] | None = None):
    handler = FolderHandler(enqueue_fn, enqueue_all_fn)
    observer = Observer()
    observer.schedule(handler, folder, recursive=True)
    observer.start()
    log.info("watcher_started", folder=folder)
    return observer
