"""Application runtime state (set during FastAPI lifespan)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from lumon.ingest.sync import IndexWorker


from lumon.ingest.reindex_worker import ReindexWorker


@dataclass
class AppState:
    index: Any = None
    engine: Any = None
    observer: Any = None
    parents: dict = field(default_factory=dict)
    index_worker: IndexWorker = field(default_factory=IndexWorker)
    reindex_worker: ReindexWorker = field(default_factory=ReindexWorker)


state = AppState()

