"""Application runtime state (set during FastAPI lifespan)."""

from __future__ import annotations



from dataclasses import dataclass, field

from typing import Any



from lumon.ingest.sync import IndexWorker





@dataclass

class AppState:

    index: Any = None

    engine: Any = None

    observer: Any = None

    index_worker: IndexWorker = field(default_factory=IndexWorker)





state = AppState()

