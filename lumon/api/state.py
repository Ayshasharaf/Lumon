"""Application runtime state (set during FastAPI lifespan)."""

from __future__ import annotations



from dataclasses import dataclass, field

from typing import Any



from lumon.ingest.sync import IndexWorker





@dataclass

class AppState: #container
    #creates a global object

    index: Any = None #knowledge index (BM25 + vector store)

    engine: Any = None #AI chat engine (retriever + LLM)

    observer: Any = None #filesystem observer to watch for new files in the docs folder

    index_worker: IndexWorker = field(default_factory=IndexWorker) #background worker that handles index syncing and BM25 reloading when documents change. Initialized with default constructor.

#Create IndexWorker automatically when AppState is created
#state.index_worker already exists immediately.


state = AppState()

