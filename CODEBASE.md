# Understanding the Lumon Codebase

A file-by-file guide to how the project is organized, how control flows through it, and why each piece exists. For RAG design patterns see [ARCHITECTURE.md](ARCHITECTURE.md). For setup and commands see [README.md](README.md).

---

## Mental model

The app does three things:

1. **Index** — turn files in `my_folder/` into searchable chunks (vector + BM25).
2. **Retrieve** — find the best passages for a question.
3. **Answer** — send those passages to a local LLM (or format structured extractions).

Everything lives in **`lumon/`**. Configuration is in **`config/settings.py`**. The browser UI is a single page: **`ui/index.html`**.

```mermaid
flowchart LR
    subgraph ingest
        A[my_folder/] --> B[chunking]
        B --> C[VectorStoreIndex]
        B --> D[BM25 + parents.json]
    end
    subgraph query
        Q[Question] --> R[router]
        R --> H[hybrid retrieve]
        H --> P[prompt + LLM]
        P --> A2[Answer + sources]
    end
    C --> H
    D --> H
```

---

## Entry point

| File | Role |
|------|------|
| `main.py` | Parses `web` mode, starts Uvicorn on `lumon.api.app:app` at port 8000. |
| `lumon/api/app.py` | FastAPI factory: logging, lifespan (models + index + watcher), routes, serves `ui/`. |

### Startup sequence (`lumon/api/app.py` → `lifespan`)

```
1. configure_logging()          → JSON logs to stdout
2. init_models()                → HuggingFace embedder + OpenAILike LLM (from .env)
3. load_or_create_index()       → load storage/ or build from my_folder/
4. build_chat_engine()          → ConversationMemory + HybridRetriever (singletons)
5. IndexWorker.start()          → async queue for background sync
6. enqueue_sync_all()           → first full sync
7. start_watcher(my_folder/)    → watchdog → enqueue_path on file changes
```

**Why:** Models and index are heavy; load once at startup. File changes must not block HTTP — worker runs sync on a thread pool.

---

## Configuration

| File | Role |
|------|------|
| `config/settings.py` | **Only** module that reads environment variables. Paths, chunk sizes, retrieval limits, model names, timeouts. |
| `.env` | User overrides (`LLM_MODEL`, `LLM_BASE_URL`, `LLM_CALL_TIMEOUT`, etc.). Loaded from project root. |

Important defaults:

- Documents: `./my_folder`
- Index persist: `./storage`
- Parent chunks: 512 tokens · Child chunks: 128 tokens
- LLM wait cap: `llm_call_timeout` (30s default) — separate from HTTP client timeout

---

## Package map

```
lumon/
├── api/           HTTP layer
├── chat/          Intent, memory, ask orchestration
├── ingest/        Load files, chunk, index, sync, watch
├── retrieval/     Hybrid search + rerank
├── pipeline/      Prompt building, LLM, enrichment
├── models/        Shared Pydantic types
└── observability/ Structlog setup
```

---

## `lumon/api/` — HTTP layer

| File | What it does |
|------|----------------|
| `app.py` | Creates FastAPI app, CORS, request-ID middleware, mounts `/ui`, registers routers, defines lifespan. |
| `state.py` | Global `AppState`: `index`, `engine`, `observer`, `index_worker`. Set during lifespan. |
| `routes/health.py` | `GET /health` — `ready` / `indexing` / `degraded`, doc count, `last_sync_at`, orphan warnings. Returns 503 unless `ready`. |
| `routes/files.py` | `GET /files` (list), `POST /upload` (save to folder + queue index). |
| `routes/ask.py` | `POST /ask` — calls `engine.ask()`, returns `AskResponse`. `?enrich=true` forces entity/task extraction. |

**Data flow for a question:**

```
ui/index.html  →  POST /ask  →  routes/ask.py  →  chat/engine.ask()
                                              →  AskResponse JSON
```

---

## `lumon/chat/` — Conversation logic

### `router.py` — Intent (no ML, keyword rules)

- **`classify(question)`** → `Intent` enum: `LIST_FILES`, `QA`, `SUMMARIZE`, `LOCATE_DOC`, `TASKS`, `ENTITIES`.
- **`route(question)`** → `RoutePlan`: `mode` (`LIST`, `QA`, `SUMMARIZE`, `STRUCTURED`) + optional `summary_topic` / `structured_kind`.

**Why:** Cheap routing avoids LLM calls for “list my files” or structured task/entity queries.

### `memory.py` — Follow-up context

- Tracks **`_last_topic`** from recent questions (content words, not filler).
- **`expand_query()`** — appends last topic to vague follow-ups (“what about deadlines?” → “what about deadlines project phoenix”).
- **`ChatMemoryBuffer`** — last N tokens of chat history passed to the LLM.

**Why:** Short follow-ups need topic carry-over; LLM gets multi-turn context without a separate rewrite model.

### `engine.py` — Main orchestrator

Central function: **`ask(engine, index, question, force_enrich=False)`**

```
route(question)
  ├─ LIST          → list files from disk (no retrieval)
  ├─ SUMMARIZE     → retrieve + LLM with summary prompt
  ├─ STRUCTURED    → retrieve + enrich + format_tasks/entities (no LLM)
  └─ QA / LOCATE   → expand_query → retrieve + enrich → build_prompt → generate_answer
```

Helper pipeline inside `_answer()`:

1. `_retrieve_and_enrich()` — `HybridRetriever.retrieve()` then optional `enrich_with_metadata()`
2. `load_parents()` — map `parent_id` → full passage text
3. `build_prompt()` — dedupe by parent, build context string + `Source` list
4. `generate_answer()` — LLM with intent-specific system prompt

**Singletons:** `_memory`, `_retriever` created in `build_chat_engine()`. `get_retriever()` used to reload BM25 after index sync.

---

## `lumon/ingest/` — Indexing

### `chunking.py` — Load + split

- **`load_documents_from_paths()`** — PDFs via `pypdf`, others via LlamaIndex `SimpleDirectoryReader`.
- **`documents_to_nodes()`** — **Parent–child split:**
  - Parent ~512 tokens → stored in `parents.json` (by UUID).
  - Children ~128 tokens → embedded into vector index; carry `parent_id`, `source`, `page` in metadata.

**Why:** Small chunks retrieve better; large parents give the LLM enough context.

### `indexer.py` — Index lifecycle

| Function | Purpose |
|----------|---------|
| `init_models()` | Sets `Settings.llm` and `Settings.embed_model` on LlamaIndex. |
| `load_or_create_index()` | Load `storage/` or build from scratch; clears storage if `loader_version` changed. |
| `sync_new_files(index)` | For changed/new files: delete old nodes, re-chunk, insert, persist, rebuild BM25. |

Module-level path constants (`FOLDER`, `PERSIST_DIR`, …) are patchable in tests.

### `sync.py` — Supporting storage + background jobs

| Piece | Purpose |
|-------|---------|
| `load_tracked` / `save_tracked` | MD5 hashes per file → skip unchanged files. |
| `load_parents` / `save_parents` | JSON map of parent passages. |
| `rebuild_bm25(index)` | Rebuild sparse index from all child node texts. |
| `all_files()` | Walk `my_folder/`. |
| **`IndexWorker`** | Async queue; batches paths; runs `sync_fn` on thread pool; updates `last_sync_at`. |
| **`start_watcher()`** | Watchdog on `my_folder/`; debounced 2s; calls `enqueue_path`. |

**Why:** Uploads and saves must feel instant; indexing runs in the background.

### `orphans.py`

In-memory deque of doc IDs where `delete_ref_doc` failed during sync. Surfaced in `/health` as `orphan_warnings`.

---

## `lumon/retrieval/` — Search

### `hybrid.py` — `HybridRetriever`

**`retrieve(index, query)`** pipeline:

```
1. _vector_hits()     — LlamaIndex similarity search (BGE embeddings)
2. _bm25_hits()       — BM25Okapi over pickled corpus (stemmed tokens)
3. _rrf_merge()       — Reciprocal Rank Fusion → single ranked list
4. _attach_metadata() — source, page, parent_id from docstore
5. _TextDeduplicator  — Jaccard dedup near-identical chunks
6. _dedupe_parents_for_rerank — max one hit per parent before rerank
7. _rerank()          — CrossEncoder (bge-reranker-base), sigmoid scores, min threshold
```

Returns `(hits, retrieve_ms, rerank_ms, reranked_n)`.

**Why each stage:** Vector = semantic; BM25 = keywords; RRF = combine without score calibration; reranker = precision on top candidates.

---

## `lumon/pipeline/` — Generation + enrichment

### `prompt.py`

| Function | Purpose |
|----------|---------|
| `dedupe_hits_by_parent()` | Keep best-scoring hit per `parent_id` before prompting. |
| `build_prompt(hits, parents)` | Expand to parent text blocks with `[file, p.N]` labels → `PromptBundle`. |
| `generate_answer()` | Build messages (system + memory + user context), call LLM with **timeout** (`llm_call_timeout`). |

Intent-specific system prompts in `_PROMPTS` dict (`QA`, `LOCATE_DOC`, `SUMMARIZE`).

### `enrich.py`

Heuristic extractors (no LLM):

- **Entities** — people, projects, dates, topics (regex + frequency).
- **Tasks** — bullet lines, action keywords, owners, deadlines.

**`enrich_with_metadata(hits, run_extraction=...)`** → `EnrichmentResult` with `.as_metadata()` for API.

Runs when intent is `TASKS` / `ENTITIES`, or when `?enrich=true`.

---

## `lumon/models/schemas.py` — Contracts

| Type | Fields / role |
|------|----------------|
| **`Hit`** | Retrieved chunk: `id`, `text`, `score`, `parent_id`, `source`, `metadata`. Helpers `to_pipeline_dict` / `from_pipeline_dict` for dedup code. |
| **`Source`** | Citation for UI: `file`, `page`, `parent_id`. |
| **`AskResponse`** | API shape: `answer`, `sources`, timing fields, `llm_error`, `metadata`. |

---

## `lumon/observability/logging.py`

Configures **structlog** with JSON output, request IDs via context vars (set in middleware).

---

## On-disk layout

```
my_folder/              User documents (source of truth)
storage/                LlamaIndex vector persist
storage/parents.json    parent_id → {text, source, page}
storage/bm25_*.pkl      BM25 index + corpus texts
tracked_files.json      {path: md5_hash, _loader_v: N}
```

---

## UI — `ui/index.html`

Single-page app (no build step):

- **`health()`** — polls `/health`, shows Connected / Indexing / Offline; tooltip for `last_sync_at`.
- **`loadFiles()`** — sidebar file list from `/files`.
- **`send()`** — `POST /ask`, renders markdown-ish answers, source chips, metadata tags, copy button.
- Upload via drag-drop → `POST /upload`.
- Query history (↑/↓), timestamps, relative `API = window.location.origin`.

Served at `/` (root) and `/ui/`.

---

## Tests

| Path | Purpose |
|------|---------|
| `tests/conftest.py` | Session fixture: isolated temp folder, builds index from `eval_doc.txt`, patches path constants. |
| `tests/eval/test_golden.py` | Retrieval quality vs `golden.jsonl` — no LLM, checks parent IDs in top-k. |
| `tests/fixtures/eval_doc.txt` | Synthetic doc with anchored phrases for golden tests. |

---

## End-to-end traces

### Trace A: User asks “What is the budget?”

```
index.html send()
  → POST /ask {question}
  → ask.py → engine.ask()
  → router.route() → Intent.QA, ChatMode.QA
  → memory.expand_query()
  → HybridRetriever.retrieve()
  → enrich_with_metadata(run_extraction=False)
  → build_prompt() + generate_answer()
  → AskResponse → UI renders answer + sources
```

### Trace B: User uploads `report.pdf`

```
index.html upload()
  → POST /upload multipart
  → files.py writes my_folder/report.pdf
  → index_worker.enqueue_path()
  → IndexWorker._run_sync() → sync_new_files()
  → chunking → insert nodes → persist → rebuild_bm25()
  → get_retriever().reload_bm25() on completion
```

### Trace C: User asks “What action items are in my docs?”

```
router → Intent.TASKS, ChatMode.STRUCTURED
  → retrieve + enrich (run_extraction=True)
  → format_tasks_answer() instead of LLM
  → metadata includes tasks list for UI tags
```

---

## Dependency direction (who imports whom)

```
api  →  chat, ingest, observability
chat →  router, memory, ingest.sync, pipeline, retrieval, models
ingest.indexer → ingest.chunking, ingest.sync, ingest.orphans
ingest.sync → ingest.indexer (lazy, for paths only)
retrieval → models, config
pipeline → chat.router, chat.memory, models, config
```

**Rule:** `chat/router.py` imports nothing from pipeline or retrieval (routing stays isolated).

---

## Common “where do I change X?”

| Goal | Start here |
|------|------------|
| Add a new intent | `lumon/chat/router.py` triggers + `engine.ask()` branch |
| Change retrieval limits | `config/settings.py` |
| Change chunk sizes | `config/settings.py` → `chunking.py` uses them |
| Change LLM prompt | `lumon/pipeline/prompt.py` `_PROMPTS` |
| Add file type support | `lumon/ingest/chunking.py` |
| New API endpoint | `lumon/api/routes/` + register in `app.py` |
| UI behavior | `ui/index.html` |
| Add env variable | `config/settings.py` only |

---

## Glossary

| Term | Meaning |
|------|---------|
| **Child chunk** | Small indexed unit (~128 tokens) used for search. |
| **Parent chunk** | Larger passage (~512 tokens) shown to the LLM. |
| **Hit** | One retrieved child chunk with scores and metadata. |
| **RRF** | Reciprocal Rank Fusion — merges two ranked lists without normalizing scores. |
| **Gate message** | Default reply when no passages pass rerank threshold. |
| **Enrich** | Heuristic entity/task extraction from hits (not the reranker score). |
| **IndexWorker** | Background thread pool consumer for `sync_new_files`. |

---

## Reading order for new contributors

1. `README.md` — run it locally.
2. `main.py` + `lumon/api/app.py` — startup.
3. `lumon/chat/engine.py` — query orchestration (the spine).
4. `lumon/retrieval/hybrid.py` — retrieval details.
5. `lumon/ingest/indexer.py` + `chunking.py` — indexing.
6. `lumon/pipeline/prompt.py` — LLM boundary.
7. `ui/index.html` — what the user sees.
8. `ARCHITECTURE.md` — RAG design deep dive.

This document is the **code map**; keep it updated when you add modules or change the ask/index flow.
