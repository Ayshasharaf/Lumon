# Lumon — System Architecture

Lumon is a **local, document-grounded Q&A stack** that combines several RAG patterns into one pipeline. It is not graph RAG, agentic multi-hop RAG, or HyDE.

| Pattern | Present? | How |
|--------|----------|-----|
| **Naive / standard RAG** | Yes | Retrieve chunks → build prompt → single LLM call |
| **Hybrid RAG** (dense + sparse) | Yes | BGE embeddings + BM25 keyword search |
| **Fusion RAG** | Yes | Reciprocal Rank Fusion (RRF) merges ranked lists |
| **Reranked RAG** | Yes | Cross-encoder re-scores candidates before generation |
| **Parent–child RAG** | Yes | Index **child** chunks (~128 tokens); prompt uses **parent** chunks (~512 tokens) |
| **Conversational RAG** | Partial | Topic expansion + session memory + SQLite history |
| **Intent-routed RAG** | Yes | Rule-based intents change prompts, skip retrieval, or return structured extractions |

**Short label:** *Hybrid parent–child RAG with RRF fusion, cross-encoder reranking, and intent routing*, served locally via FastAPI.

---

## Package layout

All application code lives under **`lumon/`**. Environment variables are read only in **`config/settings.py`**. UI-editable settings use **`config/settings_store.py`**. Entry point: `main.py` → `lumon.api.app:app`.

```
lumon/
├── api/                       # FastAPI app, lifespan, runtime state
│   ├── app.py                 # Factory, CORS, request IDs, static UI
│   ├── state.py               # AppState singleton (index, worker, parents)
│   └── routes/
│       ├── ask.py             # POST /ask, POST /ask/stream
│       ├── chat.py            # Session list, history, export
│       ├── files.py           # Upload, list, tags, chunks, collections
│       ├── health.py          # GET /health
│       └── settings.py        # GET/PATCH /settings, POST /settings/reindex
├── chat/
│   ├── router.py              # Intent + ChatMode (no pipeline imports)
│   ├── engine.py              # ask(), stream_ask() orchestration
│   ├── memory.py              # Topic expansion + ConversationMemory buffer
│   ├── sessions.py            # Session-backed memory + SQLite persistence
│   └── guardrails.py          # Prompt-injection + grounding checks
├── db/
│   └── metadata.py            # SQLite: files, tags, collections, chat
├── ingest/
│   ├── chunking.py            # Document load + parent/child split
│   ├── chunks.py              # Chunk introspection helpers
│   ├── indexer.py             # Vector index load/sync/persist/rebuild
│   ├── sync.py                # BM25, tracked files, IndexWorker, watcher
│   ├── status.py              # In-memory indexing status overlay
│   └── orphans.py             # Orphan doc warnings after failed deletes
├── retrieval/
│   ├── hybrid.py              # Vector + BM25 → RRF → dedup → rerank
│   └── query.py               # Query normalization, literal matching, variants
├── pipeline/
│   ├── prompt.py              # Parent expansion, citations, LLM generation
│   └── enrich.py              # Task extraction from hits
├── models/
│   └── schemas.py             # Hit, Source, AskResponse, RetrievalDebug
└── observability/
    └── logging.py             # Structlog JSON setup

config/
├── settings.py                # Env vars, paths, model names, retrieval limits
└── settings_store.py          # Settings schema, validation, lumon_settings.json

ui/                            # Multi-page SPA (ES modules, no bundler)
├── main.js                    # Boot, health polling, navigation
├── api.js                     # Fetch wrappers for all endpoints
├── pages/                     # chat.js, knowledge-base.js, settings.js
└── components/                # markdown, toast
```

---

## End-to-end system view

```mermaid
flowchart TB
    subgraph Client
        UI[Web UI — Chat / KB / Settings]
    end

    subgraph API["FastAPI (lumon/api/)"]
        APP[app.py lifespan]
        ASK["POST /ask · /ask/stream"]
        CHAT["GET/DELETE /chat/*"]
        FILES["/files · /upload · /collections"]
        SET["/settings · /settings/reindex"]
        HW[GET /health]
        IW[IndexWorker + folder watcher]
    end

    subgraph DB["SQLite (lumon.db)"]
        FM[files · tags · collections]
        CS[chat_sessions · chat_messages]
    end

    subgraph Ingest["Indexing (startup / file change)"]
        MF[(my_folder/)]
        CH[ingest/chunking.py]
        PC[Parent–child split]
        VEC[(VectorStoreIndex + BGE)]
        BM25[(BM25Okapi + corpus.pkl)]
        PAR[(parents.json)]
        MF --> CH --> PC
        PC --> VEC
        PC --> BM25
        PC --> PAR
        PC --> FM
    end

    subgraph Query["Query path (lumon/chat/engine.py)"]
        INT[chat/router.py]
        GR[chat/guardrails.py]
        MEM[chat/sessions.py + memory.py]
        QN[retrieval/query.py]
        RET[retrieval/hybrid.py]
        ENR[pipeline/enrich.py]
        PRM[pipeline/prompt.py]
    end

    UI --> ASK & CHAT & FILES & SET & HW
    UPLOAD[POST /upload] --> MF
    IW --> MF
    ASK --> INT
    INT --> GR
    GR -->|LIST| SKIP[File list — no RAG]
    GR -->|QA / SUMMARIZE / TASKS| MEM
    MEM --> QN --> RET
    RET --> VEC & BM25
    RET --> ENR --> PRM
    PRM --> PAR
    PRM --> ASK
    ASK --> CS
    SET -->|reindex| Ingest
```

---

## Startup sequence

`main.py web` → Uvicorn loads `lumon.api.app:app` → `lifespan()`:

```
1. configure_logging()           → structlog JSON to stdout
2. init_db()                     → SQLite schema (files, tags, chat)
3. init_models()                 → HuggingFace embedder + OpenAILike LLM
4. load_or_create_index()        → load storage/ or build from my_folder/
5. build_chat_engine()           → HybridRetriever singleton
6. load_parents()                → cache parent passages in AppState
7. IndexWorker.configure()       → bind sync_fn + reload_bm25 callback
8. IndexWorker.start()           → async queue consumer
9. enqueue_sync_all()            → first full sync
10. start_watcher(my_folder/)    → watchdog, debounced 2s → enqueue_path
```

Heavy models and the index load once. File changes are queued and processed on a thread pool so HTTP stays responsive.

---

## Query flow (complete)

```mermaid
sequenceDiagram
    participant UI as Web UI
    participant API as POST /ask/stream
    participant ENG as engine.py
    participant RTR as router.py
    participant GR as guardrails.py
    participant SES as sessions.py
    participant Q as query.py
    participant HY as hybrid.py
    participant EN as enrich.py
    participant PR as prompt.py
    participant LLM as OpenAI-compatible LLM
    participant DB as lumon.db

    UI->>API: question + session_id + scope
    API->>ENG: stream_ask()
    ENG->>RTR: route(question)
    RTR-->>ENG: RoutePlan (mode, intent)
    ENG->>GR: is_prompt_injection?
    alt LIST mode
        ENG-->>UI: file list (no retrieval)
    else QA / SUMMARIZE / STRUCTURED
        ENG->>SES: get_memory(session_id)
        SES->>DB: restore prior turns
        ENG->>SES: expand_query (follow-ups)
        ENG->>Q: normalize_retrieval_query()
        ENG->>HY: retrieve(index, query, scope_*)
        Note over HY: vector ∥ BM25 → RRF → dedup → rerank
        HY-->>ENG: hits + timing
        ENG->>EN: enrich_with_metadata (if TASKS or enrich=true)
        ENG->>PR: build_prompt(hits, parents)
        alt STRUCTURED (tasks)
            ENG-->>UI: format_tasks_answer (no LLM)
        else QA / SUMMARIZE
            ENG->>PR: stream_answer()
            PR->>LLM: chat completion
            LLM-->>PR: tokens
            PR->>GR: is_grounded_answer?
            PR-->>UI: SSE tokens + sources + debug
        end
        ENG->>DB: persist_turn(user + assistant)
    end
```

### Step-by-step

| Step | Module | What happens |
|------|--------|--------------|
| 1 | `routes/ask.py` | Validates body; passes scope (`scope_files`, `scope_collection`, `scope_tags`) |
| 2 | `chat/router.py` | Keyword intent → `LIST`, `QA`, `SUMMARIZE`, or `STRUCTURED` (tasks) |
| 3 | `chat/guardrails.py` | Blocks known prompt-injection phrases |
| 4 | `chat/sessions.py` | Loads/restores `ConversationMemory` from SQLite |
| 5 | `chat/memory.py` | Expands vague follow-ups with last topic |
| 6 | `retrieval/query.py` | Strips conversational wrappers; builds search variants |
| 7 | `retrieval/hybrid.py` | Hybrid retrieve with optional file/collection/tag filters |
| 8 | `pipeline/enrich.py` | Heuristic task extraction when intent is TASKS |
| 9 | `pipeline/prompt.py` | Expands hits to parent text, builds citation prompt |
| 10 | `pipeline/prompt.py` | LLM call with timeout; post-check grounding |
| 11 | `db/metadata.py` | Persists user/assistant turns with sources and debug |

---

## Retrieval pipeline

```mermaid
flowchart LR
    Q[User query + variants] --> V[Vector top-k<br/>BGE embeddings]
    Q --> B[BM25 top-n<br/>stemmed tokens]
    Q --> L[Literal term boost<br/>query.py]

    V --> RRF[RRF merge k=60]
    B --> RRF
    L --> RRF

    RRF --> SCOPE[Scope filter<br/>files / collection / tags]
    SCOPE --> META[Attach metadata<br/>source, page, parent_id]
    META --> DED[Jaccard dedup ≥ 0.85]
    DED --> PDED[Parent dedup<br/>one hit per parent_id]
    PDED --> RER[Cross-encoder rerank<br/>bge-reranker-base]
    RER --> TH{score ≥ min?}
    TH -->|yes, top k| HITS[Hits]
    TH -->|no| GATE[Empty — fallback message]

    HITS --> EXP[Expand to parent text]
    EXP --> PROMPT[LLM with intent prompt]
```

### Retrieval constants (`config/settings.py`)

| Stage | Setting | Default |
|-------|---------|---------|
| Vector top-k | `vector_top_k` | 20 |
| BM25 top-n | `bm25_top_n` | 30 |
| RRF `k` | `rrf_k` | 60 |
| Post-fusion cap | `rrf_max` | 24 |
| Rerank input cap | `rerank_input_cap` | 15 |
| Rerank output | `rerank_top_k` | 6 |
| Minimum rerank score | `rerank_min_score` | 0.15 |
| Dedup similarity | `dedup_similarity_threshold` | 0.85 |

Final ranking scores come from the cross-encoder (`Hit.score`).

---

## Indexing: parent–child chunking

```mermaid
flowchart TB
    DOC[Document page / file] --> P1[Parent chunk ~512 tokens]
    P1 --> C1[Child 1 ~128 tokens]
    P1 --> C2[Child 2]
    P1 --> C3[Child …]

    C1 & C2 & C3 --> IDX[Vector index — embed children only]
    C1 & C2 & C3 --> LEX[BM25 corpus — same child texts]
    P1 --> STORE[parents.json — parent_id → full parent text]
    DOC --> META[SQLite files row — counts, status, tags]
```

**Why:** Small chunks improve retrieval precision; larger parents give the LLM enough surrounding context.

`lumon/ingest/indexer.py` orchestrates load, incremental sync, and persist. `lumon/ingest/sync.py` maintains BM25, `tracked_files.json`, runs background sync via `IndexWorker`, and watches `my_folder/` (debounced 2s).

Supported loaders: PDF (pypdf / PyMuPDF), DOCX, plain text, CSV, HTML, optional OCR for scanned PDFs.

---

## Intent routing

```mermaid
stateDiagram-v2
    [*] --> Classify: question

    Classify --> ListFiles: LIST_FILES
    Classify --> Summarize: SUMMARIZE
    Classify --> Tasks: TASKS
    Classify --> QA: default

    ListFiles --> [*]: os.walk my_folder

    Summarize --> Memory: save topic, retrieve
    QA --> Memory: expand_query + save topic
    Tasks --> Memory: expand_query + save topic

    Memory --> Retrieve: HybridRetriever
    Retrieve --> Enrich: optional task extraction
    Enrich --> Context: build_prompt + generate_answer
    Context --> [*]: answer + sources + session persist

    Tasks --> Structured: format_tasks_answer (no LLM)
    Structured --> [*]
```

| Intent | Mode | Retrieval? | Generation |
|--------|------|------------|------------|
| `LIST_FILES` | `LIST` | No | File list from disk |
| `QA` | `QA` | Yes | LLM with citation prompt |
| `SUMMARIZE` | `SUMMARIZE` | Yes | LLM — bullet summary with citations |
| `TASKS` | `STRUCTURED` | Yes | Formatted action items (no LLM) |

Use `POST /ask?enrich=true` to force task extraction on any intent.

---

## Component dependency map

```mermaid
graph TD
    subgraph api
        app[app.py]
        ask_r[ask.py]
        chat_r[chat.py]
        files_r[files.py]
        settings_r[settings.py]
    end

    subgraph chat
        engine[engine.py]
        router[router.py]
        sessions[sessions.py]
        memory[memory.py]
        guard[guardrails.py]
    end

    subgraph retrieval
        hybrid[hybrid.py]
        query[query.py]
    end

    subgraph pipeline
        prompt[prompt.py]
        enrich[enrich.py]
    end

    subgraph ingest
        indexer[indexer.py]
        chunking[chunking.py]
        sync[sync.py]
    end

    subgraph db
        meta[metadata.py]
    end

    app --> engine & sync & meta
    ask_r --> engine
    chat_r --> sessions & engine
    files_r --> sync & meta & chunks
    settings_r --> indexer & engine

    engine --> router & sessions & guard & hybrid & enrich & prompt
    engine -.->|parents cache| app
    sessions --> memory & meta
    hybrid --> query & meta
    prompt --> guard & memory
    indexer --> chunking & sync & meta
    sync --> indexer
```

| Module | Role |
|--------|------|
| `lumon/api/app.py` | FastAPI factory, lifespan, static UI |
| `lumon/api/state.py` | Runtime singletons: index, worker, parents cache |
| `lumon/chat/engine.py` | End-to-end `ask()` / `stream_ask()` |
| `lumon/chat/router.py` | Keyword intent classification |
| `lumon/chat/sessions.py` | SQLite-backed session memory |
| `lumon/chat/guardrails.py` | Injection detection + answer grounding |
| `lumon/db/metadata.py` | Files, tags, collections, chat persistence |
| `lumon/ingest/indexer.py` | Embeddings, chunking, vector persist, sync |
| `lumon/ingest/sync.py` | BM25, tracked hashes, IndexWorker, watcher |
| `lumon/retrieval/hybrid.py` | Hybrid retrieve → RRF → dedup → rerank |
| `lumon/retrieval/query.py` | Query normalization and literal recall |
| `lumon/pipeline/prompt.py` | Parent expansion, LLM with timeout |
| `lumon/pipeline/enrich.py` | Task extraction from hits |
| `config/settings.py` | Paths, limits, model names |
| `config/settings_store.py` | UI settings schema + `lumon_settings.json` |

**Dependency rule:** `chat/router.py` imports nothing from pipeline or retrieval — routing stays isolated.

---

## Data stores

```mermaid
flowchart LR
    subgraph Disk
        MF[my_folder/ — source documents]
        ST[storage/ — LlamaIndex vector persist]
        PJ[storage/parents.json]
        B25[bm25_index.pkl + bm25_corpus.pkl]
        TF[tracked_files.json]
        LS[lumon_settings.json]
        DB[lumon.db — SQLite WAL]
    end

    MF --> ST
    ST --> PJ & B25
    MF --> TF
    MF --> DB
    UI[Settings page] --> LS
```

### SQLite schema (`lumon/db/metadata.py`)

| Table | Purpose |
|-------|---------|
| `files` | Path, collection, hash, chunk counts, indexing status |
| `tags` / `file_tags` | Tag vocabulary and file assignments |
| `chat_sessions` | Session id, title, timestamps |
| `chat_messages` | Role, content, sources, metadata, debug JSON |

---

## Settings flow

```mermaid
flowchart LR
    UI[Settings page] --> PATCH["PATCH /settings"]
    PATCH --> VAL[settings_store.validate_updates]
    VAL --> APP[apply_to_settings]
    APP --> JSON[lumon_settings.json]
    APP --> RUN[config.settings runtime]
    APP -->|requires_model_reload| RM[reload_models + reranker]
    APP -->|requires_reindex| RI["POST /settings/reindex"]
    RI --> IDX[rebuild_index_from_scratch]
```

Chunking or embedding changes require a full re-index. Retrieval tuning applies immediately.

---

## Technology stack

| Layer | Choice |
|-------|--------|
| Framework | LlamaIndex (`VectorStoreIndex`, `SentenceSplitter`) |
| Dense embeddings | `BAAI/bge-base-en-v1.5` (HuggingFace, configurable) |
| Sparse retrieval | `rank_bm25.BM25Okapi` + NLTK stem/stop |
| Reranker | `BAAI/bge-reranker-base` (CrossEncoder) |
| Generator | OpenAI-compatible chat API (`OpenAILike`) |
| Metadata | SQLite with WAL mode |
| API / UI | FastAPI + ES-module SPA (`ui/`) |
| Logging | `structlog` JSON (`lumon/observability/logging.py`) |
| File watch | `watchdog` debounced watcher |

---

## Extension points

| Goal | Where to change |
|------|-----------------|
| New intent | `lumon/chat/router.py` + branch in `engine._prepare_context()` |
| New API endpoint | `lumon/api/routes/` + register in `app.py` |
| Retrieval stage | `lumon/retrieval/hybrid.py` |
| Query preprocessing | `lumon/retrieval/query.py` |
| LLM prompts | `lumon/pipeline/prompt.py` `_PROMPTS` |
| New file type | `lumon/ingest/chunking.py` |
| New metadata field | `lumon/db/metadata.py` schema + `files.py` route |
| UI page | `ui/pages/` + register in `main.js` / `nav.js` |
| New setting | `config/settings_store.py` `SETTING_DEFS` + `config/settings.py` |

---

## ASCII summary

```
┌─────────────┐     ┌────────────────────────────────────────────────────┐
│  my_folder  │────▶│ INGEST: chunk → parent/child → embed children       │
└─────────────┘     │         → parents.json + BM25 + vector + SQLite     │
                    └────────────────────────────────────────────────────┘
                                          │
                    ┌─────────────────────▼──────────────────────────────────┐
                    │ QUERY: router → guardrails → memory expand              │
                    │        → [vector ∥ BM25 ∥ literal] → RRF → dedup       │
                    │        → rerank → enrich → parent prompt → LLM           │
                    │        → persist session → answer + citations           │
                    └────────────────────────────────────────────────────────┘
```

---

## Compared to other RAG families

| Approach | Lumon |
|----------|-------|
| **Graph RAG** | No — flat chunks; tasks are display-only extractions |
| **Agentic RAG** | No — single retrieve + generate |
| **HyDE** | No |
| **Multi-query decomposition** | Partial — query variants, not LLM decomposition |
| **Hybrid + rerank** | **Yes** — primary differentiator |
| **Parent–child retrieval** | **Yes** |
| **Scoped retrieval** | **Yes** — files, collections, tags |

---

## Running

```bash
python main.py web   # http://127.0.0.1:8000
```

Documents go in `my_folder/`; upload and the folder watcher enqueue sync via `IndexWorker`, which calls `sync_new_files()` and reloads BM25 on completion.
