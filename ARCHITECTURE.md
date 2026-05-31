# ChatFolder (Lumon) — RAG Architecture

## What type of RAG is this?

This project implements a **local, document-grounded Q&A stack** built from several well-known RAG patterns combined into one pipeline. It is **not** graph RAG, agentic multi-hop RAG, or HyDE.

| Pattern | Present? | How |
|--------|----------|-----|
| **Naive / standard RAG** | Yes | Retrieve chunks → build prompt context → single LLM call |
| **Hybrid RAG** (dense + sparse) | Yes | Vector similarity (BGE) **+** BM25 keyword search |
| **Fusion RAG** | Yes | **Reciprocal Rank Fusion (RRF)** merges the two ranked lists |
| **Reranked RAG** | Yes | Cross-encoder (`BAAI/bge-reranker-base`) re-scores candidates before generation |
| **Parent–child / small-to-big RAG** | Yes | Index **child** chunks (128 tokens); prompt uses **parent** chunks (512 tokens) |
| **Conversational RAG** (light) | Partial | Last-topic query expansion + `ChatMemoryBuffer` for follow-ups (no LLM query rewrite) |
| **Intent-routed RAG** | Yes | Rule-based intents change prompts, skip retrieval, or return structured extractions |

**Short label:** *Hybrid parent–child RAG with RRF fusion and cross-encoder reranking*, served over a local folder via FastAPI.

---

## Package layout

All application code lives under **`lumon/`**. Configuration is centralized in **`config/settings.py`** (the only module that reads `os.getenv()`). Entry point: `main.py` → `lumon.api.app:app`.

```
lumon/
├── api/                    # FastAPI app, lifespan, routes
│   ├── app.py
│   ├── state.py
│   └── routes/             # ask, files, health
├── chat/
│   ├── router.py           # Intent + ChatMode (no pipeline imports)
│   ├── engine.py           # ask(), retrieve → enrich → prompt → LLM
│   └── memory.py           # Topic expansion + chat buffer
├── ingest/
│   ├── chunking.py         # Document load + parent/child split
│   ├── indexer.py          # Vector index load/sync/persist
│   ├── sync.py             # BM25, tracked files, IndexWorker, folder watcher
│   └── orphans.py          # Orphan doc warnings after failed deletes
├── retrieval/
│   └── hybrid.py           # Vector + BM25 → RRF → dedup → rerank
├── pipeline/
│   ├── prompt.py           # Parent expansion, citations, LLM generation
│   └── enrich.py           # Optional entity/task extraction from hits
├── models/
│   └── schemas.py          # Hit, Source, AskResponse
└── observability/
    └── logging.py          # Structlog JSON setup
```

---

## End-to-end system view

```mermaid
flowchart TB
    subgraph Client
        UI[Web UI / ui/index.html]
    end

    subgraph API["FastAPI (lumon/api/)"]
        APP[app.py + lifespan]
        ASK["POST /ask"]
        UP["POST /upload"]
        HW[GET /health]
        FW[IndexWorker + folder watcher]
    end

    subgraph Ingest["Indexing (on startup / file change)"]
        MF[(my_folder/)]
        CH[ingest/chunking.py<br/>PDF + other files]
        PC[Parent–child chunking<br/>512 parent / 128 child]
        VEC[(VectorStoreIndex<br/>LlamaIndex + BGE-small)]
        BM25[(BM25Okapi + corpus.pkl)]
        PAR[(parents.json)]
        MF --> CH --> PC
        PC --> VEC
        PC --> BM25
        PC --> PAR
    end

    subgraph Query["Query path (lumon/chat/engine.py)"]
        INT[chat/router.py<br/>rule-based classify]
        MEM[chat/memory.py<br/>topic + chat buffer]
        RET[retrieval/hybrid.py<br/>HybridRetriever]
        ENR[pipeline/enrich.py<br/>entities + tasks]
        PRM[pipeline/prompt.py<br/>parent context + LLM]
    end

    UI --> ASK
    UP --> MF
    FW --> MF
    ASK --> INT
    INT -->|LIST| SKIP[No retrieval — list folder]
    INT -->|TASKS / ENTITIES| MEM
    INT -->|QA / LOCATE / SUMMARIZE| MEM
    MEM --> RET
    RET --> VEC
    RET --> BM25
    RET --> ENR
    ENR --> PRM
    PRM --> PAR
    PRM --> ASK
```

---

## Retrieval pipeline (core RAG)

```mermaid
flowchart LR
    Q[User query<br/>possibly expanded] --> V[Vector top-k<br/>BGE-small-en-v1.5]
    Q --> B[BM25 top-n<br/>stemmed tokens]

    V --> RRF[RRF merge<br/>k=60, max 15]
    B --> RRF

    RRF --> META[Attach metadata<br/>source, page, parent_id]
    META --> DED[Deduplicate<br/>Jaccard ≥ 0.85]
    DED --> PDED[Parent dedup<br/>one hit per parent_id]
    PDED --> RER[Cross-encoder rerank<br/>bge-reranker-base]
    RER --> TH{score ≥ 0.30?}
    TH -->|yes, top 3| HITS[Hits]
    TH -->|no| GATE[Empty / fallback hit]

    HITS --> ENR[enrich.py<br/>optional entities + tasks]
    ENR --> EXP[Expand to parent text<br/>prompt.py]
    EXP --> PROMPT[LLM with intent-specific prompt]
```

### Retrieval constants (`config/settings.py`)

| Stage | Setting | Default |
|-------|---------|---------|
| Vector top-k | `vector_top_k` | 10 |
| BM25 top-n | `bm25_top_n` | 20 |
| RRF `k` | `rrf_k` | 60 |
| Post-fusion cap | `rrf_max` | 15 |
| Rerank input cap | `rerank_input_cap` | 7 |
| Rerank output | `rerank_top_k` | 3 |
| Minimum rerank score | `rerank_min_score` | 0.30 |
| Dedup similarity | `dedup_similarity_threshold` | 0.85 |

Scoring for ranking is **only** from the cross-encoder (`Hit.score`). There is no separate confidence module.

---

## Indexing: parent–child chunking

```mermaid
flowchart TB
    DOC[Document page / file] --> P1[Parent chunk ~512 tokens]
    P1 --> C1[Child 1 ~128 tokens]
    P1 --> C2[Child 2]
    P1 --> C3[Child …]

    C1 & C2 & C3 --> IDX[Vector index<br/>embed children only]
    C1 & C2 & C3 --> LEX[BM25 corpus<br/>same child texts]
    P1 --> STORE[parents.json<br/>parent_id → full parent text]
```

**Why:** Small chunks improve retrieval precision; larger parents give the LLM enough surrounding context without stuffing the whole document.

`lumon/ingest/indexer.py` orchestrates load, incremental sync, and persist. `lumon/ingest/sync.py` maintains BM25, `tracked_files.json`, runs background sync via `IndexWorker`, and watches `my_folder/` for changes (debounced 2s).

---

## Query orchestration & intents

```mermaid
stateDiagram-v2
    [*] --> Classify: question

    Classify --> ListFiles: LIST_FILES
    Classify --> Summarize: SUMMARIZE
    Classify --> Locate: LOCATE_DOC
    Classify --> Tasks: TASKS
    Classify --> Entities: ENTITIES
    Classify --> QA: default

    ListFiles --> [*]: os.walk my_folder (no RAG)

    Summarize --> Memory: save topic
    Locate --> Memory: expand_query + save topic
    QA --> Memory: expand_query + save topic
    Tasks --> Memory: expand_query + save topic
    Entities --> Memory: expand_query + save topic

    Memory --> Retrieve: HybridRetriever
    Retrieve --> Enrich: optional extraction
    Enrich --> Context: build_prompt + generate_answer
    Context --> [*]: answer + sources

    Tasks --> Structured: format_tasks_answer (no LLM)
    Entities --> Structured: format_entities_answer (no LLM)
```

| Intent | Mode | Retrieval? | Generation |
|--------|------|------------|------------|
| `LIST_FILES` | `LIST` | No | File list from disk |
| `QA` | `QA` | Yes | LLM with citation prompt |
| `LOCATE_DOC` | `QA` | Yes | LLM — which files mention topic |
| `SUMMARIZE` | `SUMMARIZE` | Yes | LLM — bullet summary with citations |
| `TASKS` | `STRUCTURED` | Yes | Formatted action items (no LLM) |
| `ENTITIES` | `STRUCTURED` | Yes | Formatted entity list (no LLM) |

Use `POST /ask?enrich=true` to force entity/task extraction on any intent.

---

## Component map

```mermaid
graph LR
    subgraph lumon
        subgraph api
            app[api/app.py]
            ask_r[api/routes/ask.py]
            files_r[api/routes/files.py]
            health_r[api/routes/health.py]
        end
        subgraph chat
            engine[chat/engine.py]
            router[chat/router.py]
            memory[chat/memory.py]
        end
        subgraph retrieval
            hybrid[retrieval/hybrid.py]
        end
        subgraph pipeline
            prompt[pipeline/prompt.py]
            enrich[pipeline/enrich.py]
        end
        subgraph ingest
            indexer[ingest/indexer.py]
            chunking[ingest/chunking.py]
            sync[ingest/sync.py]
        end
    end

    app --> engine
    ask_r --> engine
    files_r --> sync
    engine --> router
    engine --> memory
    engine --> hybrid
    engine --> enrich
    engine --> prompt
    hybrid --> indexer
    prompt --> sync
    indexer --> chunking
    indexer --> sync
    app --> sync
```

| Module | Role |
|--------|------|
| `lumon/api/app.py` | FastAPI factory, lifespan (models, index, watcher, worker) |
| `lumon/api/routes/ask.py` | `POST /ask` → `engine.ask()` |
| `lumon/api/routes/files.py` | Upload + list indexed files |
| `lumon/api/routes/health.py` | Model/index status, orphan warnings |
| `lumon/ingest/indexer.py` | Embeddings init, chunking, vector persist, incremental sync |
| `lumon/ingest/chunking.py` | PDF via pypdf; other files via SimpleDirectoryReader |
| `lumon/ingest/sync.py` | BM25 rebuild, tracked hashes, `IndexWorker`, file watcher |
| `lumon/retrieval/hybrid.py` | Hybrid retrieve → RRF → text dedup → parent dedup → rerank |
| `lumon/pipeline/prompt.py` | Parent expansion, source list, LLM call with timeout |
| `lumon/pipeline/enrich.py` | Entity/task extractors + `enrich_with_metadata()` |
| `lumon/chat/engine.py` | End-to-end `ask()` orchestration |
| `lumon/chat/router.py` | Keyword intent classification (no LLM) |
| `lumon/chat/memory.py` | Vague follow-up expansion + chat history |
| `lumon/models/schemas.py` | `Hit`, `Source`, `AskResponse` contracts |
| `config/settings.py` | Paths, retrieval limits, model names, env vars |

**Post-retrieval enrichment** (`lumon/pipeline/enrich.py`):

| Concern | Where | Role |
|---------|-------|------|
| Text dedup | `retrieval/hybrid.py` (before rerank) | Merge exact/near-duplicate chunks (Jaccard) |
| Parent dedup | `pipeline/prompt.py` (before LLM) | One best-scoring hit per `parent_id` |
| Entities | `pipeline/enrich.py` | Extract people/projects/dates/topics from hits |
| Tasks | `pipeline/enrich.py` | Extract action items from hits |

Structured intents return formatted text directly. Other intents use the LLM; enrichment metadata (`entities`, `tasks`) is available when extraction runs.

---

## Data stores

```mermaid
flowchart LR
    subgraph Disk
        MF[my_folder/]
        ST[storage/<br/>LlamaIndex persist]
        PJ[parents.json]
        B25[bm25_index.pkl + bm25_corpus.pkl]
        TF[tracked_files.json]
    end

    MF --> ST
    ST --> PJ
    ST --> B25
    MF --> TF
```

Paths are defined in `config/settings.py` (`folder`, `persist_dir`, etc.).

---

## Technology stack

| Layer | Choice |
|-------|--------|
| Framework | LlamaIndex (`VectorStoreIndex`, `SentenceSplitter`) |
| Dense embeddings | `BAAI/bge-small-en-v1.5` (HuggingFace) |
| Sparse retrieval | `rank_bm25.BM25Okapi` + NLTK stem/stop (optional) |
| Reranker | `BAAI/bge-reranker-base` (Sentence Transformers CrossEncoder) |
| Generator | OpenAI-compatible chat API (`OpenAILike`) |
| API / UI | FastAPI + static `ui/index.html` |
| Logging | `structlog` JSON to stdout (`lumon/observability/logging.py`) |

---

## ASCII summary (one screen)

```
┌─────────────┐     ┌──────────────────────────────────────────────────┐
│  my_folder  │────▶│ INGEST: chunking → parent/child split → embed children │
└─────────────┘     │         → parents.json + BM25 + vector persist          │
                    └──────────────────────────────────────────────────┘
                                          │
                    ┌─────────────────────▼────────────────────────────────┐
                    │ QUERY: router → (optional) memory expand              │
                    │        → [vector ∥ BM25] → RRF → dedup → rerank       │
                    │        → (optional) enrich → parent prompt → LLM       │
                    └──────────────────────────────────────────────────────┘
```

---

## Compared to other RAG families

| Approach | This project |
|----------|----------------|
| **Graph RAG** (entities + relations) | No — flat chunks; entities are display-only extractions |
| **Agentic RAG** (tool loop, multi-step) | No — single retrieve + generate |
| **HyDE** (hypothetical doc embedding) | No |
| **Multi-query / decomposition** | No — one expanded query string |
| **Hybrid + rerank** | **Yes** — primary differentiator |
| **Parent–child retrieval** | **Yes** |

---

## Running the stack

```bash
python main.py web   # http://localhost:8000
```

Documents go in `my_folder/`; upload and the folder watcher enqueue sync via `IndexWorker`, which calls `sync_new_files()` and reloads BM25 on the request thread pool.
