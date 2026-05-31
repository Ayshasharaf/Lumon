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
| **Intent-routed RAG** | Yes | Rule-based intents change prompts or skip retrieval entirely |

**Short label:** *Hybrid parent–child RAG with RRF fusion and cross-encoder reranking*, served over a local folder via FastAPI.

---

## End-to-end system view

```mermaid
flowchart TB
    subgraph Client
        UI[Web UI / ui/index.html]
    end

    subgraph API["FastAPI (app/api.py)"]
        ASK["POST /ask"]
        UP["POST /upload"]
        FW[File watcher]
    end

    subgraph Ingest["Indexing (offline / on change)"]
        MF[(my_folder/)]
        LD[loaders.py<br/>PDF + other files]
        PC[Parent–child chunking<br/>512 parent / 128 child]
        VEC[(VectorStoreIndex<br/>LlamaIndex + BGE-small)]
        BM25[(BM25Okapi + corpus.pkl)]
        PAR[(parents.json)]
        MF --> LD --> PC
        PC --> VEC
        PC --> BM25
        PC --> PAR
    end

    subgraph Query["Query path (app/chat.py)"]
        INT[intent.py<br/>rule-based classify]
        MEM[memory.py<br/>topic + chat buffer]
        RET[retriever.py<br/>HybridRetriever]
        ENR[enrichment.py<br/>confidence + entities + tasks]
        CTX[context.py<br/>child → parent context]
        LLM[OpenAI-compatible LLM]
    end

    UI --> ASK
    UP --> MF
    FW --> MF
    ASK --> INT
    INT -->|LIST_FILES| SKIP[No retrieval — list folder]
    INT -->|QA / LOCATE / SUMMARIZE| MEM
    MEM --> RET
    RET --> VEC
    RET --> BM25
    RET --> ENR
    ENR --> CTX
    CTX --> PAR
    CTX --> LLM
    LLM --> ASK
```

---

## Retrieval pipeline (core RAG)

```mermaid
flowchart LR
    Q[User query<br/>possibly expanded] --> V[Vector top-10<br/>BGE-small-en-v1.5]
    Q --> B[BM25 top-10<br/>stemmed tokens]

    V --> RRF[RRF merge<br/>k=60, max 15]
    B --> RRF

    RRF --> META[Attach metadata<br/>source, page, parent_id]
    META --> DED[Deduplicate<br/>Jaccard ≥ 0.85]
    DED --> RER[Cross-encoder rerank<br/>bge-reranker-base]
    RER --> ENR2[enrichment.py<br/>confidence · entities · tasks]
    ENR2 --> TH{score ≥ 0.30?}
    TH -->|yes, top 3| HITS[Hits]
    TH -->|no| GATE[Empty hits → gate message]

    HITS --> EXP[Expand to parent text<br/>context.py]
    EXP --> PROMPT[LLM with citations prompt]
```

### Retrieval constants (from `app/retriever.py`)

| Stage | Setting |
|-------|---------|
| Vector top-k | 10 |
| BM25 top-k | 10 |
| RRF `k` | 60 |
| Post-fusion cap | 15 |
| Rerank output | top 3 |
| Minimum rerank score | 0.30 |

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

---

## Query orchestration & intents

```mermaid
stateDiagram-v2
    [*] --> Classify: question

    Classify --> ListFiles: LIST_FILES triggers
    Classify --> Summarize: SUMMARIZE triggers
    Classify --> Locate: LOCATE_DOC triggers
    Classify --> QA: default

    ListFiles --> [*]: os.walk my_folder (no RAG)

    Summarize --> Memory: save topic
    Locate --> Memory: expand_query + save topic
    QA --> Memory: expand_query + save topic

    Memory --> Retrieve: HybridRetriever
    Retrieve --> Context: build_context + build_sources
    Context --> Generate: intent-specific system prompt
    Generate --> [*]: answer + sources
```

| Intent | Retrieval? | System prompt focus |
|--------|------------|------------------------|
| `LIST_FILES` | No | Enumerate indexed files |
| `QA` | Yes | Answer with `[file, p.N]` citations |
| `LOCATE_DOC` | Yes | Which files mention the topic |
| `SUMMARIZE` | Yes | Bullet summary with citations |

---

## Component map

```mermaid
graph LR
    subgraph app
        api[api.py]
        chat[chat.py]
        intent[intent.py]
        memory[memory.py]
        retriever[retriever.py]
        context[context.py]
        indexer[indexer.py]
        loaders[loaders.py]
        watcher[watcher.py]
    end

    api --> chat
    chat --> intent
    chat --> memory
    chat --> retriever
    chat --> context
    retriever --> indexer
    context --> indexer
    indexer --> loaders
    api --> watcher
    watcher --> indexer
```

| Module | Role |
|--------|------|
| `indexer.py` | Embeddings, chunking, vector persist, BM25 rebuild |
| `retriever.py` | Hybrid retrieve → RRF → rerank |
| `context.py` | Parent expansion + citation list for API |
| `chat.py` | Intent routing, memory, LLM call |
| `memory.py` | Vague follow-up expansion + chat history |
| `intent.py` | Keyword intent classification (no LLM) |
| `loaders.py` | PDF via pypdf; other files via SimpleDirectoryReader |
| `api.py` | HTTP + file upload + watcher hook |

**Post-retrieval enrichment** (`enrichment.py` orchestrates):

| Module | Where | Role |
|--------|-------|------|
| `deduplication.py` | `retriever.py` (before rerank) | Merge exact/near-duplicate chunks |
| `confidence.py` | `enrichment.py` | Score hits; optional filter via `CONFIDENCE_MIN` |
| `entities.py` | `enrichment.py` | Extract people/projects/dates from hits |
| `tasks.py` | `enrichment.py` | Extract action items from hits |

API returns `metadata: { entities, tasks, warnings, confidence }`. Intents `TASKS` and `ENTITIES` return structured answers without an LLM call.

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

---

## ASCII summary (one screen)

```
┌─────────────┐     ┌──────────────────────────────────────────────────┐
│  my_folder  │────▶│ INGEST: load → parent/child split → embed children │
└─────────────┘     │         → parents.json + BM25 + vector persist      │
                    └──────────────────────────────────────────────────┘
                                          │
                    ┌─────────────────────▼────────────────────────────────┐
                    │ QUERY: intent → (optional) memory expand              │
                    │        → [vector ∥ BM25] → RRF → rerank → top hits    │
                    │        → expand hits to PARENT text → LLM → answer    │
                    └──────────────────────────────────────────────────────┘
```

---

## Compared to other RAG families

| Approach | This project |
|----------|----------------|
| **Graph RAG** (entities + relations) | No — flat chunks only |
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

Documents go in `my_folder/`; the watcher and upload endpoint trigger `sync_new_files()` and BM25 reload.
