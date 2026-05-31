# Lumon (ChatFolder)

Private, local RAG over your own files. Drop documents into a folder, ask questions in the browser, get answers grounded in your content with source citations.

Runs entirely on your machine: embeddings and reranking locally, LLM via any OpenAI-compatible server (e.g. [LM Studio](https://lmstudio.ai/)).

## Quick start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure LLM — create .env in the project root (see Configuration below)

# 3. Start LM Studio (or another OpenAI-compatible server) and load a model

# 4. Run the app
python main.py web
```

Open **http://localhost:8000** — upload files in the sidebar, then ask questions in the chat.

Documents live in `./my_folder/` by default. The index is stored under `./storage/`.

## Configuration

Create a `.env` file in the project root:

```env
LLM_MODEL=your-model-id
LLM_BASE_URL=http://127.0.0.1:1234/v1
LLM_API_KEY=lm-studio

# Optional
LLM_CALL_TIMEOUT=90          # seconds to wait for LLM response (default 30)
LLM_CONTEXT_WINDOW=8192
LLM_MAX_TOKENS=400
EMBED_DEVICE=cpu               # cpu | cuda | mps
LUMON_FOLDER=./my_folder
LUMON_PERSIST_DIR=./storage
```

All settings are centralized in `config/settings.py`.

## How it works (brief)

```
Startup
  main.py → uvicorn → lumon.api.app
    → load embedding + reranker models
    → build/load vector index from my_folder/
    → start file watcher + background index worker

Ask a question
  UI POST /ask
    → classify intent (list / QA / summarize / tasks / entities)
    → retrieve: vector search + BM25 → merge (RRF) → rerank
    → expand child chunks to parent passages
    → LLM generates answer with [file, p.N] citations
    → JSON answer + sources back to UI

File change
  upload or watcher detects change
    → IndexWorker queues sync in background
    → re-chunk, re-embed, rebuild BM25, persist
```

For diagrams, retrieval constants, and design rationale, see [ARCHITECTURE.md](ARCHITECTURE.md).  
For a full file-by-file code walkthrough, see [CODEBASE.md](CODEBASE.md).

## Project layout

```
main.py                 Entry point (web server)
config/settings.py      Env vars and defaults
lumon/
  api/                  FastAPI app, routes (/ask, /files, /health, /upload)
  chat/                 Intent routing, memory, ask orchestration
  ingest/               Load files, chunk, index, sync, watcher
  retrieval/            Hybrid search + rerank
  pipeline/             Prompt building, LLM call, entity/task enrich
  models/               Shared schemas (Hit, Source, AskResponse)
  observability/        Structured logging
ui/index.html           Web UI (served at /)
my_folder/              Your documents (created on first run)
storage/                Vector index, BM25, parent map (generated)
```

## API

| Method | Path | Purpose |
|--------|------|---------|
| `GET` | `/health` | Model/index status, doc count, last sync |
| `GET` | `/files` | List indexed files |
| `POST` | `/upload` | Upload a file to `my_folder/` |
| `POST` | `/ask` | Ask a question (`?enrich=true` forces entity/task extraction) |

## Supported file types

PDF, DOCX, TXT, MD, CSV, PPTX, HTML (via LlamaIndex loaders in `lumon/ingest/chunking.py`).

## Tests

```bash
pytest tests/
```

Golden retrieval eval runs CPU-only against a fixture document (no LLM).

## Requirements

- Python 3.10+
- Enough RAM for embedding + reranker models (~1–2 GB on CPU)
- A running OpenAI-compatible LLM server for chat answers
