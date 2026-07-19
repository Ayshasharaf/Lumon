# Lumon

Private, local RAG for business documents. Upload files, ask questions, extract tasks — everything runs on your machine. No cloud required.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```env
LLM_MODEL=your-model-id
LLM_BASE_URL=http://127.0.0.1:1234/v1
LLM_API_KEY=lm-studio
```

Start the server:

```bash
python main.py web
```

Open **[http://127.0.0.1:8000](http://127.0.0.1:8000)**

Place documents in `my_folder/` or upload them from the **Knowledge Base** page.

## What it does

```
Upload  → chunk + embed + BM25 index + SQLite metadata
Ask     → route intent → hybrid search → rerank → LLM answer with citations
Tasks   → extract action items from retrieved passages (no LLM)
Chat    → multi-turn sessions persisted in SQLite, streaming responses
```

Lumon combines **hybrid retrieval** (dense vectors + BM25), **RRF fusion**, **cross-encoder reranking**, and **parent–child chunking** (small chunks for search, larger parents for LLM context). See [ARCHITECTURE.md](ARCHITECTURE.md) for the full design.

## Project layout

```
main.py                    Entry point (web server)
config/
  settings.py              Environment configuration (single source of truth)
  settings_store.py        UI-editable settings schema + persistence
lumon/
  api/                     FastAPI app, routes, runtime state
  chat/                    Intent routing, sessions, guardrails, ask orchestration
  db/                      SQLite metadata (files, tags, chat history)
  ingest/                  Load, chunk, index, sync, file watcher
  retrieval/               Hybrid vector + BM25 search, query normalization
  pipeline/                Prompt building, LLM, task extraction
  models/                  Shared Pydantic schemas
  observability/           Structured logging
ui/                        Multi-page web UI (no build step)
my_folder/                 Your documents (gitignored)
storage/                   Vector index + BM25 + parents.json (gitignored)
lumon.db                   SQLite metadata (gitignored)
```

## Web UI

| Page | Purpose |
|------|---------|
| **Chat** | Ask questions, scope by file/collection/tags, streaming answers, session history |
| **Knowledge Base** | Upload, delete, retry indexing, inspect chunks, manage tags |
| **Settings** | LLM, embedding, reranker, chunking, and retrieval tuning |

## Configuration

### Environment (`.env`)

```env
# Required — OpenAI-compatible local LLM (LM Studio, Ollama, etc.)
LLM_MODEL=llama-3.1-8b-instruct
LLM_BASE_URL=http://127.0.0.1:1234/v1
LLM_API_KEY=lm-studio

# Optional paths
LUMON_FOLDER=./my_folder
LUMON_PERSIST_DIR=./storage
LUMON_DB=./lumon.db

# Optional retrieval tuning
VECTOR_TOP_K=20
BM25_TOP_N=30
RERANK_TOP_K=6
RERANK_MIN_SCORE=0.15
LUMON_HOST=127.0.0.1
LUMON_PORT=8000

# Optional OCR for scanned PDFs (requires Tesseract)
OCR_ENABLED=false
OCR_LANG=eng
```

Most settings can also be changed at runtime from the **Settings** page. Values are saved to `lumon_settings.json` (gitignored).

### Supported file types

`.pdf`, `.docx`, `.txt`, `.md`, `.csv`, `.pptx`, `.html`

## API

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/health` | Status, doc count, indexing state |
| GET | `/files` | List indexed files with metadata |
| POST | `/upload` | Upload a document |
| DELETE | `/files/{path}` | Remove a document |
| POST | `/files/{path}/retry` | Re-queue failed indexing |
| PATCH | `/files/{path}/tags` | Set file tags |
| GET | `/files/{path}/chunks` | Inspect parent/child chunks |
| GET | `/collections` | List document collections |
| POST | `/ask` | Ask a question |
| POST | `/ask/stream` | Ask with SSE streaming |
| GET | `/chat/sessions` | List chat sessions |
| GET | `/chat/{id}` | Get session messages |
| DELETE | `/chat/{id}` | Delete a session |
| GET | `/chat/{id}/export` | Export session (md or json) |
| GET | `/settings` | Get settings schema + values |
| PATCH | `/settings` | Update runtime settings |
| POST | `/settings/reindex` | Full index rebuild |

### Example: ask

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the main deadlines?", "session_id": "demo-1"}'
```

Query params: `?enrich=true` forces task extraction; `?debug=false` omits retrieval debug hits.

## Tests

```bash
pytest tests/
```

## Docker

```bash
docker build -t lumon .
docker run -p 8000:8000 -v $(pwd)/my_folder:/app/my_folder lumon
```

## Documentation

| Doc | Contents |
|-----|----------|
| [ARCHITECTURE.md](ARCHITECTURE.md) | RAG design, code flow, component map, data stores |
| [CODEBASE.md](CODEBASE.md) | File-by-file guide for contributors |
| [LIMITATIONS.md](LIMITATIONS.md) | Current limits, known issues, spelling/model behavior, future work |

## Local-first stack

| Layer | Default |
|-------|---------|
| Embeddings | `BAAI/bge-base-en-v1.5` (HuggingFace, local) |
| Reranker | `BAAI/bge-reranker-base` |
| Sparse search | BM25 + NLTK stemming |
| Generator | Any OpenAI-compatible chat API |
| Metadata | SQLite (`lumon.db`) |
| Vector store | LlamaIndex persist dir (`storage/`) |
