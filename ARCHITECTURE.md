# LocalLens — How It Works (visual guide)

> **In one sentence:** You drop files in a folder → the app turns them into searchable “meaning maps” → your questions pull the best matching pieces → a **local AI** answers using only those pieces.

---

## At a glance

```
  YOU                         LOCAL LENS                         YOUR PC
  ---                         ----------                         -------

  "What's in my               ┌─────────────┐
   Korea doc?"        ──────► │  my_folder/ │  ◄── PDFs, TXT, etc.
                              └──────┬──────┘
                                     │ read & chunk
                                     ▼
                              ┌─────────────┐
                              │  ./storage  │  ◄── vector index (searchable)
                              └──────┬──────┘
                                     │ find similar text
                                     ▼
                              ┌─────────────┐
                              │ Local LLM   │  ◄── LM Studio / .env
                              │ (optional)  │
                              └──────┬──────┘
                                     │
  answer + sources         ◄───────┘
```

| Piece | Plain English | Folder / file |
|-------|---------------|---------------|
| Your documents | Files you want to chat with | `my_folder/` |
| The “brain’s index cards” | Searchable chunks + embeddings | `./storage/` |
| Change tracker | “Did this file change?” | `tracked_files.json` |
| The chat brain | Routes questions + calls AI | `app/chat.py` |
| The librarian | Loads, chunks, indexes files | `app/indexer.py` |

---

## What is this called?

```
┌──────────────────────────────────────────────────────────────────┐
│  RAG  =  Retrieval-Augmented Generation                          │
│                                                                  │
│   RETRIEVE          +         AUGMENT          +      GENERATE   │
│   (search docs)               (attach to prompt)      (AI reply) │
└──────────────────────────────────────────────────────────────────┘
```

| Buzzword | Think of it as… |
|----------|-----------------|
| **RAG** | Google your own files, then ask AI to answer using only those hits |
| **Vector index** | A search index that understands *meaning*, not just exact words |
| **Embedding** | Turning a sentence into numbers so “similar ideas” sit close together |
| **Chunk** | A small slice of a long document (easier to search than whole PDFs) |
| **Semantic search** | “Find stuff about scholarships” even if the doc never says that word |
| **Context chat** | Every question: search first → paste best chunks → then ask the LLM |
| **Retrieval-only** | Search only — no AI write-up (fast) |

---

## Part 1 — When you add a file

**What happens:** file → text → small pieces → numbers → saved index.

```mermaid
flowchart LR
    A["my_folder<br/>new file"] --> B["Read text<br/>loaders.py"]
    B --> C["Split into chunks<br/>~256 chars"]
    C --> D["Embed each chunk<br/>MiniLM model"]
    D --> E["Save to<br/>./storage"]
```

```
  my_folder/report.pdf
        │
        │  ① READ          loaders.py  (PDF → plain text)
        ▼
  "Korea University offers..."
        │
        │  ② CHOP           SentenceSplitter
        ▼
  [chunk 1] [chunk 2] [chunk 3] ...
        │
        │  ③ NUMBER-IZE     embedding model (meaning → vector)
        ▼
  ./storage/  ←────────────  saved for fast search later
        │
        │  ④ REMEMBER HASH  tracked_files.json
        ▼
  "report.pdf hasn't changed" → skip re-index next time
```

**Auto-refresh:** `watcher.py` notices new/changed files → runs `sync_new_files()` → only changed files get re-indexed.

```
  File saved in my_folder/
           │
           │  (2 sec debounce)
           ▼
  sync_new_files()  ──►  insert new chunks  ──►  persist ./storage
```

---

## Part 2 — When you ask a question

**The router:** `ask()` in `chat.py` picks the **cheapest** path that still makes sense.

```
                         YOUR QUESTION
                              │
              ┌───────────────┼───────────────┐
              │               │               │
              ▼               ▼               ▼
        ┌──────────┐   ┌──────────┐   ┌──────────────┐
        │ PATH A   │   │ PATH B   │   │ PATH C       │
        │ List /   │   │ "Which   │   │ Normal Q&A   │
        │ catalog  │   │  file    │   │              │
        │          │   │  about   │   │              │
        │          │   │  X?"     │   │              │
        └────┬─────┘   └────┬─────┘   └──────┬───────┘
             │              │                │
             │              │                │
        scan folder    vector search     vector search
        on disk        ONLY              + LOCAL LLM
             │              │                │
             ▼              ▼                ▼
        file names      ranked            full answer
        (no AI)         snippets          + sources
                        (no AI)
```

### Path comparison

| | Path A — Catalog | Path B — Find doc | Path C — Full RAG |
|---|------------------|-------------------|-------------------|
| **You ask** | “What files do you have?” | “Do I have a file about Korea?” | “What are the eligibility rules?” |
| **Uses index?** | No | Yes | Yes |
| **Uses LLM?** | No | No | Yes |
| **Speed** | Instant | Fast | Slower (GPU) |
| **Example output** | Bullet list of filenames | Snippets + similarity scores | Natural language answer |

```mermaid
flowchart TD
    Q([You ask a question]) --> A{About listing<br/>all files?}
    A -->|yes| P1[Scan my_folder/]
    A -->|no| B{About which<br/>file matches a topic?}
    B -->|yes| P2[Vector search only]
    B -->|no| P3[Search + Local LLM]
    P1 --> R1([File list])
    P2 --> R2([Ranked snippets])
    P3 --> R3([AI answer + sources])
```

---

## Part 3 — Full RAG (Path C) step by step

This is the default for real questions.

```
  Step 1   EMBED YOUR QUESTION
           "What are the requirements?"  →  [0.12, -0.44, ...]

  Step 2   SEARCH ./storage
           Find top K chunks that "feel" closest in meaning
           (SIMILARITY_TOP_K, default 2)

  Step 3   BUILD PROMPT
           ┌─────────────────────────────────────┐
           │ System: "Use ONLY this context…"   │
           │ Context: [chunk from doc A]         │
           │          [chunk from doc B]         │
           │ Memory:  last few chat turns        │
           │ User:    your question              │
           └─────────────────────────────────────┘

  Step 4   LOCAL LLM (LM Studio via .env)
           Writes a short answer citing your files

  Step 5   RETURN
           answer text  +  source filenames + scores
```

```mermaid
sequenceDiagram
    autonumber
    participant You
    participant Chat as chat.py
    participant Index as ./storage
    participant LLM as Local LLM

    You->>Chat: question
    Chat->>Index: similarity search
    Index-->>Chat: best chunks
    Chat->>LLM: chunks + question + memory
    LLM-->>Chat: answer
    Chat-->>You: answer + which files were used
```

**Built by** `build_chat_engine()`:

- `ChatMemoryBuffer` — remembers recent turns
- `chat_mode="context"` — always retrieves before answering
- System prompt — “LocalLens”, docs only, keep it short

---

## Part 4 — How the app starts

```
  python main.py web     OR     python main.py cli
              │                        │
              └────────────┬───────────┘
                           ▼
              ┌────────────────────────┐
              │ load_or_create_index() │  load ./storage or build new
              └───────────┬────────────┘
                          ▼
              ┌────────────────────────┐
              │ sync_new_files()     │  index anything new/changed
              └───────────┬────────────┘
                          ▼
              ┌────────────────────────┐
              │ build_chat_engine()  │  ready to chat
              └───────────┬────────────┘
                          ▼
              ┌────────────────────────┐
              │ start_watcher()      │  watch my_folder/ forever
              └───────────┬────────────┘
                          ▼
              ┌────────────────────────┐
              │ Web UI :8000         │  or CLI input loop
              │ POST /ask            │
              └────────────────────────┘
```

### File map (who does what)

```
ChatFolder/
│
├── my_folder/          ← YOU put documents here
├── storage/            ← machine-readable search index
├── tracked_files.json  ← which files already indexed
│
├── main.py             ← entry: web or cli
├── cli.py              ← terminal chat
│
└── app/
    ├── loaders.py      ← file → text
    ├── indexer.py      ← chunk + embed + save
    ├── watcher.py      ← auto re-index on changes
    ├── chat.py         ← route question + RAG
    └── api.py          ← HTTP: /ask, /upload, /files
```

---

## Settings that matter (`.env`)

```
  LLM side                         Search side
  ─────────                        ───────────
  LLM_BASE_URL      ──┐            SIMILARITY_TOP_K  (how many chunks)
  LLM_MODEL           ├── AI       MEMORY_TOKEN_LIMIT (chat history)
  LLM_MAX_TOKENS    ──┘            CHUNK_SIZE / CHUNK_OVERLAP

  EMBED_DEVICE        cpu | cuda | mps
  EMBED_BATCH_SIZE    speed vs memory
```

| If you want… | Tweak… |
|--------------|--------|
| Faster replies | Lower `LLM_MAX_TOKENS`; use Path B phrasing for “which file…” |
| More context per answer | Raise `SIMILARITY_TOP_K` (slightly slower) |
| Better PDF recall | Smaller `CHUNK_SIZE` or more overlap |
| GPU embeddings | `EMBED_DEVICE=cuda` |

---

## Cheat sheet

```
  ADD DOCS     →  drop in my_folder/  (or POST /upload)
  ASK          →  POST /ask  or CLI
  LIST FILES   →  "what files do you have?"     →  Path A
  FIND TOPIC   →  "any file about scholarships?" →  Path B
  DEEP Q&A     →  "summarize the requirements"   →  Path C (RAG)
```

**Remember:** LocalLens is **private RAG** — your files stay on your machine; the AI only sees retrieved chunks, not the whole internet.
