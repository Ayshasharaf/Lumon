# Lumon — Limitations, Known Issues & Future Work

This document reflects the **current codebase** as of the local-first RAG stack in `lumon/`. For architecture see [ARCHITECTURE.md](ARCHITECTURE.md).

## Code map (where limits are enforced)

| Area | Primary files |
|------|----------------|
| Settings schema & validation | `config/settings_store.py` (`SETTING_DEFS`, `validate_updates`) |
| Env defaults & hidden tuning | `config/settings.py` (`rrf_k`, `rrf_max`, `dedup_similarity_threshold`, `loader_version`) |
| Intent routing | `lumon/chat/router.py` (`classify`, `route`) |
| Memory & follow-ups | `lumon/chat/memory.py` (`ConversationMemory`, `memory_token_limit`) |
| Guardrails | `lumon/chat/guardrails.py` (`is_prompt_injection`, `is_grounded_answer`) |
| Ask orchestration | `lumon/chat/engine.py` (`_list_indexed_files`, `_GATE`, scope → retrieve) |
| Hybrid retrieval | `lumon/retrieval/hybrid.py` (RRF, scope filter, rerank gate, BM25 tokenize) |
| Query normalization | `lumon/retrieval/query.py` (`normalize_retrieval_query`, `search_variants`) |
| Task extraction | `lumon/pipeline/enrich.py` (`extract_tasks`, max 20) |
| LLM prompts & timeout | `lumon/pipeline/prompt.py` (`generate_answer`, `stream_answer`) |
| Upload limits & file types | `lumon/api/routes/files.py` (`_MAX_UPLOAD_MB`, `_ALLOWED_EXT`) |
| Index sync & orphans | `lumon/ingest/indexer.py`, `lumon/ingest/sync.py`, `lumon/ingest/orphans.py` |
| Health / degraded mode | `lumon/api/routes/health.py`, `lumon/chat/engine.py` (`models_loaded`) |
| Chat sessions | `lumon/api/routes/chat.py`, `lumon/db/metadata.py` (`list_sessions(limit=20)`) |

---

## Settings & models

### LLM model (chat generator)

| Behavior | Status |
|----------|--------|
| Persists after save | **Yes** — written to `lumon_settings.json` and loaded on startup via `config/settings.py` → `_apply_saved_overrides()` |
| Dropdown to pick from saved models | **No** — free-text field (`field_type: "text"`) in Settings |
| Auto-discover models from LM Studio / Ollama | **No** — you must type the exact model id (e.g. `llama-3.2-3b-instruct`) |
| History of previously used LLM models | **No** — only the current value is stored |
| Validate model exists before save | **No** — invalid ids fail at query time when the LLM is called |

Relevant code: `config/settings_store.py` (`SettingDef("llm_model", …, "text", …)`), persistence in `apply_to_settings()` → `save_settings()`.

The UI shows **static recommendations** (`LOCAL_RECOMMENDATIONS`) — not a live list from your local server.

### Embedding & reranker models

| Model | UI control | Custom models |
|-------|------------|---------------|
| Embedding | Dropdown (4 fixed HuggingFace ids) | **Not via UI** — validation rejects values outside `options` |
| Reranker | Dropdown (3 fixed ids) | **Not via UI** — same restriction |
| Device (cpu/cuda/mps) | Dropdown | Auto-detect when empty |

Changing embedding model or chunk sizes **requires a full re-index** (`POST /settings/reindex`).

### Hidden retrieval tuning (not in Settings UI)

These exist in `config/settings.py` only (env vars or code edits — not exposed in `SETTING_DEFS`):

| Setting | Default | Effect |
|---------|---------|--------|
| `rrf_k` | 60 | RRF fusion constant |
| `rrf_max` | 24 | Max candidates after RRF merge |
| `dedup_similarity_threshold` | 0.85 | Jaccard dedup before rerank (`hybrid.py` `_TextDeduplicator`) |
| `loader_version` | 5 | Bump clears `storage/` and forces full re-ingest on startup |

---

## Spelling, typos & query understanding

**Lumon does not spell-check queries or suggest corrections** (no “did you mean …?”, no Levenshtein/fuzzy dictionary).

What exists today:

| Mechanism | Helps with | Does *not* fix |
|-----------|------------|----------------|
| BM25 + Porter stemming (`hybrid.py`) | Word variants (`running` / `run`) | Typos (`deadlnie` ≠ `deadline`) |
| Dense vector search (BGE embeddings) | Some paraphrases / near-meaning | Reliable typo correction |
| `compact_alnum()` (`query.py`) | Spacing/punctuation (`meet up` ↔ `meetup`) | Misspelled words |
| `normalize_retrieval_query()` | Conversational wrappers (“what did I say about X” → `X`) | Spelling |
| `search_variants()` | Keyword-only and capitalized variants | Typos |
| Literal term boost | Exact / compact substring matches | Any character-level error |

**Practical effect:** a wrong spelling usually hurts BM25 and literal recall. Vector search *may* still find relevant chunks for small typos, but there is no guarantee. Users should rephrase or fix spelling manually.

Intent routing (`chat/router.py`) is **keyword-based** — typos in trigger phrases (e.g. `summarize` vs `sumarize`) can mis-route or fall back to generic Q&A.

---

## Retrieval & RAG design

| Limitation | Detail |
|------------|--------|
| Single-hop RAG | One retrieve → one generate pass; no agentic re-query or multi-hop reasoning |
| No graph RAG | Flat chunks only; no entity/relationship graph |
| No HyDE | No hypothetical-document expansion |
| No LLM query decomposition | Only rule-based `search_variants()`, not multi-query LLM rewriting |
| Rerank score gate | Hits below `rerank_min_score` (default 0.15) are dropped — can return “couldn't find relevant information” even when weak matches exist |
| Parent dedup | At most one child hit per parent before rerank — may drop useful adjacent passages |
| English-centric sparse search | NLTK English stopwords + Porter stemmer; no multilingual BM25 tuning |
| Scoped search | Filters by file, collection (top-level folder), or tags — no fuzzy filename match |
| Strict scope filter | If scope is set and nothing matches, retrieval returns **empty** — no fallback to global search (`hybrid.py` `_apply_scope` → `scope_filter_no_match`) |
| `source_filter` | Substring match on **basename only** (case-insensitive), not full path |
| Reranker optional at runtime | If CrossEncoder fails to load, health is `degraded` and reranking is skipped (`rerank_skipped`) — weaker ranking, not a hard failure |
| Text dedup before rerank | Near-duplicate chunks (Jaccard ≥ 0.85) are merged — can drop variant phrasing |

---

## Chat, memory & intents

| Limitation | Detail |
|------------|--------|
| Conversational memory | Partial — `ConversationMemory` keeps ~400 tokens + last topic for vague follow-ups only |
| Intent detection | Fixed keyword lists — not ML-based; easy to miss phrasing outside triggers |
| Task extraction | Regex/heuristics (`pipeline/enrich.py`), not LLM — misses non-standard action wording; max 20 items |
| Summarize mode | Resets memory; needs a specific topic or file — won't summarize “everything” in one shot |
| “List files” | Walks `my_folder/` on disk — **not** the SQLite index status; may list files still indexing or not yet embedded |
| Grounding check | Citation regex + filename mention — can false-negative valid paraphrases without `[file, p.N]` |
| Prompt injection guard | Phrase blocklist only — not robust against all jailbreak patterns |
| LLM timeout | Default 30s per call (`llm_call_timeout`) — long answers may hit “model took too long” |
| LLM max tokens | Default **512** (`llm_max_tokens`) — long answers may truncate even when the model supports more |
| Streaming + grounding | Streamed tokens are sent to the client, then the full answer is checked; ungrounded replies are **replaced** with the refusal string at the end (`prompt.py` `stream_answer`) |
| Task mode skips LLM | `ChatMode.STRUCTURED` returns regex-extracted tasks only — no generative summary (`engine.py` `early_answer`) |
| Session memory in prompt | Only ~`memory_token_limit` (default 400) of prior turns via `ChatMemoryBuffer`; topic expansion for vague follow-ups only (`memory.py`) |

---

## Indexing & documents

| Limitation | Detail |
|------------|--------|
| File types | `.pdf`, `.docx`, `.txt`, `.md`, `.csv`, `.pptx`, `.html` — no Excel, images-as-docs, etc. |
| OCR | Optional Tesseract for scanned PDFs — quality depends on scan; must be installed separately |
| Re-index required | Embedding model, chunk sizes, or OCR toggle changes do not retroactively apply |
| Incremental sync | Hash-based; loader version bump can force re-ingest of all files |
| Failed indexing | Retry via Knowledge Base UI/API — no automatic exponential backoff |
| Large corpora | All models load locally; no sharding or distributed index |
| Upload size cap | **50 MB** per file (`files.py` `_MAX_UPLOAD_MB`) — returns HTTP 413 |
| Single indexer thread | `IndexWorker` runs sync under a global lock — one batch at a time, files processed sequentially |
| Full reindex wipes metadata DB | `rebuild_index_from_scratch()` calls `reset_db()` — SQLite file rows cleared before rebuild (`indexer.py`) |
| Orphan vector docs | Failed `delete_ref_doc` leaves stale nodes; surfaced as `orphan_warnings` on `GET /health` (`orphans.py`) |
| Empty / scanned PDFs | Pages with no extractable text become placeholder strings like `[No extractable text on page N]` — indexed as content (`chunking.py`) |
| Optional dependencies | PDFs need `pypdf` (+ `fitz`/PyMuPDF for OCR path); DOCX needs `python-docx`; OCR needs `pytesseract` + Tesseract |
| Watcher debounce | Folder watcher coalesces events but can still queue multiple full syncs on bulk file drops (`sync.py` `FolderHandler`) |

---

## Security & deployment

| Limitation | Detail |
|------------|--------|
| Authentication | **None** — API and UI are open on `127.0.0.1:8000` (configurable host/port) |
| CORS | `allow_origins=["*"]` — fine for local dev, not for exposed deployments |
| Multi-user | Single SQLite DB; no per-user isolation or permissions |
| Secrets | LLM API key stored in plain `lumon_settings.json` (masked in UI only) |
| Network | Documents stay local; HuggingFace models download on first use |

---

## UI

| Limitation | Detail |
|------------|--------|
| No build step | Plain ES modules — no hot module replacement beyond browser refresh |
| Settings grouping | LLM is under “Models”; embedding/reranker live under “Retrieval” — easy to miss |
| No model download progress | First embed/rerank load can take minutes with no dedicated progress UI |
| Session storage | Chat session id in `localStorage` — clearing browser data starts a new session |
| Session list cap | API returns at most **100** sessions; UI default **20** (`chat.py`, `metadata.list_sessions`) |
| Reindex UX | `POST /settings/reindex` is **synchronous** — large corpora block the request until rebuild finishes |
| No ask rate limiting | Concurrent `/ask` and `/ask/stream` requests share one LLM and index — no queue or throttling |

---

## Known issues / quirks

1. **LLM model is text, not dropdown** — saved value persists, but you re-type or edit the field each time you switch; no picker of past models. (`settings_store.py` line 30)
2. **Embedding/reranker cannot be extended in UI** — adding a custom HuggingFace id requires editing `SETTING_DEFS` in code.
3. **Typos are not corrected** — expect weaker or empty retrieval; rephrase the question.
4. **Chat “list files” walks disk, not SQLite status** — the `LIST_FILES` intent uses `engine._list_indexed_files()` (folder walk). The **Knowledge Base** page uses `GET /files`, which merges disk + SQLite status — those two can disagree during failed indexing.
5. **British vs American** — `summarise` is supported in router triggers; arbitrary misspellings are not.
6. **Empty retrieval message** — generic `_GATE` string in `engine.py`; no explanation whether typo, scope filter, or rerank threshold caused it.
7. **Health can be `degraded` while API still works** — missing reranker or embedder sets `degraded` but `/health` still returns HTTP 200.
8. **Task assignee regex is narrow** — only matches `Assigned to: First Last` style names (`enrich.py` `_ASSIGNEE_RE`); misses `@email`, lowercase, or single names.
9. **Multiple stores can drift** — vector index (`storage/`), BM25 pickles, `parents.json`, `tracked_files.json`, and `lumon.db` are updated separately; orphan warnings indicate partial cleanup failures.
10. **Streaming may flash then replace** — user sees streamed tokens, then an ungrounded answer gets swapped for the refusal at stream end.
11. **`loader_version` bump is destructive** — changing `loader_version` in `settings.py` wipes persisted index on next startup without a UI warning.

---

## Future implementation (not built yet)

Prioritized ideas aligned with current architecture and user requests:

### Settings & models
- [ ] **LLM model dropdown** populated from OpenAI-compatible `GET /v1/models` (LM Studio, Ollama)
- [ ] **Persist model history** — store recently used LLM ids in `lumon_settings.json` and show in dropdown
- [ ] **Connection test** on save — ping base URL + model before persisting
- [ ] **Custom embedding/reranker** — allow free-text HuggingFace id with validation, or expandable option list

### Query quality
- [ ] **Spell-check / query correction** — symspell or LLM rewrite pass before retrieval
- [ ] **“Did you mean …?”** when BM25/vector both return empty but fuzzy corpus terms exist
- [ ] **LLM query expansion** — optional HyDE or multi-query decomposition behind a setting
- [ ] **Better empty-state diagnostics** — surface rerank gate, scope filter, and typo hints in debug panel

### RAG & chat
- [ ] **Agentic re-retrieval** — if first pass is weak, reformulate and search again
- [ ] **LLM-based task extraction** — optional mode alongside regex extractor
- [ ] **Stronger conversational memory** — full turn history in prompt within context window budget
- [ ] **ML or LLM intent router** — replace brittle keyword lists

### Indexing & ops
- [ ] **Index status in chat “list files”** — use SQLite/index status like `GET /files`, not folder walk only
- [ ] **More file types** — xlsx, email, images with vision embedder
- [ ] **Background re-index progress** — SSE or polling for long rebuilds; make `POST /settings/reindex` async
- [ ] **Orphan repair job** — reconcile `orphan_warnings` by force-deleting stale docstore entries
- [ ] **Configurable upload limit** — expose `_MAX_UPLOAD_MB` in settings
- [ ] **Parallel indexing** — optional worker pool for large corpora (today: single lock + sequential files)

### API & performance
- [ ] **Expose advanced retrieval knobs** — `rrf_k`, `rrf_max`, `dedup_similarity_threshold` in Settings UI
- [ ] **Ask queue / rate limits** — protect local LLM from concurrent overload
- [ ] **Startup LLM probe** — validate base URL + model before marking health `ready`

### Security (if exposing beyond localhost)
- [ ] API key or session auth
- [ ] Restrict CORS and bind policies
- [ ] Encrypt secrets at rest

---

## Quick answers

**Does it store the model once I add it and let me choose from a dropdown?**  
It **stores** the current LLM model id in `lumon_settings.json` and reloads it on restart. It does **not** offer a dropdown or a list of previously used models — only a text input. Embedding and reranker use fixed dropdowns (not user-extensible in UI).

**When there’s wrong spelling, does it know?**  
**No.** There is no spell-checker or correction step. Stemming and semantic search may help slightly, but typos should be treated as unreliable — users need to fix spelling or rephrase.
