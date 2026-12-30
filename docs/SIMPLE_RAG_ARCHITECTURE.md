# Simple RAG architecture for Lumon

Target: private, local, one-corpus document Q&A with citations. LlamaIndex stays for ingest, embeddings, and `OpenAILike`. Query path stays custom. No new framework.

---

## 1. Verdict

Lumon should be **classic hybrid RAG**: keyword intent → cheap query prep → **one** `HybridRetriever.retrieve` → parent expansion → **one** grounded generate.

The corpus is a single local folder with file/collection/tag filters. That is Microsoft’s “standard RAG” case (one search against one index), not agentic RAG across heterogeneous sources.

**Keep** `lumon/retrieval/hybrid.py` as the only search implementation. Wrap it as a function the orchestrator calls; do not switch to `index.as_query_engine()`.

**One query-improvement path:** deterministic prep on every ask (session expand + spellcheck + `retrieval/query.py` normalize). **At most one** extra hop: if hits are empty or weak, rewrite once and retrieve once.

Tools run only when the user names **two or more files**, uses compare language, or hits LIST/TASKS intents. Those calls are **code**, not a ReAct planner on a 3B–8B model.

Delete overlapping LLM loops (intent LLM, multi-query, agent eval, tool planner, always-on rewrite). Happy-path QA = **0–1 prep LLM (none) + 1 retrieve + 1 generate**.

---

## 2. What others do

| Project / stack | Retrieve | Agent? | What they don’t build | Lesson for Lumon |
|-----------------|----------|--------|------------------------|------------------|
| [LlamaIndex QueryFusionRetriever](https://developers.llamaindex.ai/python/framework/integrations/retrievers/reciprocal_rerank_fusion/) | Vector + BM25, RRF (`mode="reciprocal_rerank"`). Default `num_queries=4`; docs say set to **1** to disable LLM query gen. | No | Scope filters, citation UX, empty-hit copy | Fusion is retrieval math. Multi-query is optional tax. Lumon already has RRF + literal + rerank. |
| [LlamaIndex fusion from scratch](https://developers.llamaindex.ai/python/examples/low_level/fusion_retriever/) | LLM query gen × N retrievers, then fuse | No | Product routing | Their “advanced” retriever is exactly the extra LLM hops we should **not** run on every ask. |
| [LlamaIndex SentenceTransformerRerank](https://developers.llamaindex.ai/python/examples/node_postprocessor/sentencetransformerrerank/) / [node postprocessors](https://developers.llamaindex.ai/python/framework/module_guides/querying/node_postprocessors/node_postprocessors/) | Vector retrieve, then cross-encoder postprocessor on `as_query_engine` | No | File/collection/tag scope, BM25, empty-hit hints | Rerank is a postprocessor. Lumon’s CrossEncoder already does this; swapping to query engine **loses** scope + citations + empty UX. |
| [LlamaIndex parent/child RecursiveRetriever](https://developers.llamaindex.ai/python/framework/integrations/retrievers/recurisve_retriever_nodes_braintrust/) | Search small nodes, expand to parents | No | Hybrid BM25 | Same pattern Lumon already implements in ingest + `prompt.py`. Keep it. |
| [LlamaIndex ReActAgent / FunctionTool](https://developers.llamaindex.ai/python/examples/agent/react_agent/) | Tools chosen by the model; [FunctionAgent vs ReAct](https://jacar.es/en/building-agents-with-llamaindex/) — FunctionAgent needs native tool-calling; ReAct is text I/O for Ollama | Yes, every turn | Grounded citations unless you add them | Local 3B–8B ReAct is brittle. Do not wrap Lumon in `ReActAgent`. |
| [Haystack hybrid tutorial](https://github.com/deepset-ai/haystack-tutorials/blob/main/tutorials/33_Hybrid_Retrieval.ipynb) + [`DocumentJoiner` RRF](https://docs.haystack.deepset.ai/docs/documentjoiner) | BM25 + embedding → join (RRF) → `bge-reranker-base` → generate | No | Second agent framework | Same pipeline as `hybrid.py`. Custom RRF is not a defect; Haystack’s joiner is the same algorithm. Do not add Haystack. |
| [Microsoft Azure RAG overview](https://learn.microsoft.com/en-us/azure/search/retrieval-augmented-generation-overview?tabs=docs) | Classic: hybrid + semantic rank, **single query**, app owns LLM. Agentic: query planning, parallel subqueries, multi-source | Agentic only for complex / multi-source | Graph, extra frameworks for classic | Classic RAG = “simpler, faster, fewer failure points.” Lumon is classic. |
| [Microsoft agentic RAG architecture](https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/rag/rag-agentic) | **Wrap existing hybrid search as a tool**; 3–5 chunks; cap iterations; stop instructions | Yes, when multi-hop / multi-source / decompose | Action APIs, extra indexes | “If a single search against a single index resolves it, standard RAG is the better fit.” Expose `HybridRetriever`, don’t replace it. |
| [Anthropic search-result citations](https://docs.anthropic.com/en/docs/build-with-claude/search-results) | App retrieves; model cites returned blocks. Optional tool that returns search results | Optional; they also `tool_choice` force retrieve | Local hybrid stack | Grounding is retrieve-then-cite, not an agent graph. Lumon already does this in `prompt.py`. |
| [OpenAI file_search](https://platform.openai.com/docs/guides/tools-file-search) | Managed chunk/embed/retrieve as one tool | Hosted agent loop | Local disk, custom BM25, scope UI | Cloud convenience. Lumon must own retrieval for privacy and citations. |
| [PrivateGPT](https://github.com/zylon-ai/private-gpt) | Local OpenAI-compat + retrieval + citations | Growing: agentic RAG, MCP, web tools, SQL | Small surface | Warning example: API layer that accretes tools. Lumon should shrink, not copy. |
| [gwyer/hybrid-rag-project](https://github.com/gwyer/hybrid-rag-project) | Chroma + BM25 + RRF + Ollama | No | Agentic loops, query rewrite stacks | Small local apps ship retrieve→fuse→generate. |
| [chirag127/rag-lens](https://github.com/chirag127/rag-lens) | LanceDB + BM25 + RRF + cross-encoder; FastAPI `/search` `/answer` | No | Intent routers, ReAct | Production-shaped local hybrid is a **service**, not an agent. |
| [Steven Foerster hybrid + rerank](https://stevenfoerster.com/tutorials/hybrid-search-and-reranking-for-rag/) | Dense top-50 + BM25 top-50 → RRF top-20 → cross-encoder top-3 → LLM | No | Score-blend α (they warn against it) | Matches Lumon. RRF not α-blend. |
| LangGraph vs linear RAG ([comparison](https://www.digitalapplied.com/blog/langchain-vs-langgraph-comparison-2026), [hot take](https://johal.in/hot-take-langgraph-02-is-overcomplicated-simple-rag)) | Whatever you put in nodes | Graph if you use it | Net code reduction for linear RAG | Adding LangGraph would **increase** LOC. Out. |

Consensus: **hybrid + RRF + cross-encoder + one generate** is the 2025–2026 local product. Agents wrap that retriever for multi-source or compare queries — they do not sit in front of every FAQ.

---

## 3. Target architecture

```mermaid
flowchart TD
    Q[User question] --> G{Guardrails}
    G -->|injection| Refuse[Refuse]
    G --> R[Keyword route — router.py]
    R -->|LIST| L[list_files — no LLM]
    R -->|QA / SUMMARIZE / TASKS / DRAFT| P[Prep: memory expand + spellcheck + normalize]
    P --> C{Hard path?}
    C -->|no| S[search: HybridRetriever once]
    C -->|yes: 2+ files or compare| F[search_file per named file — merge]
    S --> W{Hits empty or weak?}
    F --> W
    W -->|yes, once| RW[One rewrite + one search]
    W -->|no| X[Parent expand + citations]
    RW --> X
    X -->|TASKS intent| T[extract_tasks on hits]
    X --> GEN[One grounded generate]
    T --> GEN
    GEN --> A[Answer + sources]
```

Happy path never enters the rewrite box or per-file loop.

---

## 4. Keep vs delete vs replace

| Path | Verdict | Why |
|------|---------|-----|
| `lumon/retrieval/hybrid.py` | **Keep** | Product core: vector + BM25 + literal + RRF + scope + CrossEncoder. Not replaceable by `as_query_engine()` without losing filters and empty-hit stats. |
| `lumon/retrieval/query.py` | **Keep** | Cheap variants, literal match, instruction-query focus. No LLM. |
| `lumon/retrieval/spellcheck.py` | **Keep** (prep only) | The **one** always-on query-improvement path. Corpus vocab + optional pyspellchecker. No extra LLM. Empty-hit “did you mean” stays. |
| `lumon/chat/router.py` | **Keep** | Deterministic LIST / SUMMARIZE / TASKS / QA. Fast and reliable on small models. |
| `lumon/chat/engine.py` | **Replace internals** | Keep `ask` / `stream_ask` / `RetrievalContext`. Delete `_retrieve_with_retry` kitchen sink: no multi-query batch, no `run_agentic_loop`, no `run_tool_agent` fallback. Orchestrate the flowchart above. |
| `lumon/chat/sessions.py`, `lumon/chat/memory.py` | **Keep** | Follow-up expansion without an LLM rewrite. |
| `lumon/pipeline/prompt.py` | **Keep** | Parent chunks, citations, grounding. |
| `lumon/pipeline/enrich.py` | **Keep** regex extract; LLM extract stays **off** (`llm_task_extraction_enabled` already defaults false) | TASKS is a post-retrieve function, not a planner tool. |
| `lumon/pipeline/draft.py` | **Keep** | Prompt flavor after retrieve, not a tool. |
| `lumon/pipeline/llm_probe.py` | **Keep** | Settings connectivity, not ask-path. |
| `lumon/chat/guardrails.py` | **Keep** | Injection + grounding. |
| `lumon/ingest/*`, `lumon/db/*`, `ui/*` | **Keep** | Out of scope. No ingest/UI rewrite. |
| `lumon/chat/llm_router.py` | **Delete** | Extra LLM round-trip before search. Duplicates `router.py`. Local models misclassify. |
| `lumon/chat/agent.py` | **Delete** | SUFFICIENT/SEARCH eval on every ask when enabled. Same job as one weak-hit retry, more LLM, worse JSON. |
| `lumon/pipeline/query_rewrite.py` | **Replace** | Drop `expand_search_queries` and always-on `rewrite_for_search`. Keep a **retry-only** rewrite (or inline 40 lines in engine). |
| `lumon/chat/tools_agent.py` | **Delete** after folding seed behavior | FILE-per-name seed is the useful part. The ReAct `SEARCH/FILE/LIST/TASKS/FINISH` planner is the brittle part. Move deterministic multi-file retrieve into `engine.py`. |
| `lumon/chat/cross_memory.py` | **Delete or default off** | Extra embed on every ask; contaminates search with other sessions. Session memory is enough. |
| `config/settings.py`, `config/settings_store.py`, `ui/pages/settings.js` | **Replace flags** | Remove or default-false: `query_rewrite_enabled`, `multi_query_enabled`, `llm_intent_router_enabled`, `agentic_retrieval_enabled`, `agentic_tools_enabled`, `reretrieval` as a separate named loop (retry becomes the only extra hop). Keep `spellcheck_enabled`. |
| Tests `test_tier3.py`, tool-agent tests | **Replace** | Cover deterministic compare (two filenames → two scoped retrieves) and weak-hit single retry. |

---

## 5. Happy path vs hard path

**Happy path (single-shot RAG)** — typical “what’s the deadline in the Q3 notes?”

1. Keyword route → QA (or SUMMARIZE with a topic).
2. Memory expand + spellcheck + normalize. **No rewrite LLM. No multi-query.**
3. One `HybridRetriever.retrieve` with UI scope (file / collection / tags).
4. If hits exist and best rerank score is usable → parents → one generate with citations.
5. Empty hits → empty copy + hints + optional “did you mean”. **No generate from nothing.**

**Hard path (tools in code, cap 2 retrieve waves)**

| Trigger | What runs |
|---------|-----------|
| LIST triggers (`router.py`) | `list_files` only. No retrieve, no LLM. |
| Two or more `*.pdf|docx|…` in the question, or compare language (`versus`, `difference between`, …) | `search_file` per named file (max 3), merge hits, then generate. **No planner LLM.** |
| TASKS intent | One `search` (or scoped), then `extract_tasks` on those hits, then structured or generated answer. |
| First retrieve empty **or** best score &lt; `rerank_min_score` | One rewrite + one `search`. Stop. |
| Compound “list files and …” | LIST answer **or** search — not a tool graph. Prefer search if the rest of the sentence is a content question; otherwise list. |

Scope fallback (scoped empty → search all) may stay as a **non-LLM** retrieve option, with a clear UI note. It is not a third query-improvement path.

---

## 6. Tool list (max 4)

These are functions `engine.py` calls. They are **not** dumped into a ReAct prompt on the happy path.

| Name | When called | Returns |
|------|-------------|---------|
| `search` | Default QA/summary after prep; also the weak-hit retry | `list[Hit]` from `HybridRetriever` (scope applied) |
| `search_file` | Hard path: named file or compare | `list[Hit]` for that `source_filter` |
| `list_files` | LIST intent | Sorted relative paths |
| `extract_tasks` | TASKS intent after hits exist | Task objects + method (`regex` / optional LLM if user turns it on) |

No web search, no email, no generic `code` tool, no `FINISH` token protocol.

---

## 7. What we will not build

- LangGraph, LlamaIndex `ReActAgent` / `FunctionAgent` / AgentWorkflow, smolagents, Haystack as a second stack
- HyDE by default, graph RAG, multi-user SaaS
- Web search, send-email, MCP tool hosts, SQL agents
- Always-on multi-query, always-on rewrite, LLM intent classification, agentic “is this enough?” eval
- Replacing hybrid retrieval with `index.as_query_engine()`
- Ingest or UI rewrite
- More than four tools or a planner that invents filenames

One sentence on “later”: if a hosted model with reliable tool-calling is ever the default, wrap the **same** four functions — do not add a graph.

---

## 8. Migration (smallest diff first)

1. **This week — turn the kitchen sink off.** Default `query_rewrite_enabled`, `multi_query_enabled`, `llm_intent_router_enabled`, `agentic_retrieval_enabled`, `agentic_tools_enabled` to **false**. Route `engine.py` through `router.route_keywords` (or stop importing `llm_router.route`). Happy path becomes retrieve + generate immediately. Measure latency and empty-hit rate on a few real questions.

2. **Delete dead loops from the ask path.** Remove `run_agentic_loop` and `expand_search_queries` from `_retrieve_with_retry`. Keep a single weak/empty retry that calls `rewrite_for_search(..., reason="retry")` once. Stop calling `run_tool_agent` except for the deterministic filename seed (inline it).

3. **Delete files.** `lumon/chat/agent.py`, `lumon/chat/llm_router.py`. Collapse `tools_agent.py` into `extract_filenames` + `should_compare` helpers in `engine.py` or a 50-line `lumon/chat/hard_path.py`. Shrink `query_rewrite.py` to retry-only or inline it.

4. **Settings + stream stages.** Drop Settings toggles and `stream_ask` stages for spell-check-as-theatre, “Preparing search query”, “agentic”. One search stage, then generate. Keep spellcheck work, not the extra SSE label unless it actually runs a long job.

5. **Tests.** Replace tier-3 agent tests with: (a) two filenames → two scoped retrieves, (b) weak hits → exactly one retry, (c) LIST still skips RAG. Do not add framework tests.

---

## 9. Success bar

- Typical QA (`debug.query`): **one** search query, **no** `multi_queries`, **no** `agent_steps`, **no** `tool_steps`, **retried=false**.
- LLM calls on that ask: **1** (generate). Spellcheck/normalize do not count. Retry path: **2** (rewrite + generate) and **2** retrieves max.
- Compare / two files: **N** scoped retrieves (N≤3), **1** generate, **0** planner LLM.
- `engine.py` ask orchestration drops the dual path `if use_tools` / `_retrieve_with_retry` agent+multi-query+retry. Aim to **delete** `agent.py` + `llm_router.py` + most of `tools_agent.py` (~400+ LOC) rather than wrap them.
- Citations, file/collection/tag scope, and empty-hit UX stay equal or better (spellcheck “did you mean” still shows).
- No new dependencies. LlamaIndex usage stays ingest + embed + `OpenAILike` + memory buffer.

If two designs work, the one with fewer LLM calls on the happy path wins. This one wins.
