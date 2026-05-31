"""
chat.py — orchestrator. Wires intent → memory → retrieval → enrichment → context → LLM.

This file should stay thin. Business logic lives in:
  intent.py      classify question
  memory.py      query expansion + chat history
  retriever.py   hybrid BM25 + vector + dedup + reranker
  enrichment.py  confidence, entities, tasks
  context.py     prompt context + source citations
"""
import os

from llama_index.core import Settings
from llama_index.core.llms import ChatMessage, MessageRole

from app.context import build_context, build_sources
from app.enrichment import (
    EnrichmentResult,
    enrich_hits,
    format_entities_answer,
    format_tasks_answer,
)
from app.intent import Intent, classify, extract_summary_topic
from app.memory import ConversationMemory
from app.retriever import HybridRetriever

FOLDER = "./my_folder"

# ── Prompts ───────────────────────────────────────────────────────────────────
_PROMPTS = {
    Intent.QA: (
        "You are Lumon, a private document assistant. "
        "Use ONLY the passages below to answer. "
        "Cite every claim as [filename, p.N]. "
        "If the answer is not in the passages say: "
        "'This information is not in your documents.' "
        "Be concise. Do not repeat the passages verbatim."
    ),
    Intent.LOCATE_DOC: (
        "You are Lumon. The user wants to know which file(s) contain a topic. "
        "For each matching file list: filename, page number, 1-2 sentences of content. "
        "One file per line. Skip files with no relevant content. "
        "If nothing matches say: 'None of your documents mention this topic.'"
    ),
    Intent.SUMMARIZE: (
        "You are Lumon. Summarise ONLY what the passages below say about the topic. "
        "Structure your answer in 3-5 bullet points. "
        "Cite each point as [filename, p.N]. "
        "Do not add outside knowledge."
    ),
}

_GATE = (
    "I couldn't find relevant information in your files about that. "
    "Try rephrasing, or add the document to my_folder/."
)

_NO_DOCS = "No files indexed yet."

# ── Module-level singletons (created once at startup) ─────────────────────────
_memory:    ConversationMemory | None = None
_retriever: HybridRetriever    | None = None


# ── Public setup API ──────────────────────────────────────────────────────────
def build_chat_engine(index):
    """
    Initialise singletons. Returns a dummy engine object for API compatibility.
    The index is not used here but kept so api.py doesn't need changes.
    """
    global _memory, _retriever
    _memory    = ConversationMemory()
    _retriever = HybridRetriever()
    return object()   # placeholder — ask() uses module globals, not this


# ── Internal LLM call ─────────────────────────────────────────────────────────
def _llm(question: str, context: str, system: str) -> str:
    msgs = [ChatMessage(role=MessageRole.SYSTEM, content=system)]
    if _memory:
        msgs.extend(_memory.history())

    msgs.append(ChatMessage(
        role=MessageRole.USER,
        content=f"Passages from your documents:\n\n{context}\n\n---\nQuestion: {question}",
    ))

    raw  = Settings.llm.chat(msgs)
    text = str(raw.message.content if hasattr(raw, "message") else raw)

    for tok in (
        "<|begin_of_text|>", "<|end_of_text|>", "<|eot_id|>",
        "<|start_header_id|>", "<|end_header_id|>",
        "<|im_start|>", "<|im_end|>",
    ):
        text = text.replace(tok, "")

    text = text.strip()
    if _memory:
        _memory.add_turn(question, text)
    return text


def _retrieve_and_enrich(index, query: str) -> EnrichmentResult:
    hits = _retriever.retrieve(index, query)
    return enrich_hits(query, hits)


# ── Core retrieve-and-answer helper ──────────────────────────────────────────
def _answer(
    index,
    query: str,
    intent: Intent,
) -> tuple[str, list, dict]:
    enriched = _retrieve_and_enrich(index, query)
    if not enriched.hits:
        return _GATE, [], enriched.as_metadata()

    context = build_context(enriched.hits)
    answer  = _llm(query, context, _PROMPTS[intent]) or (
        "Empty response from the model. Try a shorter question."
    )
    return answer, build_sources(enriched.hits), enriched.as_metadata()


def _answer_structured(
    index,
    query: str,
    formatter,
) -> tuple[str, list, dict]:
    """Retrieve, enrich, return formatted text (no LLM)."""
    enriched = _retrieve_and_enrich(index, query)
    if not enriched.hits:
        return _GATE, [], enriched.as_metadata()
    answer = formatter(enriched)
    if _memory:
        _memory.add_turn(query, answer)
    return answer, build_sources(enriched.hits), enriched.as_metadata()


# ── Main entry point ──────────────────────────────────────────────────────────
def ask(engine, index, question: str) -> tuple[str, list, dict]:
    """Route question → retrieval → enrichment → response + metadata."""
    del engine  # unused; kept for api.py compatibility

    intent = classify(question)

    # ── Path A: list files ────────────────────────────────────────────────────
    if intent == Intent.LIST_FILES:
        found = [
            fname for _, _, fnames in os.walk(FOLDER)
            for fname in fnames if not fname.startswith(".")
        ]
        if found:
            body = f"I have {len(found)} file(s) indexed:\n" + "\n".join(f"• {fn}" for fn in found)
            return body, [], {}
        return _NO_DOCS, [], {}

    # ── Path B: summarize ─────────────────────────────────────────────────────
    if intent == Intent.SUMMARIZE:
        topic = extract_summary_topic(question)
        if not topic:
            found = [
                fname for _, _, fnames in os.walk(FOLDER)
                for fname in fnames if not fname.startswith(".")
            ]
            if found:
                hint = (
                    f"I have {len(found)} document(s). "
                    "Ask me to summarise a specific file or topic."
                )
                return hint, [], {}
            return _NO_DOCS, [], {}
        _memory.update(topic)
        return _answer(index, question, Intent.SUMMARIZE)

    # ── Path C: tasks (structured, no LLM) ────────────────────────────────────
    if intent == Intent.TASKS:
        expanded = _memory.expand_query(question)
        _memory.update(question)
        return _answer_structured(
            index,
            expanded,
            lambda e: format_tasks_answer(e.tasks),
        )

    # ── Path D: entities (structured, no LLM) ─────────────────────────────────
    if intent == Intent.ENTITIES:
        expanded = _memory.expand_query(question)
        _memory.update(question)
        return _answer_structured(
            index,
            expanded,
            lambda e: format_entities_answer(e.entities),
        )

    # ── Path E: locate doc ────────────────────────────────────────────────────
    if intent == Intent.LOCATE_DOC:
        expanded = _memory.expand_query(question)
        _memory.update(question)
        return _answer(index, expanded, Intent.LOCATE_DOC)

    # ── Path F: normal Q&A ────────────────────────────────────────────────────
    expanded = _memory.expand_query(question)
    _memory.update(question)
    return _answer(index, expanded, Intent.QA)
