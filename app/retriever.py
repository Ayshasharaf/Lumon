"""
retriever.py — hybrid retrieval pipeline (vector + BM25 → RRF → dedup → reranker).

Key design decisions:
  - BM25 index and corpus are loaded ONCE at startup (not per query)
  - CrossEncoder reranker is loaded ONCE at startup (no cold-start penalty)
  - Pure retrieval: no LLM calls, no I/O side-effects
  - Returns a list of Hit dicts for context.py to consume
"""
import hashlib
import math
import os
import pickle
from dataclasses import dataclass, field
from typing import Any

from llama_index.core.schema import TextNode

from app.deduplication import ResultDeduplicator
from app.indexer import BM25_CORPUS_FILE, BM25_INDEX_FILE


# ── Tuning constants ──────────────────────────────────────────────────────────
_VECTOR_TOP_K = 10
_BM25_TOP_K   = 10
_RRF_K        = 60
_RRF_MAX      = 15
_RERANK_TOP_K = 3
_THRESHOLD    = 0.30


# ── BM25 tokenizer ────────────────────────────────────────────────────────────
# Uses NLTK stemming + stopwords if available; falls back to simple split.
def _make_tokenizer():
    try:
        from nltk.stem import PorterStemmer
        from nltk.corpus import stopwords
        import nltk
        nltk.download("stopwords", quiet=True)
        _stemmer = PorterStemmer()
        _stops   = set(stopwords.words("english"))

        def _tokenize(text: str) -> list[str]:
            return [
                _stemmer.stem(w)
                for w in text.lower().split()
                if w not in _stops and len(w) > 2
            ]
    except ImportError:
        def _tokenize(text: str) -> list[str]:  # type: ignore[misc]
            return text.lower().split()

    return _tokenize


tokenize = _make_tokenizer()
_deduplicator = ResultDeduplicator(similarity_threshold=0.85)


# ── Internal helpers ──────────────────────────────────────────────────────────
def _key(text: str) -> str:
    return hashlib.md5((text or "").strip().encode()).hexdigest()


def _sigmoid(s: float) -> float:
    s = float(s)
    return s if 0 <= s <= 1 else 1 / (1 + math.exp(-s))


# ── Retriever class ───────────────────────────────────────────────────────────
class HybridRetriever:
    """
    Loads BM25 + reranker once; exposes a single `retrieve(index, query)` call.
    """

    def __init__(self):
        self._bm25   = None
        self._corpus: list[str] = []
        self._reranker = None
        self._load_bm25()
        self._load_reranker()

    # ── Startup loaders ───────────────────────────────────────────────────────

    def _load_bm25(self) -> None:
        if os.path.exists(BM25_INDEX_FILE) and os.path.exists(BM25_CORPUS_FILE):
            with open(BM25_INDEX_FILE, "rb") as f:
                self._bm25 = pickle.load(f)
            with open(BM25_CORPUS_FILE, "rb") as f:
                self._corpus = pickle.load(f)

    def reload_bm25(self) -> None:
        """Call after re-indexing so BM25 stays in sync without restart."""
        self._load_bm25()

    def _load_reranker(self) -> None:
        from sentence_transformers import CrossEncoder
        self._reranker = CrossEncoder("BAAI/bge-reranker-base")

    # ── Main entry point ──────────────────────────────────────────────────────

    def retrieve(self, index, query: str) -> list[dict]:
        """
        Returns up to _RERANK_TOP_K hits above _THRESHOLD, sorted by
        reranker score descending. Each hit is a plain dict:
          {key, text, score, parent_id, source, page, node}
        """
        merged = self._rrf_merge(
            self._vector_hits(index, query),
            self._bm25_hits(query),
        )
        if not merged:
            return []

        merged = self._attach_metadata(index, merged)

        rrf_top = merged[0] if merged else None
        dedup_result = _deduplicator.deduplicate(merged)
        deduped = dedup_result.unique_hits
        if dedup_result.merged_count:
            print(f"[DEDUP] Removed {dedup_result.merged_count} duplicate(s) before reranking.")

        return self._rerank(query, deduped or merged, fallback=rrf_top)

    # ── Vector retrieval ──────────────────────────────────────────────────────

    def _vector_hits(self, index, query: str) -> list[dict]:
        nodes = index.as_retriever(similarity_top_k=_VECTOR_TOP_K).retrieve(query)
        hits = []
        for i, n in enumerate(nodes):
            text = (n.get_content() or "").strip()
            if text:
                hits.append({
                    "key":       _key(text),
                    "text":      text,
                    "rank":      i + 1,
                    "node":      n,
                    "parent_id": n.metadata.get("parent_id"),
                    "source":    n.metadata.get("source"),
                    "page":      n.metadata.get("page"),
                })
        return hits

    # ── BM25 retrieval ────────────────────────────────────────────────────────

    def _bm25_hits(self, query: str) -> list[dict]:
        if not self._bm25 or not self._corpus:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        hits = []
        for rank, idx in enumerate(ranked[:_BM25_TOP_K], 1):
            if scores[idx] <= 0:
                break
            text = self._corpus[idx].strip()
            if text:
                hits.append({
                    "key":       _key(text),
                    "text":      text,
                    "rank":      rank,
                    "node":      None,
                    "parent_id": None,
                    "source":    None,
                    "page":      None,
                })
        return hits

    # ── RRF merge ─────────────────────────────────────────────────────────────

    @staticmethod
    def _rrf_merge(vec: list[dict], bm25: list[dict]) -> list[dict]:
        scores: dict[str, float] = {}
        payloads: dict[str, dict] = {}

        for hit in vec:
            k = hit["key"]
            scores[k] = scores.get(k, 0) + 1 / (hit["rank"] + _RRF_K)
            p = payloads.setdefault(k, {**hit})
            p["_from_vector"] = True

        for hit in bm25:
            k = hit["key"]
            scores[k] = scores.get(k, 0) + 1 / (hit["rank"] + _RRF_K)
            p = payloads.setdefault(k, {**hit})
            p["_from_bm25"] = True

        return [
            payloads[k]
            for k in sorted(scores, key=scores.get, reverse=True)  # type: ignore[arg-type]
        ][:_RRF_MAX]

    # ── Metadata attachment for BM25-only hits ────────────────────────────────

    @staticmethod
    def _attach_metadata(index, hits: list[dict]) -> list[dict]:
        txt2node = {
            (n.get_content(metadata_mode="none") or "").strip(): n
            for n in index.docstore.docs.values()
            if isinstance(n, TextNode)
        }
        for h in hits:
            if not h.get("parent_id"):
                node = h.get("node") or txt2node.get(h["text"])
                if node:
                    h.update(
                        node=node,
                        parent_id=node.metadata.get("parent_id"),
                        source=node.metadata.get("source"),
                        page=node.metadata.get("page"),
                    )
        return hits

    # ── Reranking ─────────────────────────────────────────────────────────────

    def _rerank(
        self,
        query: str,
        hits: list[dict],
        fallback: dict | None = None,
    ) -> list[dict]:
        if not hits:
            return [fallback] if fallback else []

        raw = self._reranker.predict([[query, h["text"]] for h in hits])
        scored = sorted(
            [{**h, "score": _sigmoid(s)} for h, s in zip(hits, raw)],
            key=lambda h: h["score"],
            reverse=True,
        )[:_RERANK_TOP_K]
        kept = [h for h in scored if h["score"] >= _THRESHOLD]
        if kept:
            return kept
        if fallback and fallback not in scored:
            return [{**fallback, "score": fallback.get("score", 0.0)}]
        return scored[:1] if scored else []