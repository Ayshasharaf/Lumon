"""Hybrid retrieval pipeline (vector + BM25 → RRF → dedup → reranker)."""
from __future__ import annotations

import hashlib
import math
import os
import pickle
import time
from dataclasses import dataclass

import structlog
from llama_index.core.schema import TextNode

from config.settings import settings
from lumon.models.schemas import Hit, text_id

log = structlog.get_logger(__name__)

# Patchable in tests (conftest assigns indexer storage paths).
BM25_INDEX_FILE = settings.bm25_index_file
BM25_CORPUS_FILE = settings.bm25_corpus_file


@dataclass
class _DedupResult:
    unique_hits: list[dict]
    merged_count: int


class _TextDeduplicator:
    """Inline text deduplication (formerly deduplication.py)."""

    def __init__(self, similarity_threshold: float) -> None:
        self.similarity_threshold = max(0.0, min(1.0, similarity_threshold))

    def deduplicate(self, hits: list[dict]) -> _DedupResult:
        if not hits:
            return _DedupResult([], 0)

        unique_hits: list[dict] = []
        merged_count = 0
        seen_keys: set[str] = set()

        for hit in hits:
            hit_key = self._make_key(hit)
            if hit_key in seen_keys:
                merged_count += 1
                continue

            duplicate_idx = None
            for i, existing in enumerate(unique_hits):
                if self._are_duplicates(hit, existing):
                    duplicate_idx = i
                    break

            if duplicate_idx is not None:
                unique_hits[duplicate_idx] = self._merge_hits(unique_hits[duplicate_idx], hit)
                merged_count += 1
            else:
                unique_hits.append(hit)
                seen_keys.add(hit_key)

        return _DedupResult(unique_hits, merged_count)

    @staticmethod
    def _make_key(hit: dict) -> str:
        text = (hit.get("text") or "").strip()
        return hashlib.md5(text.encode()).hexdigest()

    def _are_duplicates(self, hit1: dict, hit2: dict) -> bool:
        text1 = (hit1.get("text") or "").strip()
        text2 = (hit2.get("text") or "").strip()
        if not text1 or not text2:
            return False
        if text1 == text2:
            return True
        return self._jaccard_similarity(text1, text2) >= self.similarity_threshold

    @staticmethod
    def _jaccard_similarity(text1: str, text2: str) -> float:
        set1 = set(text1.lower().split())
        set2 = set(text2.lower().split())
        if not set1 or not set2:
            return 0.0
        union = len(set1 | set2)
        return len(set1 & set2) / union if union > 0 else 0.0

    @staticmethod
    def _merge_hits(hit1: dict, hit2: dict) -> dict:
        merged = hit1.copy()
        score1 = hit1.get("score", 0.0)
        score2 = hit2.get("score", 0.0)
        merged["score"] = max(score1, score2)
        return merged


def _make_tokenizer():
    try:
        from nltk.stem import PorterStemmer
        from nltk.corpus import stopwords
        import nltk
        nltk.download("stopwords", quiet=True)
        _stemmer = PorterStemmer()
        _stops = set(stopwords.words("english"))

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
_deduplicator = _TextDeduplicator(settings.dedup_similarity_threshold)


def _sigmoid(s: float) -> float:
    s = float(s)
    return s if 0 <= s <= 1 else 1 / (1 + math.exp(-s))


def _dedupe_parents_for_rerank(hits: list[Hit]) -> list[Hit]:
    seen_parents: set[str] = set()
    out: list[Hit] = []
    for hit in hits:
        pid = hit.parent_id
        if pid:
            if pid in seen_parents:
                continue
            seen_parents.add(pid)
        out.append(hit)
    return out


class HybridRetriever:
    """Loads BM25 + reranker once; exposes `retrieve(index, query)`."""

    def __init__(self):
        self._bm25 = None
        self._corpus: list[str] = []
        self._tokenized_corpus: list[list[str]] = []
        self._reranker = None
        self.reranker_loaded = False
        self.last_rerank_input_n = 0
        self._load_bm25()
        self._load_reranker()

    def _load_bm25(self) -> None:
        self._bm25 = None
        self._corpus = []
        self._tokenized_corpus = []
        bm25_path = BM25_INDEX_FILE
        corpus_path = BM25_CORPUS_FILE
        if os.path.exists(bm25_path) and os.path.exists(corpus_path):
            with open(bm25_path, "rb") as f:
                self._bm25 = pickle.load(f)
            with open(corpus_path, "rb") as f:
                self._corpus = pickle.load(f)
            self._tokenized_corpus = [tokenize(doc) for doc in self._corpus]

    def reload_bm25(self) -> None:
        self._load_bm25()

    def _load_reranker(self) -> None:
        try:
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder(settings.reranker_model_name)
            self.reranker_loaded = True
        except Exception as exc:
            self._reranker = None
            self.reranker_loaded = False
            log.warning("reranker_load_failed", error=str(exc))

    def retrieve(
        self,
        index,
        query: str,
        top_k: int | None = None,
        source_filter: str | None = None,
    ) -> tuple[list[Hit], float, float, int]:
        limit = top_k if top_k is not None else settings.rerank_top_k
        t0 = time.perf_counter()

        merged = self._rrf_merge(
            self._vector_hits(index, query),
            self._bm25_hits(query),
        )
        if not merged:
            self.last_rerank_input_n = 0
            return [], 0.0, 0.0, 0

        merged = self._attach_metadata(index, merged)
        if source_filter:
            filtered = [h for h in merged if h.source and source_filter.lower() in h.source.lower()]
            if filtered:
                merged = filtered

        rrf_top = merged[0] if merged else None

        dict_hits = [h.to_pipeline_dict() for h in merged]
        dedup_result = _deduplicator.deduplicate(dict_hits)
        deduped = [Hit.from_pipeline_dict(h) for h in dedup_result.unique_hits]
        if dedup_result.merged_count:
            log.info("dedup", dedup_merged_count=dedup_result.merged_count)

        for_rerank = _dedupe_parents_for_rerank(deduped or merged)
        rerank_input = for_rerank[: settings.rerank_input_cap]
        self.last_rerank_input_n = len(rerank_input)

        retrieve_ms = (time.perf_counter() - t0) * 1000.0
        hits, rerank_ms, reranked_n = self._rerank(
            query,
            rerank_input,
            limit,
            fallback=rrf_top,
            rerank_input_n=self.last_rerank_input_n,
        )
        return hits, retrieve_ms, rerank_ms, reranked_n

    def _vector_hits(self, index, query: str) -> list[Hit]:
                    nodes = index.as_retriever(
                        similarity_top_k=settings.vector_top_k,
                    ).retrieve(query)
                    hits: list[Hit] = []
                    for i, n in enumerate(nodes):
                        text = (n.get_content() or "").strip()
                        if text:
                            hits.append(Hit(
                                id=text_id(text),
                                text=text,
                                parent_id=n.metadata.get("parent_id"),
                                source=n.metadata.get("source"),
                                metadata={
                                    "rank": i + 1,
                                    "page": n.metadata.get("page"),
                                    "node": n,
                                },
                            ))
                    return hits

    def _bm25_hits(self, query: str) -> list[Hit]:
        if not self._bm25 or not self._corpus:
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        scores = self._bm25.get_scores(query_tokens)
        top_indices = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )[:settings.bm25_top_n]
        hits: list[Hit] = []
        for rank, idx in enumerate(top_indices, 1):
            text = self._corpus[idx].strip()
            if text:
                hits.append(Hit(
                    id=text_id(text),
                    text=text,
                    metadata={"rank": rank},
                ))
        return hits

    @staticmethod
    def _rrf_merge(vec: list[Hit], bm25: list[Hit]) -> list[Hit]:
        scores: dict[str, float] = {}
        payloads: dict[str, Hit] = {}
        rrf_k = settings.rrf_k

        for hit in vec:
            rank = hit.metadata.get("rank", 1)
            scores[hit.id] = scores.get(hit.id, 0) + 1 / (rank + rrf_k)
            p = payloads.setdefault(hit.id, hit.model_copy(deep=True))
            p.metadata["_from_vector"] = True

        for hit in bm25:
            rank = hit.metadata.get("rank", 1)
            scores[hit.id] = scores.get(hit.id, 0) + 1 / (rank + rrf_k)
            p = payloads.setdefault(hit.id, hit.model_copy(deep=True))
            p.metadata["_from_bm25"] = True

        for hit_id, hit in payloads.items():
            hit.metadata["rrf_score"] = scores[hit_id]

        return [
            payloads[k]
            for k in sorted(scores, key=scores.get, reverse=True)  # type: ignore[arg-type]
        ][: settings.rrf_max]

    @staticmethod
    def _attach_metadata(index, hits: list[Hit]) -> list[Hit]:
        txt2node = {
            (n.get_content(metadata_mode="none") or "").strip(): n
            for n in index.docstore.docs.values()
            if isinstance(n, TextNode)
        }
        out: list[Hit] = []
        for h in hits:
            if h.parent_id:
                out.append(h)
                continue
            node = h.metadata.get("node") or txt2node.get(h.text)
            if node:
                meta = dict(h.metadata)
                meta["node"] = node
                out.append(h.model_copy(update={
                    "parent_id": node.metadata.get("parent_id"),
                    "source": node.metadata.get("source"),
                    "metadata": {
                        **meta,
                        "page": node.metadata.get("page"),
                    },
                }))
            else:
                out.append(h)
        return out

    def _rerank(
        self,
        query: str,
        hits: list[Hit],
        top_k: int,
        fallback: Hit | None = None,
        *,
        rerank_input_n: int = 0,
    ) -> tuple[list[Hit], float, int]:
        reranked_n = len(hits)
        log.info("rerank_start", rerank_input_n=rerank_input_n or reranked_n)

        if not hits:
            if fallback:
                return [fallback.model_copy(update={"score": fallback.score or 0.0})], 0.0, 0
            return [], 0.0, 0

        if self._reranker is None:
            log.warning("rerank_skipped", reason="reranker_not_loaded", rerank_input_n=rerank_input_n)
            return hits[:top_k], 0.0, reranked_n

        t0 = time.perf_counter()
        raw = self._reranker.predict([[query, h.text] for h in hits])
        rerank_ms = (time.perf_counter() - t0) * 1000.0

        threshold = settings.rerank_min_score
        scored = sorted(
            [h.model_copy(update={"score": _sigmoid(s)}) for h, s in zip(hits, raw)],
            key=lambda h: h.score,
            reverse=True,
        )[:top_k]
        kept = [h for h in scored if h.score >= threshold]
        if kept:
            return kept, rerank_ms, reranked_n
        if fallback and fallback.id not in {h.id for h in scored}:
            return [fallback.model_copy(update={"score": fallback.score or 0.0})], rerank_ms, reranked_n
        return (scored[:1] if scored else []), rerank_ms, reranked_n
