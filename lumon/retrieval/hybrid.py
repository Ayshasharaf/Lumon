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
from lumon.db.metadata import files_for_tags
from lumon.models.schemas import Hit, text_id
from lumon.retrieval.query import compact_alnum, literal_match, literal_terms, search_variants
from lumon.retrieval.stats import RetrievalStats

log = structlog.get_logger(__name__)

BM25_INDEX_FILE = settings.bm25_index_file
BM25_CORPUS_FILE = settings.bm25_corpus_file


@dataclass
class _DedupResult:
    unique_hits: list[dict]
    merged_count: int


class _TextDeduplicator:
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
        merged["score"] = max(hit1.get("score", 0.0), hit2.get("score", 0.0))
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
        self._node_map: dict | None = None
        self.reranker_loaded = False
        self.last_rerank_input_n = 0
        self.last_stats = RetrievalStats()
        self._load_bm25()
        self._load_reranker()

    def _load_bm25(self) -> None:
        self._bm25 = None
        self._corpus = []
        self._tokenized_corpus = []
        self._node_map = None
        if os.path.exists(BM25_INDEX_FILE) and os.path.exists(BM25_CORPUS_FILE):
            with open(BM25_INDEX_FILE, "rb") as f:
                self._bm25 = pickle.load(f)
            with open(BM25_CORPUS_FILE, "rb") as f:
                self._corpus = pickle.load(f)
            self._tokenized_corpus = [tokenize(doc) for doc in self._corpus]

    def reload_bm25(self) -> None:
        self._node_map = None
        self._load_bm25()

    def invalidate_cache(self) -> None:
        """Clear cached node map after index changes."""
        self._node_map = None

    def _load_reranker(self) -> None:
        try:
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder(settings.reranker_model_name)
            self.reranker_loaded = True
        except Exception as exc:
            self._reranker = None
            self.reranker_loaded = False
            log.warning("reranker_load_failed", error=str(exc))

    def reload_reranker(self) -> None:
        self._load_reranker()

    def _get_node_map(self, index) -> dict:
        if self._node_map is None:
            self._node_map = {
                (n.get_content(metadata_mode="none") or "").strip(): n
                for n in index.docstore.docs.values()
                if isinstance(n, TextNode)
            }
        return self._node_map

    def retrieve(
        self,
        index,
        query: str,
        top_k: int | None = None,
        source_filter: str | None = None,
        scope_files: list[str] | None = None,
        scope_collection: str | None = None,
        scope_tags: list[str] | None = None,
    ) -> tuple[list[Hit], float, float, int]:
        limit = top_k if top_k is not None else settings.rerank_top_k
        t0 = time.perf_counter()
        self.last_stats = RetrievalStats()

        scope_basenames: set[str] = set()
        scope_relpaths: set[str] = set()
        if scope_files:
            for p in scope_files:
                scope_relpaths.add(p.replace("\\", "/"))
                scope_basenames.add(os.path.basename(p))
        if scope_tags:
            for p in files_for_tags(scope_tags):
                scope_relpaths.add(p.replace("\\", "/"))
                scope_basenames.add(os.path.basename(p))

        variants = search_variants(query)
        vec_hits: list[Hit] = []
        bm25_hits: list[Hit] = []
        for i, q in enumerate(variants):
            for h in self._vector_hits(index, q):
                h.metadata["variant"] = i
                vec_hits.append(h)
            for h in self._bm25_hits(q):
                h.metadata["variant"] = i
                bm25_hits.append(h)

        literal_hits = self._literal_hits(
            query,
            index,
            source_filter=source_filter,
            scope_basenames=scope_basenames,
            scope_relpaths=scope_relpaths,
            scope_collection=scope_collection,
        )

        merged = self._rrf_merge(vec_hits, bm25_hits, literal_hits)
        if not merged:
            self.last_rerank_input_n = 0
            self.last_stats.no_candidates = True
            return [], 0.0, 0.0, 0

        merged = self._attach_metadata(merged, self._get_node_map(index))
        self.last_stats.candidates_before_scope = len(merged)

        if source_filter or scope_basenames or scope_relpaths or scope_collection:
            before_scope = len(merged)
            merged = self._apply_scope(
                merged,
                source_filter=source_filter,
                scope_basenames=scope_basenames,
                scope_relpaths=scope_relpaths,
                scope_collection=scope_collection,
            )
            if not merged:
                self.last_rerank_input_n = 0
                self.last_stats.scope_excluded_all = before_scope > 0
                if not self.last_stats.scope_excluded_all:
                    self.last_stats.no_candidates = True
                return [], (time.perf_counter() - t0) * 1000.0, 0.0, 0

        rrf_top = merged[0] if merged else None
        dedup_result = _deduplicator.deduplicate([h.to_pipeline_dict() for h in merged])
        deduped = [Hit.from_pipeline_dict(h) for h in dedup_result.unique_hits]
        if dedup_result.merged_count:
            log.info("dedup", dedup_merged_count=dedup_result.merged_count)

        pool = deduped or merged
        pool = sorted(
            pool,
            key=lambda h: (
                0 if h.metadata.get("_literal_strong") else 1,
                0 if h.metadata.get("_from_literal") else 1,
                -(h.metadata.get("rrf_score") or 0),
            ),
        )
        rerank_input = _dedupe_parents_for_rerank(pool)[:settings.rerank_input_cap]
        self.last_rerank_input_n = len(rerank_input)
        self.last_stats.rerank_candidates = len(rerank_input)

        retrieve_ms = (time.perf_counter() - t0) * 1000.0
        hits, rerank_ms, reranked_n = self._rerank(
            query, rerank_input, limit,
            fallback=rrf_top,
            rerank_input_n=self.last_rerank_input_n,
            stats=self.last_stats,
        )
        return hits, retrieve_ms, rerank_ms, reranked_n

    @staticmethod
    def _apply_scope(
        hits: list[Hit],
        *,
        source_filter: str | None,
        scope_basenames: set[str],
        scope_relpaths: set[str],
        scope_collection: str | None,
    ) -> list[Hit]:
        def matches(h: Hit) -> bool:
            rel = h.metadata.get("rel_path") or h.source or ""
            coll = h.metadata.get("collection") or ""
            src = h.source or ""
            if source_filter and src and source_filter.lower() in src.lower():
                return True
            if scope_collection and coll.lower() == scope_collection.lower():
                return True
            if scope_relpaths and rel.replace("\\", "/") in scope_relpaths:
                return True
            if scope_basenames and src in scope_basenames:
                return True
            if not source_filter and not scope_basenames and not scope_relpaths and not scope_collection:
                return True
            return False

        filtered = [h for h in hits if matches(h)]
        if filtered:
            log.info("scope_filter_applied", after=len(filtered))
            return filtered
        log.warning("scope_filter_no_match")
        return []

    def _literal_hits(
        self,
        query: str,
        index,
        *,
        source_filter: str | None,
        scope_basenames: set[str],
        scope_relpaths: set[str],
        scope_collection: str | None,
    ) -> list[Hit]:
        """Substring / compact-alnum match over child chunks (find-in-files style)."""
        if not literal_terms(query):
            return []

        hits: list[Hit] = []
        rank = 0
        for node in self._get_node_map(index).values():
            if not isinstance(node, TextNode) or not node.metadata.get("parent_id"):
                continue
            text = (node.get_content(metadata_mode="none") or "").strip()
            if not text:
                continue

            matched, strong = literal_match(text, query)
            if not matched:
                continue

            meta = node.metadata or {}
            rank += 1
            hit = Hit(
                id=text_id(text),
                text=text,
                parent_id=meta.get("parent_id"),
                source=meta.get("source"),
                score=0.92 if strong else 0.75,
                metadata={
                    "rank": rank,
                    "page": meta.get("page"),
                    "rel_path": meta.get("rel_path"),
                    "collection": meta.get("collection"),
                    "node": node,
                    "_from_literal": True,
                    "_literal_strong": strong,
                },
            )
            hits.append(hit)

        if source_filter or scope_basenames or scope_relpaths or scope_collection:
            hits = self._apply_scope(
                hits,
                source_filter=source_filter,
                scope_basenames=scope_basenames,
                scope_relpaths=scope_relpaths,
                scope_collection=scope_collection,
            )

        cap = settings.bm25_top_n
        if len(hits) > cap:
            log.info("literal_cap", kept=cap, total=len(hits))
        if hits:
            log.info("literal_hits", count=len(hits[:cap]), strong=sum(1 for h in hits if h.metadata.get("_literal_strong")))
        return hits[:cap]

    def _vector_hits(self, index, query: str) -> list[Hit]:
        nodes = index.as_retriever(similarity_top_k=settings.vector_top_k).retrieve(query)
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
                        "rel_path": n.metadata.get("rel_path"),
                        "collection": n.metadata.get("collection"),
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
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:settings.bm25_top_n]
        hits: list[Hit] = []
        for rank, idx in enumerate(top_indices, 1):
            text = self._corpus[idx].strip()
            if text:
                hits.append(Hit(id=text_id(text), text=text, metadata={"rank": rank}))
        return hits

    @staticmethod
    def _rrf_merge(vec: list[Hit], bm25: list[Hit], literal: list[Hit] | None = None) -> list[Hit]:
        scores: dict[str, float] = {}
        payloads: dict[str, Hit] = {}
        rrf_k = settings.rrf_k

        for hit in vec:
            scores[hit.id] = scores.get(hit.id, 0) + 1 / (hit.metadata.get("rank", 1) + rrf_k)
            p = payloads.setdefault(hit.id, hit.model_copy(deep=True))
            p.metadata["_from_vector"] = True

        for hit in bm25:
            scores[hit.id] = scores.get(hit.id, 0) + 1 / (hit.metadata.get("rank", 1) + rrf_k)
            p = payloads.setdefault(hit.id, hit.model_copy(deep=True))
            p.metadata["_from_bm25"] = True

        for hit in literal or []:
            scores[hit.id] = scores.get(hit.id, 0) + 1 / (hit.metadata.get("rank", 1) + rrf_k)
            p = payloads.setdefault(hit.id, hit.model_copy(deep=True))
            p.metadata["_from_literal"] = True

        for hit_id, hit in payloads.items():
            hit.metadata["rrf_score"] = scores[hit_id]

        return [
            payloads[k]
            for k in sorted(scores, key=scores.get, reverse=True)  # type: ignore[arg-type]
        ][:settings.rrf_max]

    @staticmethod
    def _attach_metadata(hits: list[Hit], node_map: dict) -> list[Hit]:
        out: list[Hit] = []
        for h in hits:
            if h.parent_id:
                out.append(h)
                continue
            node = h.metadata.get("node") or node_map.get(h.text)
            if node:
                meta = dict(h.metadata)
                meta["node"] = node
                out.append(h.model_copy(update={
                    "parent_id": node.metadata.get("parent_id"),
                    "source": node.metadata.get("source"),
                    "metadata": {**meta, "page": node.metadata.get("page")},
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
        stats: RetrievalStats | None = None,
    ) -> tuple[list[Hit], float, int]:
        del fallback
        reranked_n = len(hits)
        log.info("rerank_start", rerank_input_n=rerank_input_n or reranked_n)

        if not hits:
            return [], 0.0, 0

        strong_literal = [
            h.model_copy(update={"score": h.score or 0.92})
            for h in hits if h.metadata.get("_literal_strong")
        ]
        to_rerank = [h for h in hits if not h.metadata.get("_literal_strong")]

        if not to_rerank:
            return strong_literal[:top_k], 0.0, reranked_n

        if self._reranker is None:
            log.warning("rerank_skipped", reason="reranker_not_loaded")
            merged = strong_literal + to_rerank
            return merged[:top_k], 0.0, reranked_n

        t0 = time.perf_counter()
        raw = self._reranker.predict([[query, h.text] for h in to_rerank])
        rerank_ms = (time.perf_counter() - t0) * 1000.0

        scored = sorted(
            [h.model_copy(update={"score": _sigmoid(s)}) for h, s in zip(to_rerank, raw)],
            key=lambda h: h.score,
            reverse=True,
        )

        if stats is not None and scored:
            stats.best_rerank_score = scored[0].score

        kept = strong_literal + [h for h in scored if h.score >= settings.rerank_min_score]
        kept = kept[:top_k]
        if kept:
            return kept, rerank_ms, reranked_n

        if stats is not None and scored and not strong_literal:
            stats.rerank_gate_rejected = True

        # Soft fallback — weak matches beat empty retrieval (common with short queries).
        if scored:
            soft = strong_literal + scored[:top_k]
            log.info(
                "rerank_soft_fallback",
                best_score=round(scored[0].score, 4),
                min_score=settings.rerank_min_score,
                returned=len(soft[:top_k]),
            )
            return soft[:top_k], rerank_ms, reranked_n

        log.warning(
            "rerank_no_confident_hits",
            best_score=round(scored[0].score, 4) if scored else None,
            min_score=settings.rerank_min_score,
            literal_strong=len(strong_literal),
        )
        return strong_literal[:top_k], rerank_ms, reranked_n
        