"""Golden retrieval eval — no LLM, CPU-friendly."""
import json
from pathlib import Path

import pytest

from lumon.retrieval.hybrid import HybridRetriever

GOLDEN_PATH = Path(__file__).with_name("golden.jsonl")
TOP_K = 5


def _load_golden() -> list[dict]:
    entries = []
    with open(GOLDEN_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


def _resolve_parent_ids(logical_ids: list[str], parent_map: dict[str, str]) -> list[str]:
    resolved = []
    for key in logical_ids:
        pid = parent_map.get(key)
        if not pid:
            pytest.fail(f"Unknown parent map key {key!r} — reindex fixture or update golden.jsonl")
        resolved.append(pid)
    return resolved


@pytest.fixture(scope="module")
def retriever(eval_index):
    r = HybridRetriever()
    r.reload_bm25()
    return r


@pytest.mark.parametrize("entry", _load_golden(), ids=lambda e: e["query"][:48])
def test_golden_retrieval(entry, eval_index, retriever):
    index, parent_map = eval_index
    expected = _resolve_parent_ids(entry["expected_parent_ids"], parent_map)

    hits, _, _, _ = retriever.retrieve(index, entry["query"], top_k=TOP_K)
    returned_parents = {h.parent_id for h in hits if h.parent_id}

    assert returned_parents, (
        f"No parent_ids returned for query {entry['query']!r}; "
        "check index fixture and retrieval thresholds."
    )
    assert returned_parents & set(expected), (
        f"Query {entry['query']!r}: expected one of {expected}, got {returned_parents}"
    )
