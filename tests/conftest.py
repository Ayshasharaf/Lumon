"""Shared fixtures for retrieval eval (CPU-only, isolated storage)."""
import json
import os
import shutil
from pathlib import Path

import pytest

# Force CPU before any torch / embedding import.
os.environ.setdefault("EMBED_DEVICE", "cpu")

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DOC = ROOT / "tests" / "fixtures" / "eval_doc.txt"


@pytest.fixture(scope="session")
def eval_index(tmp_path_factory):
    """
    Build a fresh index from eval_doc.txt in an isolated temp directory.
    Returns (index, parent_map) where parent_map maps logical keys → parent_id.
    """
    import lumon.ingest.indexer as indexer

    base = tmp_path_factory.mktemp("lumon_eval")
    folder = base / "my_folder"
    storage = base / "storage"
    folder.mkdir()
    shutil.copy(FIXTURE_DOC, folder / "eval_doc.txt")

    original_folder = indexer.FOLDER
    original_persist = indexer.PERSIST_DIR
    original_tracked = indexer.TRACKED_FILE
    original_parents = indexer.PARENTS_FILE
    original_bm25_idx = indexer.BM25_INDEX_FILE
    original_bm25_corpus = indexer.BM25_CORPUS_FILE

    indexer.FOLDER = str(folder)
    indexer.PERSIST_DIR = str(storage)
    indexer.TRACKED_FILE = str(base / "tracked_files.json")
    indexer.PARENTS_FILE = str(storage / "parents.json")
    indexer.BM25_INDEX_FILE = str(storage / "bm25_index.pkl")
    indexer.BM25_CORPUS_FILE = str(storage / "bm25_corpus.pkl")

    try:
        from lumon.ingest.indexer import _build_index_from_files, _persist_index, init_models
        from lumon.ingest.sync import all_files

        init_models()
        files = all_files()
        index = _build_index_from_files(files)
        _persist_index(index)

        with open(indexer.PARENTS_FILE, encoding="utf-8") as f:
            parents = json.load(f)

        parent_map = _build_parent_map(parents)

        import lumon.retrieval.hybrid as retriever_module
        retriever_module.BM25_INDEX_FILE = indexer.BM25_INDEX_FILE
        retriever_module.BM25_CORPUS_FILE = indexer.BM25_CORPUS_FILE

        yield index, parent_map
    finally:
        indexer.FOLDER = original_folder
        indexer.PERSIST_DIR = original_persist
        indexer.TRACKED_FILE = original_tracked
        indexer.PARENTS_FILE = original_parents
        indexer.BM25_INDEX_FILE = original_bm25_idx
        indexer.BM25_CORPUS_FILE = original_bm25_corpus


def _build_parent_map(parents: dict) -> dict[str, str]:
    """Map stable logical keys to parent UUIDs by matching parent text."""
    anchors = {
        "phoenix": "project phoenix",
        "acme_budget": "acme corporation budget",
        "security_mfa": "multi-factor authentication",
        "james_porter": "james porter",
        "research_strategy": "strategy planning",
        "operations_todo": "rotate database credentials",
        "load_testing": "load testing",
        "cloud_spend": "cloud spend must be reduced",
        "incident_response": "incident response",
        "maria_lopez": "maria lopez",
        "ledger_migration": "payments ledger",
        "retrieval_research": "retrieval quality",
        "steering_committee": "steering committee",
        "vendor_negotiations": "vendor negotiations",
        "log_aggregation": "log aggregation",
    }
    parent_map: dict[str, str] = {}
    for key, needle in anchors.items():
        needle_l = needle.lower()
        for pid, data in parents.items():
            if needle_l in (data.get("text") or "").lower():
                parent_map[key] = pid
                break
    return parent_map
