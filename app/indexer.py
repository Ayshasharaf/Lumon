import hashlib
import json
import os
import pickle
import shutil
import uuid

from dotenv import load_dotenv
from llama_index.core import (
    Settings,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import NodeRelationship, RelatedNodeInfo, TextNode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openai_like import OpenAILike
from rank_bm25 import BM25Okapi

from app.loaders import load_documents_from_paths


load_dotenv()

FOLDER      = "./my_folder"
PERSIST_DIR = "./storage"
TRACKED_FILE = "./tracked_files.json"
PARENTS_FILE  = os.path.join(PERSIST_DIR, "parents.json")
BM25_INDEX_FILE  = os.path.join(PERSIST_DIR, "bm25_index.pkl")
BM25_CORPUS_FILE = os.path.join(PERSIST_DIR, "bm25_corpus.pkl")

# Bump when ingestion changes; clears persisted index once.
LOADER_VERSION = 6  # bumped: embedding model changed to bge-small-en-v1.5

_parent_splitter = SentenceSplitter(chunk_size=512, chunk_overlap=40)
_child_splitter  = SentenceSplitter(chunk_size=256, chunk_overlap=32)


# ── Env helpers ───────────────────────────────────────────────────────────────
def _float_env(name, default):
    try:
        return float(os.getenv(name, str(default)).strip())
    except ValueError:
        return default


def _int_env(name, default):
    try:
        return int(os.getenv(name, str(default)).strip())
    except ValueError:
        return default


# ── LLM ───────────────────────────────────────────────────────────────────────
_llm_max = _int_env("LLM_MAX_TOKENS", 400)
Settings.llm = OpenAILike(
    model=os.getenv("LLM_MODEL"),
    api_base=os.getenv("LLM_BASE_URL"),
    api_key=os.getenv("LLM_API_KEY"),
    is_chat_model=True,
    timeout=_float_env("LLM_TIMEOUT", 600.0),
    context_window=_int_env("LLM_CONTEXT_WINDOW", 8192),
    max_tokens=None if _llm_max <= 0 else _llm_max,
    temperature=_float_env("LLM_TEMPERATURE", 0.1),
)


# ── Embedding ─────────────────────────────────────────────────────────────────
def _embedding_device():
    explicit = os.getenv("EMBED_DEVICE", "").strip().lower()
    if explicit in ("cpu", "cuda", "mps"):
        return explicit
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


_embed_dev = _embedding_device()
_default_batch = 64 if _embed_dev == "cuda" else (32 if _embed_dev == "mps" else 12)
Settings.embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-small-en-v1.5",   # upgraded from all-MiniLM-L6-v2
    device=_embed_dev,
    embed_batch_size=max(1, _int_env("EMBED_BATCH_SIZE", _default_batch)),
)


# ── File tracking ─────────────────────────────────────────────────────────────
def get_file_hash(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def load_tracked():
    if os.path.exists(TRACKED_FILE):
        with open(TRACKED_FILE) as f:
            return json.load(f)
    return {}


def save_tracked(tracked):
    out = {k: v for k, v in tracked.items() if k != "_loader_v"}
    out["_loader_v"] = LOADER_VERSION
    with open(TRACKED_FILE, "w") as f:
        json.dump(out, f, indent=2)


def all_files():
    result = []
    for root, _, files in os.walk(FOLDER):
        for fname in files:
            if not fname.startswith("."):
                result.append(os.path.join(root, fname))
    return result


# ── Parent store ──────────────────────────────────────────────────────────────
def load_parents():
    if os.path.exists(PARENTS_FILE):
        with open(PARENTS_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_parents(parents):
    os.makedirs(PERSIST_DIR, exist_ok=True)
    with open(PARENTS_FILE, "w", encoding="utf-8") as f:
        json.dump(parents, f, ensure_ascii=False)


# ── Parent-child chunking ─────────────────────────────────────────────────────
def documents_to_nodes(documents):
    """Children go into the vector index; parents go into parents.json."""
    parents:  dict[str, dict] = {}
    children: list[TextNode]  = []

    for doc in documents:
        source     = doc.metadata.get("source") or doc.metadata.get("file_name", "unknown")
        page       = doc.metadata.get("page")
        ref_doc_id = doc.id_ or doc.metadata.get("file_path")
        text       = (doc.text or "").strip()
        if not text:
            continue

        for ptext in _parent_splitter.split_text(text):
            ptext = ptext.strip()
            if not ptext:
                continue
            parent_id = str(uuid.uuid4())
            parents[parent_id] = {"text": ptext, "source": source, "page": page}

            for ctext in _child_splitter.split_text(ptext):
                ctext = ctext.strip()
                if not ctext:
                    continue
                node = TextNode(
                    text=ctext,
                    metadata={"parent_id": parent_id, "source": source, "page": page},
                )
                if ref_doc_id:
                    node.relationships[NodeRelationship.SOURCE] = RelatedNodeInfo(
                        node_id=ref_doc_id
                    )
                children.append(node)

    return children, parents


def _iter_child_nodes(index):
    for node in index.docstore.docs.values():
        if isinstance(node, TextNode) and node.metadata.get("parent_id"):
            yield node


# ── BM25 ──────────────────────────────────────────────────────────────────────
def rebuild_bm25(index):
    """
    Rebuilds BM25 using the same tokenizer as retriever.py so index-time
    and query-time tokens always match.
    """
    # Import here to avoid circular import (retriever imports indexer constants)
    from app.retriever import tokenize

    corpus = []
    for node in _iter_child_nodes(index):
        text = (node.get_content(metadata_mode="none") or "").strip()
        if text:
            corpus.append(text)

    os.makedirs(PERSIST_DIR, exist_ok=True)
    bm25 = BM25Okapi([tokenize(doc) for doc in corpus]) if corpus else None
    with open(BM25_INDEX_FILE, "wb") as f:
        pickle.dump(bm25, f)
    with open(BM25_CORPUS_FILE, "wb") as f:
        pickle.dump(corpus, f)


# ── Index helpers ─────────────────────────────────────────────────────────────
def _remove_parents_for_sources(parents, sources):
    for pid in [p for p, d in parents.items() if d.get("source") in sources]:
        del parents[pid]
    return parents


def _sources_from_paths(paths):
    return {os.path.basename(p) for p in paths}


def _build_index_from_files(files):
    os.makedirs(FOLDER, exist_ok=True)
    if not files:
        index   = VectorStoreIndex([])
        parents = {}
    else:
        documents       = load_documents_from_paths(files)
        children, parents = documents_to_nodes(documents)
        index = VectorStoreIndex(nodes=children) if children else VectorStoreIndex([])
    save_parents(parents)
    rebuild_bm25(index)
    return index


def _persist_index(index):
    os.makedirs(PERSIST_DIR, exist_ok=True)
    index.storage_context.persist(persist_dir=PERSIST_DIR)


def _ensure_auxiliary(index):
    if not os.path.exists(PARENTS_FILE) or not os.path.exists(BM25_INDEX_FILE):
        rebuild_bm25(index)


# ── Public API ────────────────────────────────────────────────────────────────
def load_or_create_index():
    tracked = load_tracked()
    if tracked.get("_loader_v") != LOADER_VERSION:
        if os.path.isdir(PERSIST_DIR):
            print("Indexer version changed — clearing old storage…")
            shutil.rmtree(PERSIST_DIR)
        save_tracked({})
        tracked = {}

    if os.path.exists(PERSIST_DIR) and os.listdir(PERSIST_DIR):
        print("Loading existing index…")
        storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
        index = load_index_from_storage(storage_context)
        _ensure_auxiliary(index)
        return index

    print("Building index from scratch…")
    files = all_files()
    index = _build_index_from_files(files)
    _persist_index(index)
    save_tracked({f: get_file_hash(f) for f in files})
    return index


def sync_new_files(index):
    tracked   = load_tracked()
    new_files = [
        f for f in all_files()
        if f not in tracked or tracked[f] != get_file_hash(f)
    ]

    if new_files:
        print(f"Indexing {len(new_files)} new/changed file(s)…")
        parents         = load_parents()
        changed_sources = _sources_from_paths(new_files)

        for fpath in new_files:
            try:
                index.delete_ref_doc(fpath, delete_from_docstore=True)
            except Exception:
                pass
            tracked[fpath] = get_file_hash(fpath)

        parents = _remove_parents_for_sources(parents, changed_sources)
        docs    = load_documents_from_paths(new_files)
        children, new_parents = documents_to_nodes(docs)
        parents.update(new_parents)

        for node in children:
            index.insert(node)

        save_parents(parents)
        _persist_index(index)
        rebuild_bm25(index)
        save_tracked(tracked)
        print("Done indexing.")
    else:
        print("All files up to date.")

    return index