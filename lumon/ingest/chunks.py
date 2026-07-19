"""Document child-chunk indexing — shared by API and citations."""
from __future__ import annotations

import os
from typing import Iterator

from llama_index.core.schema import TextNode

from lumon.ingest.sync import _iter_child_nodes
from lumon.models.schemas import Hit, text_id


def iter_document_children(
    index,
    rel_path: str,
    *,
    basename: str | None = None,
) -> Iterator[tuple[int, TextNode]]:
    """Yield (1-based chunk_index, node) in stable docstore order (matches GET /chunks)."""
    base = basename or os.path.basename(rel_path.replace("\\", "/"))
    rel = rel_path.replace("\\", "/")
    idx = 0
    for node in _iter_child_nodes(index):
        if not isinstance(node, TextNode):
            continue
        meta = node.metadata or {}
        if meta.get("rel_path") == rel or meta.get("source") == base:
            idx += 1
            yield idx, node


def resolve_chunk_index(index, hit: Hit) -> int | None:
    """Map a retrieval hit to the document's chunk # (same numbering as Knowledge base)."""
    if index is None:
        return None
    rel = (hit.metadata.get("rel_path") or hit.source or "").replace("\\", "/")
    if not rel:
        return None
    base = os.path.basename(rel)

    node = hit.metadata.get("node")
    if isinstance(node, TextNode):
        for idx, n in iter_document_children(index, rel, basename=base):
            if n.node_id == node.node_id:
                return idx

    target = text_id(hit.text)
    for idx, n in iter_document_children(index, rel, basename=base):
        text = (n.get_content(metadata_mode="none") or "").strip()
        if text_id(text) == target:
            return idx
    return None


def resolve_chunk_id(hit: Hit) -> str | None:
    node = hit.metadata.get("node")
    if isinstance(node, TextNode):
        return node.node_id
    return hit.id or None
