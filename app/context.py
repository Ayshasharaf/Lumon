"""
context.py — turn retriever hits into prompt context and source citations.

No retrieval, no LLM calls. Pure data transformation.
"""
from app.indexer import load_parents


def build_context(hits: list[dict]) -> str:
    """
    Expand each hit to its parent chunk (larger context window),
    format as labelled passages for the LLM prompt.
    """
    parents = load_parents()
    blocks  = []
    for h in hits:
        p = parents.get(h.get("parent_id")) or {
            "text":   h["text"],
            "source": h.get("source") or "unknown",
            "page":   h.get("page"),
        }
        label = f"[{p.get('source', 'unknown')}, p.{p.get('page') or 'n/a'}]"
        blocks.append(f"{label}\n{p['text']}")
    return "\n\n".join(blocks)


def build_sources(hits: list[dict]) -> list[dict]:
    """
    Deduplicated, sorted list of {file, page} dicts for the API response.
    """
    parents = load_parents()
    seen: set[tuple] = set()
    out:  list[dict] = []
    for h in hits:
        p    = parents.get(h.get("parent_id"))
        src  = (p or h).get("source") or "unknown"
        page = (p or h).get("page")
        if (src, page) not in seen:
            seen.add((src, page))
            out.append({"file": src, "page": page})
    return sorted(out, key=lambda s: (s["file"], s["page"] is None, s["page"] or 0))