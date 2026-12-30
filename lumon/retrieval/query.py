"""Query preprocessing for better recall."""
from __future__ import annotations

import re

_NON_ALNUM = re.compile(r"[^a-z0-9]+")

_STOP = frozenset({
    "what", "which", "where", "when", "how", "why", "who",
    "is", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "can", "could", "will", "would", "should", "may", "might",
    "the", "a", "an", "this", "that", "these", "those",
    "it", "its", "they", "them", "their", "i", "my", "me", "we", "our",
    "you", "your", "he", "she", "his", "her",
    "tell", "give", "show", "find", "get", "list", "explain", "describe",
    "about", "and", "or", "of", "to", "in", "for", "on", "at", "from", "with", "by",
    "any", "some", "also", "please", "just", "all", "my", "files", "documents",
})

_RETRIEVAL_PREFIX_RE = re.compile(
    r"^(?:what did (?:i|we) (?:say|write|mention)(?: about| regarding| on)?|"
    r"what do(?:es)? (?:my|the) documents? say about|"
    r"tell me what i said about)\s+(.+)$",
    re.I,
)

_MIN_LITERAL_LEN = 3

_INSTRUCTION_MARKERS = (
    "using only documents",
    "using documents",
    "draft a ",
    "draft an ",
    "ready to paste",
    "do not include citation",
    "plain text only",
    "bullet points",
    "subject line",
    "paste into outlook",
    "whatsapp message",
    "service-desk ticket",
    "engineer handover",
    "format ready",
)


def is_instruction_query(query: str) -> bool:
    """Long meta-prompts (draft email, handover templates) — search by topic keywords, not full text."""
    return is_draft_query(query)


def is_draft_query(query: str) -> bool:
    q = query.strip()
    if not q:
        return False
    lower = q.lower()
    if any(m in lower for m in _INSTRUCTION_MARKERS):
        return True
    short_draft = (
        "draft a professional client email",
        "draft a short whatsapp",
        "draft a service-desk ticket",
        "create an engineer handover",
    )
    return any(s in lower for s in short_draft)


def session_display_title(question: str, *, label: str | None = None) -> str:
    """Short sidebar title — preset labels instead of full instruction text."""
    if label and label.strip():
        return label.strip()[:60]
    q = question.strip()
    if not q:
        return "New chat"
    lower = q.lower()
    if "whatsapp" in lower:
        return "WhatsApp update"
    if "handover" in lower:
        return "Engineer handover"
    if "ticket" in lower or "incident" in lower:
        return "Service ticket"
    if "draft" in lower and "email" in lower:
        return "Draft client email"
    if "action item" in lower or ("tasks" in lower and "deadline" in lower):
        return "Action items"
    if "meeting" in lower and ("recap" in lower or "follow-up" in lower or "decisions" in lower):
        return "Meeting recap"
    if "summarize" in lower or "summarise" in lower:
        return "Summary"
    if "list" in lower and "file" in lower:
        return "File list"
    line = q.split("\n", 1)[0].strip()
    if len(line) > 52:
        return line[:49] + "…"
    return line


def focus_query_for_retrieval(query: str) -> str:
    """Extract searchable keywords from instruction-style or conversational queries."""
    q = normalize_retrieval_query(query.strip())
    if not q:
        return q
    words = content_words(q)
    if len(words) >= 2:
        return " ".join(words)
    return q


def compact_alnum(text: str) -> str:
    """Lowercase alphanumeric-only form: 'meet up' and 'meet-up' -> 'meetup'."""
    return _NON_ALNUM.sub("", text.lower())


def normalize_retrieval_query(query: str) -> str:
    """Strip conversational wrappers so retrieval searches the topic, not the phrasing."""
    q = query.strip()
    m = _RETRIEVAL_PREFIX_RE.match(q)
    if m:
        topic = m.group(1).strip(" ?.")
        if topic:
            return topic
    return q


def content_words(query: str) -> list[str]:
    return [
        w for w in query.lower().split()
        if len(w) > 2 and w not in _STOP and not w.endswith((".pdf", ".docx", ".txt"))
    ]


def literal_match(text: str, query: str) -> tuple[bool, bool]:
    """
    Returns (matched, strong).
    strong = full normalized phrase appears in text (high confidence).
    Multi-word queries require all content words unless strong phrase matches.
    """
    q = normalize_retrieval_query(query.strip())
    if not q or not text:
        return False, False

    lower = text.lower()
    compact_text = compact_alnum(text)
    compact_q = compact_alnum(q)

    if len(compact_q) >= 4 and compact_q in compact_text:
        return True, True
    if len(q) >= 4 and q.lower() in lower:
        return True, True

    words = content_words(q)
    if len(words) >= 2:
        if all(w in lower or compact_alnum(w) in compact_text for w in words):
            return True, False
        return False, False

    for term in literal_terms(q):
        tl = term.lower()
        tc = compact_alnum(term)
        if tl in lower or (len(tc) >= _MIN_LITERAL_LEN and tc in compact_text):
            return True, False
    return False, False


def literal_terms(query: str) -> list[str]:
    """
    Terms for substring / compact matching (Cursor-style literal recall).
    No vocabulary-specific rules — spacing and punctuation are normalized away.
    """
    q = normalize_retrieval_query(query.strip())
    if not q:
        return []

    terms: list[str] = []
    seen: set[str] = set()

    def add(term: str) -> None:
        key = term.lower()
        if len(key) < _MIN_LITERAL_LEN or key in seen:
            return
        seen.add(key)
        terms.append(term)

    add(q)
    compact = compact_alnum(q)
    if compact != q.lower():
        add(compact)

    for word in content_words(q):
        add(word)
        cw = compact_alnum(word)
        if cw != word:
            add(cw)

    return terms


def match_snippet(text: str, query: str, radius: int = 80) -> str:
    """Extract preview centered on where the query matched."""
    q = normalize_retrieval_query(query.strip())
    if not text or not q:
        return (text or "")[:160].replace("\n", " ")

    lower = text.lower()
    compact_text = compact_alnum(text)
    compact_q = compact_alnum(q)

    pos = -1
    if len(compact_q) >= 4:
        pos = compact_text.find(compact_q)
    if pos < 0:
        pos = lower.find(q.lower())
    if pos < 0:
        for w in content_words(q):
            pos = lower.find(w)
            if pos >= 0:
                break

    if pos < 0:
        return text[:160].replace("\n", " ")

    start = max(0, pos - radius // 2)
    end = min(len(text), pos + radius)
    snippet = text[start:end].replace("\n", " ")
    if start > 0:
        snippet = "…" + snippet
    if end < len(text):
        snippet = snippet + "…"
    return snippet


def search_variants(query: str) -> list[str]:
    """Semantic retrieval variants (vector + BM25). Literal matching uses literal_terms()."""
    q = normalize_retrieval_query(query.strip())
    if not q:
        return []

    variants = [q]
    seen = {q.lower()}

    def add(v: str) -> None:
        key = v.lower()
        if v.strip() and key not in seen:
            seen.add(key)
            variants.append(v.strip())

    keywords = content_words(q)
    if keywords:
        add(" ".join(keywords))

    caps = [w for w in q.split() if w[:1].isupper() and len(w) > 2]
    if caps:
        add(" ".join(dict.fromkeys(caps)))

    return variants
