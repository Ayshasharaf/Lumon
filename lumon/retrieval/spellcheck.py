"""Lightweight query spell correction using dictionary + indexed vocabulary."""
from __future__ import annotations

import pickle
import re
from dataclasses import dataclass, field
from difflib import get_close_matches

from config.settings import settings

_WORD = re.compile(r"[A-Za-z]{3,}")

# Never alter common query / intent words (pyspellchecker often "fixes" these wrongly).
_QUERY_SAFE_WORDS = frozenset({
    "summarize", "summarise", "summary", "summaries", "list", "tasks", "task",
    "action", "actions", "items", "deadline", "deadlines", "meeting", "meetings",
    "notes", "documents", "document", "indexed", "email", "paste", "outlook",
    "whatsapp", "draft", "handover", "client", "engineer", "ticket", "incident",
    "follow", "followups", "decisions", "topics", "main", "about", "using", "only",
    "professional", "subject", "body", "words", "plain", "text", "format", "ready",
    "include", "dates", "steps", "bullet", "points", "pending", "risks", "contact",
    "sprint", "dev", "team", "progress", "timeline", "pricing", "contract",
})

_vocab_cache: set[str] | None = None


@dataclass
class SpellResult:
    original: str
    corrected: str
    changes: list[tuple[str, str]] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return self.original != self.corrected


def _load_spell_checker():
    try:
        from spellchecker import SpellChecker

        return SpellChecker()
    except ImportError:
        return None


def load_corpus_vocabulary() -> set[str]:
    """Terms from the BM25 corpus — domain words from indexed documents."""
    global _vocab_cache
    if _vocab_cache is not None:
        return _vocab_cache

    vocab: set[str] = set()
    path = settings.bm25_corpus_file
    if path:
        try:
            with open(path, "rb") as f:
                corpus = pickle.load(f)
            for doc in corpus or []:
                for word in _WORD.findall(str(doc).lower()):
                    if len(word) >= 3:
                        vocab.add(word)
        except (OSError, pickle.UnpicklingError, TypeError):
            pass

    _vocab_cache = vocab
    return vocab


def invalidate_vocab_cache() -> None:
    global _vocab_cache
    _vocab_cache = None


def _best_correction(word: str, vocab: set[str], checker) -> str | None:
    lower = word.lower()
    if lower in _QUERY_SAFE_WORDS:
        return None
    if lower in vocab:
        return None

    if checker is not None:
        fixed = checker.correction(lower)
        if fixed and fixed != lower and fixed in vocab:
            return fixed

    matches = get_close_matches(lower, vocab, n=1, cutoff=0.82)
    if matches:
        return matches[0]

    return None


def correct_query(query: str, *, enabled: bool | None = None) -> SpellResult:
    """Fix likely typos using indexed vocabulary and optional pyspellchecker."""
    if enabled is None:
        enabled = settings.spellcheck_enabled
    original = query.strip()
    if not enabled or not original:
        return SpellResult(original=original, corrected=original)

    vocab = load_corpus_vocabulary()
    if not vocab:
        return SpellResult(original=original, corrected=original)

    checker = _load_spell_checker()
    changes: list[tuple[str, str]] = []
    parts: list[str] = []
    last = 0

    for match in _WORD.finditer(original):
        parts.append(original[last:match.start()])
        word = match.group(0)
        fixed = _best_correction(word, vocab, checker)
        if fixed and fixed.lower() != word.lower():
            replacement = fixed if word.islower() else fixed.capitalize()
            changes.append((word, replacement))
            parts.append(replacement)
        else:
            parts.append(word)
        last = match.end()

    parts.append(original[last:])
    corrected = "".join(parts)
    return SpellResult(original=original, corrected=corrected, changes=changes)


def suggest_did_you_mean(query: str, *, max_suggestions: int = 3) -> list[str]:
    """Suggest alternative queries when retrieval fails (fuzzy corpus vocabulary)."""
    original = query.strip()
    if not original:
        return []

    vocab = load_corpus_vocabulary()
    if not vocab:
        return []

    suggestions: list[str] = []
    seen: set[str] = set()

    def add(candidate: str) -> None:
        key = candidate.lower().strip()
        if not key or key == original.lower() or key in seen:
            return
        seen.add(key)
        suggestions.append(candidate.strip())

    for match in _WORD.finditer(original):
        word = match.group(0)
        lower = word.lower()
        if lower in _QUERY_SAFE_WORDS or lower in vocab:
            continue
        matches = get_close_matches(lower, vocab, n=2, cutoff=0.78)
        for fix in matches:
            if fix in _QUERY_SAFE_WORDS:
                continue
            repl = fix if word.islower() else fix.capitalize()
            add(original[:match.start()] + repl + original[match.end():])

    # Full-query fuzzy match against multi-word vocab terms (top frequent words combo)
    words = [w.lower() for w in _WORD.findall(original)]
    unknown = [w for w in words if w not in vocab and w not in _QUERY_SAFE_WORDS]
    if unknown and len(suggestions) < max_suggestions:
        for uw in unknown[:2]:
            for fix in get_close_matches(uw, vocab, n=1, cutoff=0.78):
                add(re.sub(re.escape(uw), fix, original, count=1, flags=re.I))

    return suggestions[:max_suggestions]
