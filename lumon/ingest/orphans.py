"""Track and repair failed delete_ref_doc operations."""
from __future__ import annotations

from collections import deque

_MAX = 20
_warnings: deque[str] = deque(maxlen=_MAX)


def record_orphan_warning(doc_id: str) -> None:
    if doc_id and (not _warnings or _warnings[-1] != doc_id):
        _warnings.append(doc_id)


def get_orphan_warnings() -> list[str]:
    return list(_warnings)


def clear_orphan_warnings() -> None:
    _warnings.clear()


def remove_orphan_warning(doc_id: str) -> None:
    global _warnings
    _warnings = deque([w for w in _warnings if w != doc_id], maxlen=_MAX)


def repair_orphans(index) -> dict:
    """Force-delete stale docstore entries listed in orphan warnings."""
    repaired: list[str] = []
    failed: list[str] = []

    for doc_id in list(get_orphan_warnings()):
        try:
            index.delete_ref_doc(doc_id, delete_from_docstore=True)
            remove_orphan_warning(doc_id)
            repaired.append(doc_id)
        except Exception as exc:
            failed.append(f"{doc_id}: {exc}")

    return {
        "repaired": repaired,
        "failed": failed,
        "remaining": get_orphan_warnings(),
    }
