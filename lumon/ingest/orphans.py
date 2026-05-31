"""Track failed delete_ref_doc operations for /health."""
from __future__ import annotations

from collections import deque

_MAX = 20
_warnings: deque[str] = deque(maxlen=_MAX)


def record_orphan_warning(doc_id: str) -> None:
    if doc_id and (not _warnings or _warnings[-1] != doc_id):
        _warnings.append(doc_id)


def get_orphan_warnings() -> list[str]:
    return list(_warnings)
