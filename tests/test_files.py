import pytest
from fastapi import HTTPException

from lumon.api.routes.files import _safe_path


def test_safe_path_rejects_traversal(tmp_path, monkeypatch):
    monkeypatch.setattr("lumon.api.routes.files.FOLDER", str(tmp_path))
    with pytest.raises(HTTPException):
        _safe_path("../../etc/passwd")


def test_safe_path_accepts_xlsx(tmp_path, monkeypatch):
    monkeypatch.setattr("lumon.api.routes.files.FOLDER", str(tmp_path))
    dest = _safe_path("inventory.xlsx")
    assert dest.endswith("inventory.xlsx")
