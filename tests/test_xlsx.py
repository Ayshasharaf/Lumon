import os

import pytest

from lumon.ingest.chunking import _format_xlsx_sheet, load_documents_from_paths


def test_format_xlsx_sheet_with_header():
    text = _format_xlsx_sheet("Assets", [
        ["Hostname", "IP", "Owner"],
        ["srv-01", "10.0.0.1", "Ops"],
    ])
    assert "Sheet: Assets" in text
    assert "Hostname | IP | Owner" in text
    assert "srv-01 | 10.0.0.1 | Ops" in text


def test_load_one_xlsx(tmp_path, monkeypatch):
    openpyxl = pytest.importorskip("openpyxl")
    from openpyxl import Workbook

    monkeypatch.setattr("lumon.ingest.chunking.settings.folder", str(tmp_path))

    wb = Workbook()
    ws = wb.active
    ws.title = "Licenses"
    ws.append(["Product", "Seats", "Renewal"])
    ws.append(["Microsoft 365", "120", "2026-03-01"])
    path = tmp_path / "inventory.xlsx"
    wb.save(path)

    docs = load_documents_from_paths([str(path)])
    assert len(docs) == 1
    assert "Microsoft 365" in docs[0].text
    assert docs[0].metadata["sheet"] == "Licenses"
    assert docs[0].metadata["source"] == "inventory.xlsx"
