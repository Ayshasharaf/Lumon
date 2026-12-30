"""Document loading and parent-child chunking."""
from __future__ import annotations

import os
import uuid

from llama_index.core import Document, SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import NodeRelationship, RelatedNodeInfo, TextNode

from config.settings import settings

_parent_splitter = SentenceSplitter(
    chunk_size=settings.parent_chunk_size,
    chunk_overlap=settings.parent_chunk_overlap,
)
_child_splitter = SentenceSplitter(
    chunk_size=settings.child_chunk_size,
    chunk_overlap=settings.child_chunk_overlap,
)

_OCR_MIN_CHARS = 20


def _refresh_splitters() -> None:
    global _parent_splitter, _child_splitter
    _parent_splitter = SentenceSplitter(
        chunk_size=settings.parent_chunk_size,
        chunk_overlap=settings.parent_chunk_overlap,
    )
    _child_splitter = SentenceSplitter(
        chunk_size=settings.child_chunk_size,
        chunk_overlap=settings.child_chunk_overlap,
    )


def _rel_path(abs_path: str) -> str:
    folder = os.path.realpath(settings.folder)
    try:
        rel = os.path.relpath(os.path.realpath(abs_path), folder)
    except ValueError:
        rel = os.path.basename(abs_path)
    return rel.replace("\\", "/")


def _collection_from_rel(rel: str) -> str:
    parts = rel.replace("\\", "/").split("/")
    return parts[0] if len(parts) > 1 else ""


def load_documents_from_paths(paths: list[str]) -> list[Document]:
    _refresh_splitters()
    if not paths:
        return []
    pdfs = [p for p in paths if p.lower().endswith(".pdf")]
    docxs = [p for p in paths if p.lower().endswith(".docx")]
    xlsxs = [p for p in paths if p.lower().endswith(".xlsx")]
    others = [p for p in paths if not p.lower().endswith((".pdf", ".docx", ".xlsx"))]

    docs: list[Document] = []
    if others:
        docs.extend(SimpleDirectoryReader(input_files=others).load_data())
    for path in pdfs:
        docs.extend(_load_one_pdf(path))
    for path in docxs:
        docs.extend(_load_one_docx(path))
    for path in xlsxs:
        docs.extend(_load_one_xlsx(path))
    for doc in docs:
        _ensure_source_page_metadata(doc)
    return docs


def _ensure_source_page_metadata(doc: Document) -> None:
    fpath = doc.metadata.get("file_path") or doc.id_
    rel = _rel_path(fpath) if fpath else doc.metadata.get("file_name", "unknown")
    basename = os.path.basename(rel)
    if "source" not in doc.metadata:
        doc.metadata["source"] = basename
    doc.metadata.setdefault("rel_path", rel)
    doc.metadata.setdefault("collection", _collection_from_rel(rel))
    if "page" not in doc.metadata:
        doc.metadata["page"] = None
    if fpath and not doc.id_:
        doc.id_ = fpath


def _ocr_page_image(page) -> str:
    try:
        import pytesseract
        pix = page.get_pixmap(dpi=200)
        img = pix.pil_image()
        return (pytesseract.image_to_string(img, lang=settings.ocr_lang) or "").strip()
    except Exception:
        return ""


def _extract_pdf_page_text(page, page_num: int, path: str) -> tuple[str, bool]:
    text = (page.extract_text() or "").strip()
    if len(text) >= _OCR_MIN_CHARS:
        return text, False

    # Try PyMuPDF for better extraction
    try:
        import fitz
        doc = fitz.open(path)
        fitz_text = (doc[page_num - 1].get_text() or "").strip()
        doc.close()
        if len(fitz_text) >= _OCR_MIN_CHARS:
            return fitz_text, False
    except Exception:
        fitz_text = text

    if settings.ocr_enabled:
        try:
            import fitz
            doc = fitz.open(path)
            ocr_text = _ocr_page_image(doc[page_num - 1])
            doc.close()
            if len(ocr_text) >= _OCR_MIN_CHARS:
                return ocr_text, True
        except Exception:
            pass

    if fitz_text:
        return fitz_text, False
    return f"[No extractable text on page {page_num}: {os.path.basename(path)}]", False


def _load_one_pdf(path: str) -> list[Document]:
    try:
        from pypdf import PdfReader
    except ImportError as e:
        raise ImportError("Install pypdf to index PDFs: pip install pypdf") from e

    basename = os.path.basename(path)
    rel = _rel_path(path)
    reader = PdfReader(path)
    docs: list[Document] = []
    ocr_used = False

    for page_num, page in enumerate(reader.pages, start=1):
        text, used_ocr = _extract_pdf_page_text(page, page_num, path)
        ocr_used = ocr_used or used_ocr
        docs.append(Document(
            text=text,
            id_=path,
            metadata={
                "file_path": path,
                "file_name": basename,
                "rel_path": rel,
                "collection": _collection_from_rel(rel),
                "file_type": "application/pdf",
                "source": basename,
                "page": page_num,
                "ocr_used": used_ocr,
            },
        ))

    if not docs:
        docs.append(Document(
            text=f"[No extractable text in PDF: {basename}]",
            id_=path,
            metadata={
                "file_path": path,
                "file_name": basename,
                "rel_path": rel,
                "collection": _collection_from_rel(rel),
                "file_type": "application/pdf",
                "source": basename,
                "page": 1,
                "ocr_used": False,
            },
        ))
    if ocr_used:
        docs[0].metadata["pdf_ocr_used"] = True
    return docs


def _load_one_docx(path: str) -> list[Document]:
    try:
        from docx import Document as DocxDocument
    except ImportError as e:
        raise ImportError("Install python-docx to index Word files: pip install python-docx") from e

    basename = os.path.basename(path)
    rel = _rel_path(path)
    doc = DocxDocument(path)
    full_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())

    if not full_text.strip():
        full_text = f"[No extractable text in docx: {basename}]"

    return [Document(
        text=full_text,
        id_=path,
        metadata={
            "file_path": path,
            "file_name": basename,
            "rel_path": rel,
            "collection": _collection_from_rel(rel),
            "file_type": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "source": basename,
            "page": None,
            "ocr_used": False,
        },
    )]


def _cell_str(value) -> str:
    if value is None:
        return ""
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat(sep=" ", timespec="minutes")
        except TypeError:
            return value.isoformat()
    return str(value).strip()


def _format_xlsx_sheet(sheet_name: str, rows: list[list[str]]) -> str:
    lines = [f"Sheet: {sheet_name}"]
    if not rows:
        lines.append("(empty sheet)")
        return "\n".join(lines)
    header = rows[0]
    if any(header):
        lines.append(" | ".join(header))
        lines.append("-" * min(80, max(20, len(lines[-1]))))
        data_rows = rows[1:]
    else:
        data_rows = rows
    for row in data_rows:
        if not any(row):
            continue
        lines.append(" | ".join(row))
    return "\n".join(lines)


def _load_one_xlsx(path: str) -> list[Document]:
    try:
        from openpyxl import load_workbook
    except ImportError as e:
        raise ImportError("Install openpyxl to index Excel files: pip install openpyxl") from e

    basename = os.path.basename(path)
    rel = _rel_path(path)
    wb = load_workbook(path, read_only=True, data_only=True)
    docs: list[Document] = []

    try:
        for sheet_idx, ws in enumerate(wb.worksheets, start=1):
            rows: list[list[str]] = []
            for row in ws.iter_rows(values_only=True):
                cells = [_cell_str(c) for c in row]
                if any(cells):
                    rows.append(cells)
            text = _format_xlsx_sheet(ws.title, rows)
            if not rows:
                text = f"[Empty Excel sheet: {ws.title} in {basename}]"
            docs.append(Document(
                text=text,
                id_=path,
                metadata={
                    "file_path": path,
                    "file_name": basename,
                    "rel_path": rel,
                    "collection": _collection_from_rel(rel),
                    "file_type": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    "source": basename,
                    "page": sheet_idx,
                    "sheet": ws.title,
                    "ocr_used": False,
                },
            ))
    finally:
        wb.close()

    if not docs:
        docs.append(Document(
            text=f"[No sheets in Excel file: {basename}]",
            id_=path,
            metadata={
                "file_path": path,
                "file_name": basename,
                "rel_path": rel,
                "collection": _collection_from_rel(rel),
                "file_type": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                "source": basename,
                "page": 1,
                "sheet": "",
                "ocr_used": False,
            },
        ))
    return docs


def documents_to_nodes(documents) -> tuple[list[TextNode], dict[str, dict]]:
    """Split documents into parent chunks and child nodes for hybrid retrieval."""
    _refresh_splitters()
    parents: dict[str, dict] = {}
    children: list[TextNode] = []

    for doc in documents:
        source = doc.metadata.get("source") or doc.metadata.get("file_name", "unknown")
        rel_path = doc.metadata.get("rel_path", source)
        collection = doc.metadata.get("collection", "")
        page = doc.metadata.get("page")
        ref_doc_id = doc.id_ or doc.metadata.get("file_path")
        text = (doc.text or "").strip()
        if not text:
            continue

        for ptext in _parent_splitter.split_text(text):
            ptext = ptext.strip()
            if not ptext:
                continue
            parent_id = str(uuid.uuid4())
            parents[parent_id] = {
                "text": ptext,
                "source": source,
                "rel_path": rel_path,
                "collection": collection,
                "page": page,
            }

            for ctext in _child_splitter.split_text(ptext):
                ctext = ctext.strip()
                if not ctext:
                    continue
                node = TextNode(
                    text=ctext,
                    metadata={
                        "parent_id": parent_id,
                        "source": source,
                        "rel_path": rel_path,
                        "collection": collection,
                        "page": page,
                    },
                )
                if ref_doc_id:
                    node.relationships[NodeRelationship.SOURCE] = RelatedNodeInfo(
                        node_id=ref_doc_id
                    )
                children.append(node)

    return children, parents


def indexing_stats(documents, children: list, parents: dict) -> dict:
    """Aggregate stats for SQLite metadata after indexing."""
    pages = {d.metadata.get("page") for d in documents if d.metadata.get("page")}
    ocr_pages = sum(1 for d in documents if d.metadata.get("ocr_used"))
    rel = documents[0].metadata.get("rel_path", "") if documents else ""
    return {
        "page_count": len(pages) if pages else (1 if documents else 0),
        "chunk_count": len(children),
        "parent_count": len(parents),
        "ocr_pages": ocr_pages,
        "rel_path": rel,
        "collection": documents[0].metadata.get("collection", "") if documents else "",
    }
