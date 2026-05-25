"""
Load local files into LlamaIndex Documents.

SimpleDirectoryReader treats many PDFs as plain text, so you get raw %PDF bytes
instead of page text. We use pypdf for .pdf paths and SimpleDirectoryReader for
everything else.
"""

import os

from llama_index.core import Document, SimpleDirectoryReader


def load_documents_from_paths(paths):
    if not paths:
        return []
    pdfs = [p for p in paths if p.lower().endswith(".pdf")]
    others = [p for p in paths if not p.lower().endswith(".pdf")]
    docs = []
    if others:
        docs.extend(SimpleDirectoryReader(input_files=others).load_data())
    for path in pdfs:
        docs.extend(_load_one_pdf(path))
    for doc in docs:
        _ensure_source_page_metadata(doc, paths)
    return docs


def _ensure_source_page_metadata(doc, paths):
    if "source" not in doc.metadata:
        fname = doc.metadata.get("file_name")
        if not fname and doc.metadata.get("file_path"):
            fname = os.path.basename(doc.metadata["file_path"])
        doc.metadata["source"] = fname or "unknown"
    if "page" not in doc.metadata:
        doc.metadata["page"] = None
    fpath = doc.metadata.get("file_path")
    if fpath and not doc.id_:
        doc.id_ = fpath


def _load_one_pdf(path):
    try:
        from pypdf import PdfReader
    except ImportError as e:
        raise ImportError(
            "Install pypdf to index PDFs: pip install pypdf"
        ) from e

    basename = os.path.basename(path)
    reader = PdfReader(path)
    docs = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            text = f"[No extractable text on page {page_num}: {basename}]"
        docs.append(
            Document(
                text=text,
                id_=path,
                metadata={
                    "file_path": path,
                    "file_name": basename,
                    "file_type": "application/pdf",
                    "source": basename,
                    "page": page_num,
                },
            )
        )
    if not docs:
        docs.append(
            Document(
                text=f"[No extractable text in PDF: {basename}]",
                id_=path,
                metadata={
                    "file_path": path,
                    "file_name": basename,
                    "file_type": "application/pdf",
                    "source": basename,
                    "page": 1,
                },
            )
        )
    return docs
