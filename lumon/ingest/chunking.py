"""Document loading and parent–child chunking."""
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


def load_documents_from_paths(paths: list[str]) -> list[Document]:
    if not paths:
        return []
    pdfs = [p for p in paths if p.lower().endswith(".pdf")]
    docxs = [p for p in paths if p.lower().endswith(".docx")]
    others = [p for p in paths if not p.lower().endswith((".pdf", ".docx"))]
    docs: list[Document] = []
    if others:
        docs.extend(SimpleDirectoryReader(input_files=others).load_data())
    for path in pdfs:
        docs.extend(_load_one_pdf(path))
    for path in docxs:
        docs.extend(_load_one_docx(path))
    for doc in docs:
        _ensure_source_page_metadata(doc)

    return docs
   
     



def _ensure_source_page_metadata(doc: Document) -> None:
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


def _load_one_pdf(path: str) -> list[Document]:
    try:
        from pypdf import PdfReader
    except ImportError as e:
        raise ImportError("Install pypdf to index PDFs: pip install pypdf") from e

    basename = os.path.basename(path)
    reader = PdfReader(path)
    docs: list[Document] = []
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

def _load_one_docx(path: str) -> list[Document]:

    try:
        from docx import Document as DocxDocument
    except ImportError as e:
        raise ImportError("Install python-docx to index Word files: pip install python-docx") from e

    basename = os.path.basename(path)
    doc = DocxDocument(path)
    full_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    
    if not full_text.strip():
        full_text = f"[No extractable text in docx: {basename}]"
    
    return [
        Document(
            text=full_text,
            id_=path,
            metadata={
                "file_path": path,
                "file_name": basename,
                "file_type": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                "source": basename,
                "page": None,
            },
        )
    ]


def documents_to_nodes(documents) -> tuple[list[TextNode], dict[str, dict]]:
    """Children go into the vector index; parents go into parents.json."""
    parents: dict[str, dict] = {}
    children: list[TextNode] = []

    for doc in documents:
        source = doc.metadata.get("source") or doc.metadata.get("file_name", "unknown")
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
            parents[parent_id] = {"text": ptext, "source": source, "page": page}

            for ctext in _child_splitter.split_text(ptext):
                ctext = ctext.strip()
                if not ctext:
                    continue
                node = TextNode(
                    text=ctext,
                    metadata={"parent_id": parent_id, "source": source, "page": page},
                )
                if ref_doc_id:
                    node.relationships[NodeRelationship.SOURCE] = RelatedNodeInfo(
                        node_id=ref_doc_id
                    )
                children.append(node)

    return children, parents
