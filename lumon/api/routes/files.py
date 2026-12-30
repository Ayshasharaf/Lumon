import json
import os
import shutil

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from pydantic import BaseModel

from lumon.ingest.indexer import FOLDER
from lumon.api.routes.health import _health_status
from lumon.api.state import state
from lumon.db.metadata import delete_file_meta, list_collections, list_files_meta, set_file_tags, upsert_file
from lumon.ingest.status import get_file_status, set_file_status
from lumon.ingest.chunks import iter_document_children
from lumon.ingest.sync import load_parents

router = APIRouter()

_MAX_UPLOAD_MB = 50
_ALLOWED_EXT = {".pdf", ".docx", ".txt", ".md", ".csv", ".pptx", ".html", ".htm", ".xlsx"}


def _safe_path(filename: str, *, subfolder: str = "") -> str:
    name = filename.strip().replace("\\", "/")
    if subfolder:
        name = f"{subfolder.strip('/')}/{os.path.basename(name)}"
    name = name.lstrip("/")
    if ".." in name.split("/") or not name or name.startswith("."):
        raise HTTPException(status_code=400, detail="Invalid filename.")
    parts = name.split("/")
    for part in parts:
        if not part or part.startswith("."):
            raise HTTPException(status_code=400, detail="Invalid filename.")
    ext = os.path.splitext(parts[-1])[1].lower()
    if ext not in _ALLOWED_EXT:
        raise HTTPException(status_code=400, detail=f"File type not allowed: {ext or '(none)'}")
    dest = os.path.realpath(os.path.join(FOLDER, *parts))
    root = os.path.realpath(FOLDER)
    if not dest.startswith(root + os.sep) and dest != root:
        raise HTTPException(status_code=400, detail="Invalid file path.")
    return dest


class TagsUpdate(BaseModel):
    tags: list[str]


@router.post("/upload")
async def upload_file(
    file: UploadFile = File(...),
    folder: str = Query("", description="Subfolder under my_folder/ (collection)"),
):
    dest = _safe_path(file.filename or "", subfolder=folder)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    size = 0
    with open(dest, "wb") as f:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > _MAX_UPLOAD_MB * 1024 * 1024:
                f.close()
                os.remove(dest)
                raise HTTPException(status_code=413, detail=f"File exceeds {_MAX_UPLOAD_MB}MB limit.")
            f.write(chunk)
    rel = os.path.relpath(dest, FOLDER).replace("\\", "/")
    set_file_status(rel, status="queued")
    upsert_file(rel, basename=os.path.basename(dest), size_bytes=size, status="queued")
    state.index_worker.enqueue_path(dest)
    return {
        "message": f"{rel} uploaded; indexing queued.",
        "status": _health_status(),
    }


@router.delete("/files/{filename:path}")
def delete_file(filename: str):
    dest = _safe_path(filename)
    if not os.path.isfile(dest):
        raise HTTPException(status_code=404, detail="File not found.")
    os.remove(dest)
    delete_file_meta(filename.replace("\\", "/"))
    state.index_worker.enqueue_sync_all()
    return {"message": f"{os.path.basename(dest)} deleted; re-index queued."}


@router.get("/files")
def list_files():
    db_files = {f["path"]: f for f in list_files_meta()}
    files = []
    for root, _, fnames in os.walk(FOLDER):
        for fname in fnames:
            if fname.startswith("."):
                continue
            fpath = os.path.join(root, fname)
            rel = os.path.relpath(fpath, FOLDER).replace("\\", "/")
            meta = db_files.get(rel, {})
            overlay = get_file_status(rel)
            status = overlay.get("status") or meta.get("status") or "indexed"
            stage = overlay.get("stage") or meta.get("stage") or ""
            failure_reason = overlay.get("failure_reason") or meta.get("failure_reason") or ""
            files.append({
                "name": rel,
                "size_kb": round(os.path.getsize(fpath) / 1024, 1),
                "collection": meta.get("collection") or (rel.split("/")[0] if "/" in rel else ""),
                "chunk_count": meta.get("chunk_count", 0),
                "parent_count": meta.get("parent_count", 0),
                "ocr_pages": meta.get("ocr_pages", 0),
                "tags": meta.get("tags", []),
                "indexed_at": meta.get("indexed_at"),
                "status": status,
                "stage": stage,
                "failure_reason": failure_reason,
            })
    files.sort(key=lambda f: f["name"].lower())
    return {"files": files, "total": len(files)}


@router.post("/files/{filename:path}/retry")
def retry_file(filename: str):
    dest = _safe_path(filename)
    if not os.path.isfile(dest):
        raise HTTPException(status_code=404, detail="File not found.")
    rel = os.path.relpath(dest, FOLDER).replace("\\", "/")
    set_file_status(rel, status="queued")
    upsert_file(rel, basename=os.path.basename(dest), status="queued", stage="", failure_reason="")
    state.index_worker.enqueue_path(dest)
    return {"message": f"{rel} queued for re-indexing.", "status": _health_status()}


@router.get("/collections")
def get_collections():
    fs_collections = set()
    for root, dirs, fnames in os.walk(FOLDER):
        rel_root = os.path.relpath(root, FOLDER).replace("\\", "/")
        if rel_root != "." and fnames:
            fs_collections.add(rel_root.split("/")[0])
    db = {c["name"]: c["file_count"] for c in list_collections()}
    names = sorted(fs_collections | set(db.keys()))
    return {"collections": [{"name": n, "file_count": db.get(n, 0)} for n in names]}


@router.patch("/files/{filename:path}/tags")
def update_tags(filename: str, body: TagsUpdate):
    dest = _safe_path(filename)
    if not os.path.isfile(dest):
        raise HTTPException(status_code=404, detail="File not found.")
    rel = os.path.relpath(dest, FOLDER).replace("\\", "/")
    tags = set_file_tags(rel, body.tags)
    return {"path": rel, "tags": tags}


@router.get("/files/{filename:path}/chunks")
def get_file_chunks(filename: str):
    dest = _safe_path(filename)
    if not os.path.isfile(dest):
        raise HTTPException(status_code=404, detail="File not found.")
    rel = os.path.relpath(dest, FOLDER).replace("\\", "/")
    basename = os.path.basename(rel)

    parents = load_parents()
    parent_rows = [
        {"id": pid, "page": d.get("page"), "text": d.get("text", ""), "char_len": len(d.get("text", ""))}
        for pid, d in parents.items()
        if (d.get("rel_path") == rel or d.get("source") == basename)
    ]

    children = []
    if state.index:
        for idx, node in iter_document_children(state.index, rel, basename=basename):
            text = (node.get_content(metadata_mode="none") or "").strip()
            meta = node.metadata or {}
            children.append({
                "id": node.node_id,
                "chunk_index": idx,
                "parent_id": meta.get("parent_id"),
                "page": meta.get("page"),
                "char_len": len(text),
                "text": text,
            })

    return {
        "file": rel,
        "parents": parent_rows,
        "children": children,
        "parent_count": len(parent_rows),
        "child_count": len(children),
    }
