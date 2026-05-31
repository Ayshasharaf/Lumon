import os
import shutil

from fastapi import APIRouter, File, UploadFile

from lumon.ingest.indexer import FOLDER
from lumon.api.routes.health import _health_status
from lumon.api.state import state

router = APIRouter()


@router.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    dest = os.path.join(FOLDER, file.filename)
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)
    state.index_worker.enqueue_path(dest)
    return {
        "message": f"{file.filename} uploaded; indexing queued.",
        "status": _health_status(),
    }


@router.get("/files")
def list_files():
    files = []
    for root, _, fnames in os.walk(FOLDER):
        for fname in fnames:
            if not fname.startswith("."):
                fpath = os.path.join(root, fname)
                files.append({
                    "name": fname,
                    "size_kb": round(os.path.getsize(fpath) / 1024, 1),
                })
    return {"files": files, "total": len(files)}
