import os
import shutil
import traceback

from fastapi import FastAPI, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.indexer import load_or_create_index, sync_new_files, FOLDER
from app.chat import build_chat_engine, ask
import app.chat as _chat_module
from app.watcher import start_watcher

app = FastAPI(title="Lumon")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/ui", StaticFiles(directory="ui"), name="ui")

index    = None
engine   = None
observer = None


@app.on_event("startup")
def startup():
    global index, engine, observer
    print("Starting Lumon…")
    index    = load_or_create_index()
    sync_new_files(index)
    engine   = build_chat_engine(index)
    observer = start_watcher(FOLDER, index, _on_file_change)
    print("Lumon ready.")


def _on_file_change(idx):
    sync_new_files(idx)
    if _chat_module._retriever:
        _chat_module._retriever.reload_bm25()


@app.on_event("shutdown")
def shutdown():
    if observer:
        observer.stop()
        observer.join()


@app.get("/")
def root():
    return FileResponse("ui/index.html")


@app.get("/health")
def health():
    return {"status": "ok", "model": os.getenv("LLM_MODEL")}


class Question(BaseModel):
    question: str


@app.post("/ask")
def ask_question(body: Question):
    if not body.question.strip():
        return {"answer": "Please ask a question.", "sources": [], "metadata": {}}
    try:
        result = ask(engine, index, body.question)
        answer   = result[0]
        sources  = result[1] if len(result) > 1 else []
        metadata = result[2] if len(result) > 2 else {}
        return {"answer": answer, "sources": sources, "metadata": metadata}
    except Exception as e:
        print(f"\n[ERROR] ask() failed for question: {body.question!r}")
        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={"answer": f"Internal error: {str(e)}", "sources": [], "metadata": {}}
        )


@app.post("/upload")
def upload_file(file: UploadFile = File(...)):
    dest = os.path.join(FOLDER, file.filename)
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)
    sync_new_files(index)
    if _chat_module._retriever:
        _chat_module._retriever.reload_bm25()
    return {"message": f"{file.filename} uploaded and indexed successfully."}


@app.get("/files")
def list_files():
    files = []
    for root, _, fnames in os.walk(FOLDER):
        for fname in fnames:
            if not fname.startswith("."):
                fpath = os.path.join(root, fname)
                files.append({
                    "name":    fname,
                    "size_kb": round(os.path.getsize(fpath) / 1024, 1),
                })
    return {"files": files, "total": len(files)}