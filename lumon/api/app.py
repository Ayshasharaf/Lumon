import uuid
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from lumon.db import init_db
from lumon.api.routes import ask, chat, files, health, settings
from lumon.api.state import state
from lumon.chat.engine import build_chat_engine, get_retriever
from lumon.ingest.indexer import FOLDER, init_models, load_or_create_index, sync_new_files
from lumon.ingest.sync import load_parents, start_watcher
from lumon.observability.logging import configure_logging

configure_logging()
log = structlog.get_logger(__name__)


def _reload_bm25() -> None:
    retriever = get_retriever()
    if retriever:
        retriever.reload_bm25()
        retriever.invalidate_cache()
    state.parents = load_parents()


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("startup_begin")
    init_db()
    init_models()

    state.index = load_or_create_index()
    state.engine = build_chat_engine(state.index)
    state.parents = load_parents()

    state.index_worker.configure(
        get_index=lambda: state.index,
        sync_fn=sync_new_files,
        reload_bm25=_reload_bm25,
    )

    await state.index_worker.start()
    state.index_worker.enqueue_sync_all()

    state.observer = start_watcher(
        FOLDER,
        state.index_worker.enqueue_path,
        state.index_worker.enqueue_sync_all,
    )
    log.info("startup_ready", health_status=health._health_status())

    yield

    log.info("shutdown_begin")
    if state.observer:
        state.observer.stop()
        state.observer.join()
    await state.index_worker.stop()


def create_app() -> FastAPI:
    application = FastAPI(title="Lumon", lifespan=lifespan)

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.mount("/ui", StaticFiles(directory="ui"), name="ui")

    @application.middleware("http")
    async def attach_request_id(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response

    @application.get("/")
    def root():
        return FileResponse("ui/index.html")

    application.include_router(health.router)
    application.include_router(ask.router)
    application.include_router(files.router)
    application.include_router(settings.router)
    application.include_router(chat.router)

    return application


app = create_app()