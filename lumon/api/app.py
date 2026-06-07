from pickle import GET
import uuid #unique request ids 

from contextlib import asynccontextmanager #Used to define startup/shutdown lifecycle logic in FastAPI.


import structlog #A better logging system than print().

from fastapi import FastAPI, Request #creates the web app and requets represents incoming http requests.

from fastapi.middleware.cors import CORSMiddleware #Allows frontend apps (React, etc.) to call  backend.

from fastapi.responses import FileResponse #Serves frontend files like HTML/CSS/JS.

from fastapi.staticfiles import StaticFiles #Used to return files like: index.html, styles.css, etc. from a directory.



from lumon.api.routes import ask, files, health #api endpoints for asking questions, managing files, and checking health status.

from lumon.api.state import state #shared memort ibject

from lumon.chat.engine import build_chat_engine, get_retriever#build_chat_engine() creates ai chat pipeline and get_retriever() → search system (BM25 / vector search)

from lumon.ingest.indexer import FOLDER, init_models, load_or_create_index, sync_new_files  #init_models() initializes AI models, load_or_create_index() loads existing file index or creates new one, sync_new_files() adds new files to the index.

from lumon.ingest.sync import start_watcher #watches the folder for new files and triggers sync to update the index when new files are added.

from lumon.observability.logging import configure_logging #turns onstructured logs and creates a logger i



configure_logging() #set up logging

log = structlog.get_logger(__name__) 
#__name__ becomes "app" (or module name) if imported, and "__main__" 
# if run directly (py app.py), so the logger knows which file the log is coming from.




#refreshes search index when documents change.
def _reload_bm25() -> None:

    retriever = get_retriever()

    if retriever:

        retriever.reload_bm25()





@asynccontextmanager # defines What happens when the server STARTS and STOPS

async def lifespan(app: FastAPI):

    log.info("startup_begin") #logs that the server is starting up. Useful for debugging and monitoring.
    init_models() #load ai models (llm, embeddings, tokenizer)

    state.index = load_or_create_index() #loading xistnng index or creating a new one if it doesnt exist. 

    state.engine = build_chat_engine(state.index) #creates the ai chat pipeline using the index for retrieval.



    state.index_worker.configure( #Configure background worker
        #how to access index
        #how to sync new files
        #how to reload BM25 search

        get_index=lambda: state.index,

        sync_fn=sync_new_files,

        reload_bm25=_reload_bm25,

    )

    await state.index_worker.start() #Runs background thread/task.

    state.index_worker.enqueue_sync_all() #Indexes everything at startup.



    state.observer = start_watcher(FOLDER, state.index_worker.enqueue_path) #Start file watcher

    log.info("startup_ready", health_status=health._health_status()) #log.info("startup_ready")

    yield #yield is where the server actually starts and begins handling requests. Everything before this is startup logic, and everything after this is shutdown logic.



    log.info("shutdown_begin")

    if state.observer:
        #Stop file watcher

        state.observer.stop()

        state.observer.join()

        #Stop background worker

    await state.index_worker.stop()




#This builds the FastAPI app. attaches lifecycle above
def create_app() -> FastAPI:

    application = FastAPI(title="Lumon", lifespan=lifespan)

    application.add_middleware( #Allows frontend apps to call backend.

        CORSMiddleware,

        allow_origins=["*"], #allow ANY website to access API

        allow_methods=["*"], #allow ANY HTTP method (GET, POST, etc.)

        allow_headers=["*"], #allow ANY headers (like auth tokens

    )

    application.mount("/ui", StaticFiles(directory="ui"), name="ui") #serves frontend files. http://localhost:8000/ui



    @application.middleware("http") #This runs for EVERY request.

    async def attach_request_id(request: Request, call_next):

        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4())) #If client sends ID → use it, otherwise generate a new one. 

        structlog.contextvars.clear_contextvars() #Clear logging context

        structlog.contextvars.bind_contextvars(request_id=request_id) #Attach request ID to logs

        response = await call_next(request)  #call the actual API endpoint handler

        response.headers["X-Request-ID"] = request_id #Return ID to client

        return response



    @application.get("/") #when user visits root URL, it serves  frontend page.

    def root():

        return FileResponse("ui/index.html")


    #Include API routes for health checks, asking questions, and file management.
    #registering roots here:
    #application is webserver object, and we are telling it that any requests to /ask should be handled by the ask router, etc.
    application.include_router(health.router)

    application.include_router(ask.router)

    application.include_router(files.router)

    return application

#table of contents for API endpoints:
#POST /ask    → ask_question
#GET  /health → health_check
#POST /files  → file_upload
#FastAPI does NOT search files. Python imports ask.py, files.py, health.py first, creates router objects in memory,
# and include_router() just attaches those pre-built router objects to the main app’s routing table.
"""
FastAPI keeps something like this:

app.routes = [
    Route(path="/", method="GET", endpoint=root),

    Route(path="/ask", method="POST", endpoint=ask_question),

    Route(path="/health", method="GET", endpoint=_health_status),

    Route(path="/files", method="POST", endpoint=upload_file),
]
"""


app = create_app() #main.py unicorn sees this and runs.

