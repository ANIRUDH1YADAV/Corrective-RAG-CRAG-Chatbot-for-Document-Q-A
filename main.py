import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    Header,
    HTTPException,
    Path as PathParam
)
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from core.checkpointer import (
    close_checkpointer,
    get_checkpointer,
    init_checkpointer
)
from core.conversations import (
    get_owner,
    list_conversations,
    remove_conversation_entry,
    touch_conversation
)
from pipeline.orchestrator import (
    answer_query,
    delete_conversation,
    get_conversation
)
from core.documents import list_documents
from indexing.document_service import (
    DocumentNotFound,
    delete_document,
    ingest_file,
    resolve_scope
)
from core.config import (
    LOWER_THRESHOLD,
    MAX_FILES_PER_UPLOAD,
    MAX_UPLOAD_MB,
    STRIP_THRESHOLD,
    UPPER_THRESHOLD
)


# ============================================================
# FASTAPI APPLICATION
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Open the Postgres checkpointer pool on startup, close it on shutdown.
    """

    init_checkpointer()

    try:
        yield
    finally:
        close_checkpointer()


app = FastAPI(
    title="Corrective RAG API",
    lifespan=lifespan
)


# Clients should send random UUIDs; anyone holding a thread_id or client id
# can read those conversations, so they must not be guessable.
THREAD_ID_PATTERN = r"^[A-Za-z0-9_-]{8,128}$"

# Server-generated uuid4 hex.
DOCUMENT_ID_PATTERN = r"^[0-9a-f]{32}$"

PERSISTENCE_DISABLED = "Conversation persistence is disabled (DATABASE_URL not set)."


def require_persistence() -> None:
    if get_checkpointer() is None:
        raise HTTPException(status_code=503, detail=PERSISTENCE_DISABLED)


def check_access(thread_id: str, client_id: str | None) -> None:
    """
    A conversation registered to a client is only visible to that client.

    Unregistered threads (created without X-Client-Id) stay accessible by
    thread_id alone. 404 rather than 403, so ids of other clients' chats
    can't be probed.
    """

    owner = get_owner(thread_id)

    if owner is not None and owner != client_id:
        raise HTTPException(status_code=404, detail="Conversation not found.")


# Browser-generated id that groups a user's chats until real auth exists.
ClientIdHeader = Header(
    default=None,
    alias="X-Client-Id",
    pattern=THREAD_ID_PATTERN
)


# ============================================================
# CORS CONFIGURATION
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# REQUEST / RESPONSE MODELS
# ============================================================

class QueryRequest(BaseModel):
    question: str
    # Stable id for the conversation. Omit it to start a new one; the
    # response returns the id to send with follow-up questions.
    thread_id: str | None = Field(
        default=None,
        pattern=THREAD_ID_PATTERN
    )
    # Limit retrieval to these of the client's documents; empty or omitted
    # searches all of them.
    document_ids: list[str] = Field(
        default_factory=list,
        max_length=100
    )


class QueryResponse(BaseModel):
    answer: str
    sources: list
    trace: dict
    # None when persistence is disabled (no DATABASE_URL).
    thread_id: str | None = None
    # The documents actually searched (after dropping deleted ones).
    document_ids: list[str] = []


class ConversationResponse(BaseModel):
    thread_id: str
    messages: list


class ConversationSummary(BaseModel):
    thread_id: str
    title: str
    created_at: str
    updated_at: str


class ConversationListResponse(BaseModel):
    conversations: list[ConversationSummary]


# ============================================================
# QUERY ENDPOINT
# ============================================================

@app.post("/query", response_model=QueryResponse)
def query(
    request: QueryRequest,
    client_id: str | None = ClientIdHeader
):
    """
    Process a user's question through the Corrective RAG pipeline.

    Flow:

        api.py
            ↓
        orchestrator.py
            ↓
        LangGraph
            ↓
        retrieval / evaluation / processing / generation
    """

    thread_id = None

    if get_checkpointer() is not None:

        thread_id = request.thread_id or str(uuid.uuid4())

        if request.thread_id:
            check_access(thread_id, client_id)

    # Only this client's documents are searchable; selected ids that no
    # longer exist (e.g. deleted since the chat started) are dropped.
    namespace, document_ids, missing = resolve_scope(
        client_id,
        request.document_ids
    )

    if request.document_ids and not document_ids:
        raise HTTPException(
            status_code=409,
            detail="The selected documents no longer exist. Choose other documents or search all."
        )

    answer, sources, trace = answer_query(
        request.question,
        thread_id=thread_id,
        namespace=namespace,
        document_ids=document_ids
    )

    if missing:
        trace = {**trace, "missing_document_ids": missing}

    # Register the chat in the client's history (titled by its first
    # question) and move it to the top.
    if thread_id and client_id:
        touch_conversation(
            thread_id,
            client_id,
            request.question
        )

    return {
        "answer": answer,
        "sources": sources,
        "trace": trace,
        "thread_id": thread_id,
        "document_ids": document_ids
    }


# ============================================================
# CONVERSATION ENDPOINTS
# ============================================================

@app.get(
    "/conversations",
    response_model=ConversationListResponse
)
def read_conversations(
    client_id: str | None = ClientIdHeader
):
    """
    The client's chats, most recently active first (chat history sidebar).
    """

    require_persistence()

    if not client_id:
        raise HTTPException(
            status_code=400,
            detail="X-Client-Id header is required."
        )

    return {
        "conversations": list_conversations(client_id)
    }


@app.get(
    "/conversations/{thread_id}",
    response_model=ConversationResponse
)
def read_conversation(
    thread_id: str = PathParam(pattern=THREAD_ID_PATTERN),
    client_id: str | None = ClientIdHeader
):
    """
    Restore a conversation's message history from Postgres.
    """

    require_persistence()
    check_access(thread_id, client_id)

    messages = get_conversation(thread_id)

    return {
        "thread_id": thread_id,
        "messages": messages
    }


@app.delete("/conversations/{thread_id}")
def remove_conversation(
    thread_id: str = PathParam(pattern=THREAD_ID_PATTERN),
    client_id: str | None = ClientIdHeader
):
    """
    Permanently delete a conversation's stored state.
    """

    require_persistence()
    check_access(thread_id, client_id)

    delete_conversation(thread_id)
    remove_conversation_entry(thread_id)

    return {
        "thread_id": thread_id,
        "deleted": True
    }


# ============================================================
# DOCUMENT ENDPOINTS
# ============================================================

def require_client(client_id: str | None) -> str:
    """Documents are private to a client; the header scopes everything."""

    if not client_id:
        raise HTTPException(
            status_code=400,
            detail="X-Client-Id header is required."
        )

    return client_id


@app.post("/upload")
async def upload_documents(
    files: list[UploadFile] = File(...),
    client_id: str | None = ClientIdHeader
):
    """
    Add documents to the client's library. Existing documents are never
    removed. Each file is indexed independently and reported separately,
    so one bad file doesn't fail the rest.
    """

    client_id = require_client(client_id)

    if len(files) > MAX_FILES_PER_UPLOAD:
        raise HTTPException(
            status_code=400,
            detail=f"Upload at most {MAX_FILES_PER_UPLOAD} files at a time."
        )

    results = []

    for file in files:

        # Read at most one byte over the limit, so huge files are rejected
        # without being loaded into memory in full.
        data = await file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)

        # Parsing and embedding are blocking: keep them off the event loop.
        results.append(
            await run_in_threadpool(
                ingest_file,
                client_id,
                file.filename,
                file.content_type,
                data
            )
        )

    documents = list_documents(client_id)

    return {
        "results": results,
        "documents": documents,
        # Kept for older clients (e.g. the Streamlit UI).
        "indexed_files": [d["filename"] for d in documents if d["status"] == "indexed"]
    }


@app.get("/documents")
def read_documents(
    client_id: str | None = ClientIdHeader
):
    """
    The client's documents, newest first.
    """

    return {
        "documents": list_documents(require_client(client_id))
    }


@app.delete("/documents/{document_id}")
def remove_document(
    document_id: str = PathParam(pattern=DOCUMENT_ID_PATTERN),
    client_id: str | None = ClientIdHeader
):
    """
    Delete one document (its vectors and record). Other documents and
    other clients' documents are untouched.
    """

    try:
        delete_document(require_client(client_id), document_id)
    except DocumentNotFound:
        raise HTTPException(status_code=404, detail="Document not found.")

    return {
        "document_id": document_id,
        "deleted": True
    }


@app.get("/indexed-files")
def get_indexed_files(
    client_id: str | None = ClientIdHeader
):
    """
    Filenames of the client's indexed documents (kept for older clients).
    """

    if not client_id:
        return {"indexed_files": []}

    return {
        "indexed_files": [
            d["filename"]
            for d in list_documents(client_id)
            if d["status"] == "indexed"
        ]
    }


# ============================================================
# THRESHOLDS ENDPOINT
# ============================================================

@app.get("/thresholds")
def get_thresholds():
    return {
        "upper_threshold": UPPER_THRESHOLD,
        "lower_threshold": LOWER_THRESHOLD,
        "strip_threshold": STRIP_THRESHOLD,
    }


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health")
def health():
    return {
        "status": "ok",
        "persistence": get_checkpointer() is not None
    }