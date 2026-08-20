import os
import tempfile
from pathlib import Path

from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from pipeline.orchestrator import answer_query
from indexing.document_loader import load_document
from indexing.vector_store import add_document, reset_collection


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(title="Corrective RAG API")


# ============================================================
# CORS CONFIGURATION
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # TODO: replace with your Vercel URL once deployed
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# IN-MEMORY INDEXED FILE TRACKING
# ============================================================

# Keeps track of currently indexed filenames.
# This state exists only for the lifetime of the server process.
_indexed_files = []


# ============================================================
# REQUEST / RESPONSE MODELS
# ============================================================

class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    answer: str
    sources: list
    trace: dict


# ============================================================
# QUERY ENDPOINT
# ============================================================

@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    """
    Process a user's question through the Corrective RAG pipeline.

    The actual RAG workflow is handled by:

        api.py
            ↓
        orchestrator.py
            ↓
        LangGraph
            ↓
        retrieval / evaluation / processing / generation

    The API layer only receives the request and returns the result.
    """

    answer, sources, trace = answer_query(
        request.question
    )

    return {
        "answer": answer,
        "sources": sources,
        "trace": trace
    }


# ============================================================
# DOCUMENT UPLOAD ENDPOINT
# ============================================================

@app.post("/upload")
async def upload_documents(files: list[UploadFile] = File(...)):
    """
    Clear the existing vector collection and index all uploaded files.

    Each uploaded file is:
        1. Saved temporarily
        2. Parsed into text
        3. Added to the vector store
        4. Removed from the temporary filesystem
    """

    global _indexed_files

    # Clear existing indexed documents.
    reset_collection()

    # Reset tracked filenames.
    _indexed_files = []

    for file in files:

        # Preserve the uploaded file's extension.
        suffix = Path(file.filename).suffix

        # Read uploaded file contents.
        contents = await file.read()

        # Create a temporary file.
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as tmp:

            tmp.write(contents)
            tmp_path = tmp.name

        try:
            # Convert the document into plain text.
            text = load_document(tmp_path)

        finally:
            # Always remove the temporary file,
            # even if document loading raises an exception.
            os.unlink(tmp_path)

        # Add document to the vector store.
        add_document(
            doc_id=file.filename,
            text=text,
            metadata={
                "source": file.filename
            }
        )

        # Track the successfully indexed filename.
        _indexed_files.append(file.filename)

    return {
        "indexed_files": _indexed_files
    }


# ============================================================
# INDEXED FILES ENDPOINT
# ============================================================

@app.get("/indexed-files")
def get_indexed_files():
    """
    Return the filenames currently tracked as indexed.
    """

    return {
        "indexed_files": _indexed_files
    }


# ============================================================
# THRESHOLDS ENDPOINT
# ============================================================

@app.get("/thresholds")
def get_thresholds():
    """
    Return the current Corrective RAG threshold configuration.

    Environment variables override the defaults.
    """

    return {
        "upper_threshold": float(
            os.getenv(
                "UPPER_THRESHOLD",
                8.0
            )
        ),
        "lower_threshold": float(
            os.getenv(
                "LOWER_THRESHOLD",
                3.0
            )
        ),
        "strip_threshold": float(
            os.getenv(
                "STRIP_THRESHOLD",
                5.0
            )
        ),
    }


# ============================================================
# HEALTH CHECK ENDPOINT
# ============================================================

@app.get("/health")
def health():
    """
    Basic health-check endpoint.
    """

    return {
        "status": "ok"
    }