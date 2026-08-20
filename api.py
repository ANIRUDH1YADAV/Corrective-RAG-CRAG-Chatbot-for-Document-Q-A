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
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# IN-MEMORY INDEXED FILE TRACKING
# ============================================================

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

    Flow:

        api.py
            ↓
        orchestrator.py
            ↓
        LangGraph
            ↓
        retrieval / evaluation / processing / generation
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
    """

    global _indexed_files

    reset_collection()
    _indexed_files = []

    for file in files:

        suffix = Path(file.filename).suffix
        contents = await file.read()

        tmp_path = None

        try:
            # Create temporary file.
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=suffix
            ) as tmp:

                tmp.write(contents)
                tmp_path = tmp.name

            # Load and parse document.
            text = load_document(tmp_path)

        finally:
            # Remove temporary file.
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

        # Add document to vector store.
        add_document(
            doc_id=file.filename,
            text=text,
            metadata={
                "source": file.filename
            }
        )

        _indexed_files.append(file.filename)

    return {
        "indexed_files": _indexed_files
    }


# ============================================================
# INDEXED FILES ENDPOINT
# ============================================================

@app.get("/indexed-files")
def get_indexed_files():
    return {
        "indexed_files": _indexed_files
    }


# ============================================================
# THRESHOLDS ENDPOINT
# ============================================================

@app.get("/thresholds")
def get_thresholds():
    return {
        "upper_threshold": float(
            os.getenv("UPPER_THRESHOLD", 8.0)
        ),
        "lower_threshold": float(
            os.getenv("LOWER_THRESHOLD", 3.0)
        ),
        "strip_threshold": float(
            os.getenv("STRIP_THRESHOLD", 5.0)
        ),
    }


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health")
def health():
    return {
        "status": "ok"
    }