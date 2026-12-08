"""Upload, delete and scope documents for one client.

Every upload adds documents; nothing existing is replaced or cleared. Each
file gets a fresh document_id (uuid), and its chunks live in the client's
own Pinecone namespace.
"""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
import uuid
from pathlib import Path

from core import documents as registry
from core.config import MAX_UPLOAD_MB
from indexing.document_loader import SUPPORTED_EXTENSIONS, DocumentLoadError, load_document
from indexing.vector_store import (
    IndexingError,
    add_document,
    client_namespace,
    delete_document_vectors
)

logger = logging.getLogger(__name__)


class DocumentNotFound(LookupError):
    pass


def _clean_filename(filename: str | None) -> str:
    # Keep only the base name (browsers may send paths); it's display metadata.
    name = Path((filename or "").replace("\\", "/")).name.strip()
    return name[:255] or "untitled"


def _failure(filename: str, message: str) -> dict:
    return {"filename": filename, "status": "failed", "error": message}


def ingest_file(client_id: str, filename: str | None, content_type: str | None, data: bytes) -> dict:
    """Index one uploaded file. Never raises: returns a per-file result."""
    filename = _clean_filename(filename)
    suffix = Path(filename).suffix.lower()

    if suffix not in SUPPORTED_EXTENSIONS:
        return _failure(filename, f"Unsupported file type. Use {', '.join(SUPPORTED_EXTENSIONS)}.")
    if not data:
        return _failure(filename, "The file is empty.")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        return _failure(filename, f"The file is larger than {MAX_UPLOAD_MB} MB.")

    content_hash = hashlib.sha256(data).hexdigest()
    existing = registry.find_by_hash(client_id, content_hash)
    if existing:
        # Same bytes already indexed for this client: don't embed twice.
        return {"filename": filename, "status": "duplicate", "document": registry.public(existing)}

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        text = load_document(tmp_path)
    except DocumentLoadError as error:
        return _failure(filename, str(error))
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)

    if not text or not text.strip():
        return _failure(filename, "No text could be extracted (is it a scanned/image-only PDF?).")

    document_id = uuid.uuid4().hex
    namespace = client_namespace(client_id)

    try:
        registry.create_document(document_id, client_id, filename, content_type, len(data), content_hash)
    except Exception:
        logger.exception("Registering document %s failed", filename)
        return _failure(filename, "Could not save the document record. Please try again.")

    try:
        chunk_count = add_document(document_id, text, filename, namespace=namespace)
        if chunk_count == 0:
            raise IndexingError("No text chunks were produced.")
        registry.mark_indexed(document_id, chunk_count)
    except Exception as error:
        logger.exception("Indexing %s (%s) failed", filename, document_id)
        # add_document already removed partial chunks on IndexingError; sweep anyway.
        try:
            delete_document_vectors(document_id, None, namespace)
        except Exception:
            logger.exception("Cleanup of %s failed", document_id)
        registry.delete_document_entry(document_id)
        message = str(error) if isinstance(error, IndexingError) else "Indexing failed."
        return _failure(filename, message)

    document = registry.get_document(client_id, document_id)
    return {"filename": filename, "status": "indexed", "document": registry.public(document)}


def delete_document(client_id: str, document_id: str) -> None:
    """Delete one document's vectors and record. Other documents are untouched."""
    document = registry.get_document(client_id, document_id)
    if document is None:
        raise DocumentNotFound(document_id)
    delete_document_vectors(document_id, document["chunk_count"], client_namespace(client_id))
    registry.delete_document_entry(document_id)


def resolve_scope(client_id: str | None, document_ids: list[str] | None) -> tuple[str, list[str], list[str]]:
    """Namespace and validated document ids for a query.

    Returns (namespace, ids_to_search, missing_ids). Only this client's
    indexed documents are ever searchable; unknown or other clients' ids
    end up in missing_ids.
    """
    if not client_id:
        # No client: nothing of anyone's is searchable (web fallback only).
        return "anonymous", [], list(document_ids or [])

    namespace = client_namespace(client_id)
    if not document_ids:
        return namespace, [], []

    valid, missing = [], []
    for document_id in dict.fromkeys(document_ids):
        document = registry.get_document(client_id, document_id)
        (valid if document and document["status"] == "indexed" else missing).append(document_id)
    return namespace, valid, missing
