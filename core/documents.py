"""Registry of uploaded documents (who owns what, and its indexing status).

Stored in the same Postgres as the chat checkpoints. Without DATABASE_URL it
falls back to process memory (lost on restart), like chat history does.

A document is identified by its document_id; the filename is only metadata,
so two files with the same name never collide.
"""

from __future__ import annotations

import threading
from datetime import datetime, timezone

from core.checkpointer import get_pool

_SETUP_SQL = (
    """
    CREATE TABLE IF NOT EXISTS documents (
        document_id TEXT PRIMARY KEY,
        client_id TEXT NOT NULL,
        filename TEXT NOT NULL,
        content_type TEXT,
        size_bytes BIGINT NOT NULL DEFAULT 0,
        content_hash TEXT NOT NULL,
        chunk_count INTEGER NOT NULL DEFAULT 0,
        status TEXT NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS documents_client_created_idx
        ON documents (client_id, created_at DESC)
    """,
)

_COLUMNS = (
    "document_id, client_id, filename, content_type, size_bytes, "
    "content_hash, chunk_count, status, created_at"
)

# In-memory fallback: document_id -> row
_memory: dict[str, dict] = {}
_memory_lock = threading.Lock()


def setup_documents() -> None:
    """Create the documents table if needed (idempotent)."""
    with get_pool().connection() as conn:
        for statement in _SETUP_SQL:
            conn.execute(statement)


def _to_public(row: dict) -> dict:
    created = row["created_at"]
    return {
        "document_id": row["document_id"],
        "filename": row["filename"],
        "content_type": row.get("content_type"),
        "size_bytes": row["size_bytes"],
        "chunk_count": row["chunk_count"],
        "status": row["status"],
        "created_at": created.isoformat() if isinstance(created, datetime) else created,
    }


def create_document(
    document_id: str,
    client_id: str,
    filename: str,
    content_type: str | None,
    size_bytes: int,
    content_hash: str,
) -> None:
    """Register a document as 'processing' before it is indexed."""
    pool = get_pool()
    if pool is None:
        with _memory_lock:
            _memory[document_id] = {
                "document_id": document_id,
                "client_id": client_id,
                "filename": filename,
                "content_type": content_type,
                "size_bytes": size_bytes,
                "content_hash": content_hash,
                "chunk_count": 0,
                "status": "processing",
                "created_at": datetime.now(timezone.utc),
            }
        return
    with pool.connection() as conn:
        conn.execute(
            """
            INSERT INTO documents
                (document_id, client_id, filename, content_type, size_bytes, content_hash, status)
            VALUES (%s, %s, %s, %s, %s, %s, 'processing')
            """,
            (document_id, client_id, filename, content_type, size_bytes, content_hash),
        )


def mark_indexed(document_id: str, chunk_count: int) -> None:
    pool = get_pool()
    if pool is None:
        with _memory_lock:
            if document_id in _memory:
                _memory[document_id].update(status="indexed", chunk_count=chunk_count)
        return
    with pool.connection() as conn:
        conn.execute(
            "UPDATE documents SET status = 'indexed', chunk_count = %s WHERE document_id = %s",
            (chunk_count, document_id),
        )


def get_document(client_id: str, document_id: str) -> dict | None:
    """A document owned by this client, or None (also for other clients' ids)."""
    pool = get_pool()
    if pool is None:
        row = _memory.get(document_id)
        return dict(row) if row and row["client_id"] == client_id else None
    with pool.connection() as conn:
        return conn.execute(
            f"SELECT {_COLUMNS} FROM documents WHERE document_id = %s AND client_id = %s",
            (document_id, client_id),
        ).fetchone()


def find_by_hash(client_id: str, content_hash: str) -> dict | None:
    """An already-indexed document of this client with identical content."""
    pool = get_pool()
    if pool is None:
        for row in _memory.values():
            if (row["client_id"] == client_id and row["content_hash"] == content_hash
                    and row["status"] == "indexed"):
                return dict(row)
        return None
    with pool.connection() as conn:
        return conn.execute(
            f"""
            SELECT {_COLUMNS} FROM documents
            WHERE client_id = %s AND content_hash = %s AND status = 'indexed'
            ORDER BY created_at LIMIT 1
            """,
            (client_id, content_hash),
        ).fetchone()


def list_documents(client_id: str) -> list[dict]:
    """The client's documents, newest first."""
    pool = get_pool()
    if pool is None:
        rows = [dict(r) for r in _memory.values() if r["client_id"] == client_id]
        rows.sort(key=lambda r: r["created_at"], reverse=True)
    else:
        with pool.connection() as conn:
            rows = conn.execute(
                f"SELECT {_COLUMNS} FROM documents WHERE client_id = %s ORDER BY created_at DESC",
                (client_id,),
            ).fetchall()
    return [_to_public(row) for row in rows]


def delete_document_entry(document_id: str) -> None:
    pool = get_pool()
    if pool is None:
        with _memory_lock:
            _memory.pop(document_id, None)
        return
    with pool.connection() as conn:
        conn.execute("DELETE FROM documents WHERE document_id = %s", (document_id,))


def public(row: dict) -> dict:
    return _to_public(row)
