"""Conversation list (chat history sidebar) stored next to the checkpoints.

LangGraph's checkpoint tables hold each conversation's state; this small
table indexes them per client so the UI can list and switch between chats.

There is no user login yet, so a conversation belongs to a client_id: a
random id the browser generates and keeps. Replace it with the user id once
authentication exists.
"""

from __future__ import annotations

from core.checkpointer import get_pool

TITLE_MAX_CHARS = 60
LIST_LIMIT = 100

_SETUP_SQL = (
    """
    CREATE TABLE IF NOT EXISTS conversations (
        thread_id TEXT PRIMARY KEY,
        client_id TEXT NOT NULL,
        title TEXT NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS conversations_client_updated_idx
        ON conversations (client_id, updated_at DESC)
    """,
)


def setup_conversations() -> None:
    """Create the conversations table if needed (idempotent)."""
    with get_pool().connection() as conn:
        for statement in _SETUP_SQL:
            conn.execute(statement)


def make_title(question: str) -> str:
    title = " ".join(question.split())
    if len(title) > TITLE_MAX_CHARS:
        title = title[: TITLE_MAX_CHARS - 1].rstrip() + "…"
    return title or "New chat"


def get_owner(thread_id: str) -> str | None:
    """client_id that owns a thread, or None if it isn't registered."""
    with get_pool().connection() as conn:
        row = conn.execute(
            "SELECT client_id FROM conversations WHERE thread_id = %s",
            (thread_id,),
        ).fetchone()
    return row["client_id"] if row else None


def touch_conversation(thread_id: str, client_id: str, question: str) -> None:
    """Register a new conversation (titled by its first question) or bump it."""
    with get_pool().connection() as conn:
        conn.execute(
            """
            INSERT INTO conversations (thread_id, client_id, title)
            VALUES (%s, %s, %s)
            ON CONFLICT (thread_id) DO UPDATE
                SET updated_at = now()
                WHERE conversations.client_id = EXCLUDED.client_id
            """,
            (thread_id, client_id, make_title(question)),
        )


def list_conversations(client_id: str) -> list[dict]:
    """A client's conversations, most recently active first."""
    with get_pool().connection() as conn:
        rows = conn.execute(
            """
            SELECT thread_id, title, created_at, updated_at
            FROM conversations
            WHERE client_id = %s
            ORDER BY updated_at DESC
            LIMIT %s
            """,
            (client_id, LIST_LIMIT),
        ).fetchall()
    return [
        {
            "thread_id": row["thread_id"],
            "title": row["title"],
            "created_at": row["created_at"].isoformat(),
            "updated_at": row["updated_at"].isoformat(),
        }
        for row in rows
    ]


def remove_conversation_entry(thread_id: str) -> None:
    with get_pool().connection() as conn:
        conn.execute("DELETE FROM conversations WHERE thread_id = %s", (thread_id,))
