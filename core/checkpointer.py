"""PostgreSQL-backed LangGraph checkpointer.

Persists graph state per conversation (thread_id) in a hosted Postgres such as
Neon or Supabase, so conversations survive across requests and restarts.

Set DATABASE_URL in .env, e.g.
    postgresql://user:password@host/dbname?sslmode=require

Without DATABASE_URL the app runs statelessly, as before.
"""

# from __future__ import annotations

import logging

from core.config import DATABASE_URL, DATABASE_POOL_MAX_SIZE

logger = logging.getLogger(__name__)

_pool = None
_checkpointer = None


def init_checkpointer():
    """Open the connection pool and create the checkpoint tables if needed.

    Call once at application startup. Returns None when DATABASE_URL is unset.
    """
    global _pool, _checkpointer

    if _checkpointer is not None:
        return _checkpointer
    if not DATABASE_URL:
        logger.warning("DATABASE_URL is not set; conversation state will not persist.")
        return None

    from langgraph.checkpoint.postgres import PostgresSaver
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool

    _pool = ConnectionPool(
        conninfo=DATABASE_URL,
        min_size=1,
        max_size=DATABASE_POOL_MAX_SIZE,
        kwargs={
            # Required by PostgresSaver.
            "autocommit": True,
            "row_factory": dict_row,
            # Neon/Supabase poolers (PgBouncer transaction mode) don't
            # support server-side prepared statements.
            "prepare_threshold": None,
        },
        # Hosted databases drop idle connections (Neon scales to zero), so
        # verify each connection before handing it out.
        check=ConnectionPool.check_connection,
        open=True,
    )
    checkpointer = PostgresSaver(_pool)
    # Idempotent: creates tables and runs migrations on first use.
    checkpointer.setup()

    from core.conversations import setup_conversations
    from core.documents import setup_documents

    setup_conversations()
    setup_documents()
    _checkpointer = checkpointer
    logger.info("PostgreSQL checkpointer ready.")
    return _checkpointer


def get_checkpointer():
    """The active checkpointer, or None when persistence is disabled."""
    return _checkpointer


def get_pool():
    """The shared connection pool (None when persistence is disabled)."""
    return _pool


def close_checkpointer() -> None:
    """Close the connection pool. Call at application shutdown."""
    global _pool, _checkpointer

    if _pool is not None:
        _pool.close()
    _pool = None
    _checkpointer = None
