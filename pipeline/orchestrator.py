from core.checkpointer import get_checkpointer
from pipeline.graph import build_graph, graph


_persistent_graph = None
_persistent_checkpointer = None


def get_persistent_graph():
    """
    Graph compiled with the Postgres checkpointer, or None when persistence
    is disabled (DATABASE_URL unset or checkpointer not initialised).
    """

    global _persistent_graph, _persistent_checkpointer

    checkpointer = get_checkpointer()

    if checkpointer is None:
        return None

    # Recompile if the checkpointer was re-initialised.
    if checkpointer is not _persistent_checkpointer:
        _persistent_graph = build_graph(checkpointer)
        _persistent_checkpointer = checkpointer

    return _persistent_graph


def _thread_config(thread_id: str) -> dict:
    return {
        "configurable": {
            "thread_id": thread_id
        }
    }


def build_initial_state(
    query: str,
    namespace: str | None = None,
    document_ids: list | None = None
) -> dict:
    """
    Empty graph state for a query (shared with the offline evals).
    """

    return {
        "query": query,
        "standalone_query": None,
        "about_conversation": False,
        # Set every turn so a restored thread never reuses an old scope.
        "namespace": namespace,
        "document_ids": list(document_ids or []),
        "retrieved_chunks": [],
        "chunk_scores": [],
        "classification": None,
        "refined_local": [],
        "web_search_used": False,
        "rewritten_query": None,
        "web_results": [],
        "context_pieces": [],
        "final_context": "",
        "sources": [],
        "answer": "",
        "trace": {
            "query": query,
            "standalone_query": None,
            "retrieved_chunks": [],
            "chunk_scores": [],
            "classification": None,
            "refined_local": [],
            "web_search_used": False,
            "web_results": [],
            "final_context": "",
            "sources": []
        }
    }


def answer_query(
    query: str,
    thread_id: str | None = None,
    namespace: str | None = None,
    document_ids: list | None = None
):
    """
    Public entry point for the Corrective RAG pipeline.

    The API layer calls this function.
    LangGraph handles the actual workflow.

    With a thread_id and persistence enabled, the conversation's previous
    state is restored from Postgres and this turn is appended to it.
    namespace/document_ids limit retrieval to the client's (selected) documents.
    """

    persistent_graph = get_persistent_graph()
    initial_state = build_initial_state(query, namespace, document_ids)

    if thread_id and persistent_graph is not None:

        final_state = persistent_graph.invoke(
            initial_state,
            config=_thread_config(thread_id),
            # One checkpoint per turn instead of one per node: far fewer
            # writes to the hosted database. A turn that fails midway is
            # not saved.
            durability="exit"
        )

    else:

        final_state = graph.invoke(
            initial_state
        )

    return (
        final_state["answer"],
        final_state["sources"],
        final_state["trace"]
    )


def get_conversation(thread_id: str) -> list | None:
    """
    Stored message history for a thread.

    Returns None when persistence is disabled, [] for an unknown thread.
    """

    persistent_graph = get_persistent_graph()

    if persistent_graph is None:
        return None

    snapshot = persistent_graph.get_state(
        _thread_config(thread_id)
    )

    return list(
        snapshot.values.get("messages", [])
    )


def delete_conversation(thread_id: str) -> bool:
    """
    Delete every checkpoint of a thread. False when persistence is disabled.
    """

    checkpointer = get_checkpointer()

    if checkpointer is None:
        return False

    checkpointer.delete_thread(thread_id)

    return True
