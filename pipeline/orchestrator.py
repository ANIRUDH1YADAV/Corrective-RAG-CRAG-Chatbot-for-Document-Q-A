from pipeline.graph import graph


def answer_query(query: str):
    """
    Public entry point for the Corrective RAG pipeline.

    The API layer calls this function.
    LangGraph handles the actual workflow.
    """

    initial_state = {
        "query": query,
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

    final_state = graph.invoke(
        initial_state
    )

    return (
        final_state["answer"],
        final_state["sources"],
        final_state["trace"]
    )