from indexing.vector_store import retrieve_chunks
from core.config import PINECONE_DEFAULT_NAMESPACE, TOP_K_DOCUMENTS


def get_relevant_chunks(
    query: str,
    namespace: str | None = None,
    document_ids: list[str] | None = None
):
    """Retrieve top‑k chunks, optionally limited to selected documents."""
    return retrieve_chunks(
        query,
        top_k=TOP_K_DOCUMENTS,
        namespace=namespace or PINECONE_DEFAULT_NAMESPACE,
        document_ids=document_ids or None
    )
