import math

from pinecone import Pinecone
from core.config import (
    MAX_PER_DOCUMENT_SEARCH,
    PINECONE_API_KEY,
    PINECONE_DEFAULT_NAMESPACE,
    PINECONE_INDEX_NAME
)
from indexing.embeddings import embed_text, embed_batch
from indexing.chunker import chunk_text

_pc = None
_index = None
BATCH_SIZE = 500
DELETE_BATCH_SIZE = 1000  # Pinecone's limit on ids per delete call


def get_pinecone_index():
    """Get or initialize the Pinecone index connection.
    (Name kept the same as before so no other file needs to change.)"""
    global _pc, _index
    if _pc is None:
        _pc = Pinecone(api_key=PINECONE_API_KEY)
    if _index is None:
        _index = _pc.Index(PINECONE_INDEX_NAME)
    return _index


def client_namespace(client_id: str) -> str:
    """Each client's documents live in their own namespace (isolation)."""
    return f"client-{client_id}"


def chunk_vector_id(document_id: str, chunk_index: int) -> str:
    return f"{document_id}#{chunk_index:05d}"


class IndexingError(RuntimeError):
    """Embedding or upserting a document failed."""


def add_document(
    document_id: str,
    text: str,
    filename: str,
    namespace: str = PINECONE_DEFAULT_NAMESPACE
) -> int:
    """Split a document into chunks and upsert them to Pinecone.

    Returns the number of chunks. Raises IndexingError (after removing any
    chunks already written) so a failed upload never leaves a partial
    document behind.
    """
    chunks = chunk_text(text)
    if not chunks:
        return 0

    try:
        embeddings = embed_batch(chunks)
    except Exception as e:
        raise IndexingError(f"Embedding failed: {e}") from e

    # The filename is metadata (display, citations); the id is the identity.
    metadatas = [
        {
            "document_id": document_id,
            "doc_id": document_id,
            "filename": filename,
            "source": filename,
            "chunk_index": i,
            "text": chunk
        }
        for i, chunk in enumerate(chunks)
    ]
    ids = [chunk_vector_id(document_id, i) for i in range(len(chunks))]

    index = get_pinecone_index()
    written = 0

    try:
        for i in range(0, len(chunks), BATCH_SIZE):
            vectors = list(zip(
                ids[i:i + BATCH_SIZE],
                embeddings[i:i + BATCH_SIZE],
                metadatas[i:i + BATCH_SIZE]
            ))
            index.upsert(vectors=vectors, namespace=namespace)
            written += len(vectors)
    except Exception as e:
        delete_document_vectors(document_id, written, namespace)
        raise IndexingError(f"Storing vectors failed: {e}") from e

    return len(chunks)


def delete_document_vectors(
    document_id: str,
    chunk_count: int | None,
    namespace: str = PINECONE_DEFAULT_NAMESPACE
) -> None:
    """Delete one document's chunks, leaving every other document intact."""
    index = get_pinecone_index()

    if chunk_count:
        ids = [chunk_vector_id(document_id, i) for i in range(chunk_count)]
        for i in range(0, len(ids), DELETE_BATCH_SIZE):
            index.delete(ids=ids[i:i + DELETE_BATCH_SIZE], namespace=namespace)

    # Also sweep by id prefix in case the chunk count is unknown or stale
    # (e.g. a crash mid-upload). Listing is only on serverless indexes.
    try:
        for id_page in index.list(prefix=f"{document_id}#", namespace=namespace):
            if id_page:
                index.delete(ids=list(id_page), namespace=namespace)
    except Exception:
        pass


def _matches_to_chunks(matches) -> list:
    chunks = []
    for match in matches:
        meta = match["metadata"]
        chunks.append({
            "id": match["id"],
            "text": meta.get("text", ""),
            "source": meta.get("filename") or meta.get("source", "unknown"),
            "document_id": meta.get("document_id") or meta.get("doc_id", ""),
            "doc_id": meta.get("document_id") or meta.get("doc_id", ""),
            "chunk_index": meta.get("chunk_index", 0),
            "relevance": match["score"]  # cosine score: already similarity, higher = better
        })
    return chunks


def retrieve_chunks(
    query: str,
    top_k: int = 5,
    namespace: str = PINECONE_DEFAULT_NAMESPACE,
    document_ids: list[str] | None = None
):
    """Retrieve top-k chunks from Pinecone.

    document_ids=None searches every document in the namespace. With a
    selection of several documents, each is searched separately and the
    results merged, so one long document can't crowd out the others.
    """
    query_emb = embed_text(query)
    index = get_pinecone_index()

    def search(k: int, ids: list[str] | None):
        kwargs = {}
        if ids:
            kwargs["filter"] = {"document_id": {"$in": ids}}
        results = index.query(
            vector=query_emb,
            top_k=k,
            namespace=namespace,
            include_metadata=True,
            **kwargs
        )
        return _matches_to_chunks(results["matches"])

    if not document_ids or len(document_ids) == 1 or len(document_ids) > MAX_PER_DOCUMENT_SEARCH:
        return search(top_k, document_ids)

    per_document = max(2, math.ceil(top_k / len(document_ids)))
    merged = {}
    for document_id in document_ids:
        for chunk in search(per_document, [document_id]):
            merged[chunk["id"]] = chunk

    chunks = sorted(merged.values(), key=lambda c: c["relevance"], reverse=True)
    return chunks[:max(top_k, 2 * len(document_ids))]
