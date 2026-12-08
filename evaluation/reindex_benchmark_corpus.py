"""Rebuild the benchmark namespace that deepeval_retrieval_benchmark queries.

App uploads go to per-client namespaces and skip duplicate files, so they
never refresh the benchmark corpus. Run this after changing the chunker so
the retriever evaluation scores the new chunks.

Usage:
    python -m evaluation.reindex_benchmark_corpus path/to/doc.pdf [more files]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from core.config import PINECONE_DEFAULT_NAMESPACE
from indexing.document_loader import load_document
from indexing.vector_store import add_document, get_pinecone_index


def reindex(files: list[str], namespace: str) -> None:
    index = get_pinecone_index()
    try:
        index.delete(delete_all=True, namespace=namespace)
        print(f"Cleared namespace '{namespace}'.")
    except Exception as error:
        # Pinecone returns 404 when the namespace doesn't exist yet.
        print(f"Namespace '{namespace}' was not cleared (fine if new): {error}")

    for file_path in files:
        path = Path(file_path)
        text = load_document(str(path))
        chunk_count = add_document(path.name, text, path.name, namespace=namespace)
        print(f"Indexed {path.name}: {chunk_count} chunks.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Re-chunk and re-index the retriever benchmark corpus."
    )
    parser.add_argument("files", nargs="+")
    parser.add_argument("--namespace", default=PINECONE_DEFAULT_NAMESPACE)
    args = parser.parse_args()
    reindex(args.files, args.namespace)


if __name__ == "__main__":
    main()
