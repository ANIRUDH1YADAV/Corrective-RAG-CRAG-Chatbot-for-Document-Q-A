from typing import TypedDict, Optional, Any

from langgraph.graph import StateGraph, START, END

from retrieval.retriever import get_relevant_chunks
from retrieval.web_search import web_search

from evaluation.document_scorer import score_document_relevance
from evaluation.decision import classify_documents

from processing.stripper import split_sentences
from processing.filter import filter_strips
from processing.merger import merge_kept_strips

from generation.generator import generate_answer

from utils.prompts import REWRITE_PROMPT

from core.groq_client import get_groq_client
from core.config import LOWER_THRESHOLD, UPPER_THRESHOLD, EVALUATOR_MODEL


# ============================================================
# 1. GRAPH STATE
# ============================================================

class RAGState(TypedDict, total=False):
    """
    Shared state passed between LangGraph nodes.
    """

    query: str

    retrieved_chunks: list
    chunk_scores: list

    classification: Optional[str]

    refined_local: list

    web_search_used: bool
    rewritten_query: Optional[str]
    web_results: list

    context_pieces: list
    final_context: str

    sources: list

    answer: str

    trace: dict


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def rewrite_query(query: str) -> str:
    """
    Rewrite the user's query before web search.
    """

    client = get_groq_client()

    prompt = REWRITE_PROMPT.format(query=query)

    response = client.chat.completions.create(
        model=EVALUATOR_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.7,
        max_tokens=100,
        extra_body={
            "reasoning_effort": "none"
        }
    )

    return response.choices[0].message.content.strip()


def refine_document(
    doc: dict,
    query: str,
    doc_score: float = None
):
    """
    Split a document into sentences, filter irrelevant sentences,
    then merge the useful sentences.
    """

    strips = split_sentences(doc["text"])

    kept = filter_strips(query, strips)

    if not kept:

        # If the document itself is highly relevant,
        # preserve the whole document.
        if doc_score and doc_score >= UPPER_THRESHOLD:
            return {
                "text": doc["text"],
                "source": doc.get(
                    "source",
                    doc.get("url", "unknown")
                ),
                "strips_used": [
                    doc["text"][:200] + "..."
                ]
            }

        return None

    return merge_kept_strips(
        kept,
        doc.get(
            "source",
            doc.get("url", "unknown")
        )
    )


# ============================================================
# 3. NODE 1 — RETRIEVAL
# ============================================================

def retrieve_documents(state: RAGState) -> dict:
    """
    Retrieve top-k chunks from the vector store.
    """

    query = state["query"]

    chunks = get_relevant_chunks(query)

    retrieved_chunks = [
        {
            "id": c["id"],
            "source": c["source"],
            "text_preview": c["text"][:200]
        }
        for c in chunks
    ]

    return {
        "retrieved_chunks": chunks,
        "trace": {
            **state.get("trace", {}),
            "retrieved_chunks": retrieved_chunks
        }
    }


# ============================================================
# 4. NODE 2 — SCORE DOCUMENTS
# ============================================================

def score_documents(state: RAGState) -> dict:
    """
    Score every retrieved chunk using the relevance evaluator.
    """

    query = state["query"]
    chunks = state["retrieved_chunks"]

    chunk_scores = []
    trace_scores = []

    for chunk in chunks:

        score = score_document_relevance(
            query,
            chunk["text"]
        )

        chunk_scores.append(
            (chunk, score)
        )

        trace_scores.append(
            {
                "chunk_id": chunk["id"],
                "source": chunk["source"],
                "score": score
            }
        )

    return {
        "chunk_scores": chunk_scores,
        "trace": {
            **state.get("trace", {}),
            "chunk_scores": trace_scores
        }
    }


# ============================================================
# 5. NODE 3 — CLASSIFY DOCUMENTS
# ============================================================

def classify_results(state: RAGState) -> dict:
    """
    Determine whether local retrieval is:
    
    correct
    ambiguous
    incorrect
    """

    chunk_scores = state["chunk_scores"]

    classification = classify_documents(
        chunk_scores
    )

    return {
        "classification": classification,
        "trace": {
            **state.get("trace", {}),
            "classification": classification
        }
    }


# ============================================================
# 6. NODE 4 — REFINE LOCAL DOCUMENTS
# ============================================================

def refine_local_documents(state: RAGState) -> dict:
    """
    Refine locally retrieved documents according to
    the classification.
    """

    query = state["query"]
    classification = state["classification"]
    chunk_scores = state["chunk_scores"]

    context_pieces = []
    sources = []
    refined_local = []

    # --------------------------------------------------------
    # CORRECT
    # --------------------------------------------------------

    if classification == "correct":

        best_chunks = [
            (chunk, score)
            for chunk, score in chunk_scores
            if score >= UPPER_THRESHOLD
        ]

        # Existing behavior: only top 1 chunk
        for chunk, chunk_score in best_chunks[:1]:

            refined = refine_document(
                chunk,
                query,
                chunk_score
            )

            if refined:

                context_pieces.append(
                    refined["text"]
                )

                sources.append(
                    {
                        "source": chunk["source"],
                        "strips_used": refined["strips_used"]
                    }
                )

                refined_local.append(
                    {
                        "chunk_id": chunk["id"],
                        "strips_kept": len(
                            refined["strips_used"]
                        ),
                        "preview": refined["text"][:200]
                    }
                )

    # --------------------------------------------------------
    # AMBIGUOUS
    # --------------------------------------------------------

    elif classification == "ambiguous":

        useful_local = [
            (chunk, score)
            for chunk, score in chunk_scores
            if score > LOWER_THRESHOLD
        ]

        for chunk, chunk_score in useful_local:

            refined = refine_document(
                chunk,
                query,
                chunk_score
            )

            if refined:

                context_pieces.append(
                    refined["text"]
                )

                sources.append(
                    {
                        "source": chunk["source"],
                        "strips_used": refined["strips_used"]
                    }
                )

                refined_local.append(
                    {
                        "chunk_id": chunk["id"],
                        "strips_kept": len(
                            refined["strips_used"]
                        ),
                        "preview": refined["text"][:200]
                    }
                )

    # --------------------------------------------------------
    # INCORRECT
    # --------------------------------------------------------

    # Nothing is refined locally for incorrect results.

    return {
        "context_pieces": context_pieces,
        "sources": sources,
        "refined_local": refined_local,
        "trace": {
            **state.get("trace", {}),
            "refined_local": refined_local
        }
    }


# ============================================================
# 7. NODE 5 — REWRITE QUERY
# ============================================================

def rewrite_query_node(state: RAGState) -> dict:
    """
    Rewrite the original query before performing web search.
    """

    query = state["query"]

    rewritten = rewrite_query(query)

    return {
        "rewritten_query": rewritten,
        "web_search_used": True,
        "trace": {
            **state.get("trace", {}),
            "web_search_used": True,
            "rewritten_query": rewritten
        }
    }


# ============================================================
# 8. NODE 6 — WEB SEARCH
# ============================================================

def perform_web_search(state: RAGState) -> dict:
    """
    Search the web using the rewritten query.
    """

    rewritten_query = state["rewritten_query"]

    web_docs = web_search(
        rewritten_query
    )

    web_results = [
        {
            "title": w.get("title"),
            "url": w["source"],
            "preview": w["text"][:200]
        }
        for w in web_docs
    ]

    return {
        "web_results": web_docs,
        "trace": {
            **state.get("trace", {}),
            "web_results": web_results
        }
    }


# ============================================================
# 9. NODE 7 — REFINE WEB DOCUMENTS
# ============================================================

def refine_web_documents(state: RAGState) -> dict:
    """
    Refine web-search results and add them to context.
    """

    query = state["query"]

    web_docs = state.get(
        "web_results",
        []
    )

    context_pieces = list(
        state.get("context_pieces", [])
    )

    sources = list(
        state.get("sources", [])
    )

    for wdoc in web_docs:

        refined = refine_document(
            wdoc,
            query
        )

        if refined:

            context_pieces.append(
                refined["text"]
            )

            sources.append(
                {
                    "source": wdoc["source"],
                    "title": wdoc.get("title", ""),
                    "url": wdoc["source"],
                    "strips_used": refined["strips_used"]
                }
            )

    return {
        "context_pieces": context_pieces,
        "sources": sources
    }


# ============================================================
# 10. NODE 8 — BUILD FINAL CONTEXT
# ============================================================

def build_final_context(state: RAGState) -> dict:
    """
    Combine all refined context into one string.
    """

    context_pieces = state.get(
        "context_pieces",
        []
    )

    sources = state.get(
        "sources",
        []
    )

    if context_pieces:

        final_context = "\n\n---\n\n".join(
            context_pieces
        )

    else:

        final_context = (
            "No relevant information found."
        )

    return {
        "final_context": final_context,
        "sources": sources,
        "trace": {
            **state.get("trace", {}),
            "final_context": final_context[:500],
            "sources": sources
        }
    }


# ============================================================
# 11. NODE 9 — GENERATE ANSWER
# ============================================================

def generate_final_answer(state: RAGState) -> dict:
    """
    Generate the final answer from the constructed context.
    """

    query = state["query"]
    final_context = state["final_context"]

    result = generate_answer(
        query,
        final_context
    )

    # generate_answer() may return a generator.
    if isinstance(result, str):

        answer = result

    else:

        answer = "".join(
            chunk
            for chunk in result
        )

    return {
        "answer": answer
    }


# ============================================================
# 12. CONDITIONAL ROUTING
# ============================================================

def route_after_classification(
    state: RAGState
) -> str:
    """
    Decide which path the graph should follow.
    """

    classification = state["classification"]

    if classification == "correct":
        return "correct"

    if classification == "ambiguous":
        return "ambiguous"

    return "incorrect"


# ============================================================
# 13. BUILD LANGGRAPH
# ============================================================

workflow = StateGraph(RAGState)


# Add nodes

workflow.add_node(
    "retrieve",
    retrieve_documents
)

workflow.add_node(
    "score",
    score_documents
)

workflow.add_node(
    "classify",
    classify_results
)

workflow.add_node(
    "refine_local",
    refine_local_documents
)

workflow.add_node(
    "rewrite_query",
    rewrite_query_node
)

workflow.add_node(
    "web_search",
    perform_web_search
)

workflow.add_node(
    "refine_web",
    refine_web_documents
)

workflow.add_node(
    "build_context",
    build_final_context
)

workflow.add_node(
    "generate",
    generate_final_answer
)


# ============================================================
# 14. GRAPH EDGES
# ============================================================

# START
workflow.add_edge(
    START,
    "retrieve"
)

# Retrieval → scoring
workflow.add_edge(
    "retrieve",
    "score"
)

# Scoring → classification
workflow.add_edge(
    "score",
    "classify"
)


# Classification → different paths
workflow.add_conditional_edges(
    "classify",
    route_after_classification,
    {
        "correct": "refine_local",
        "ambiguous": "refine_local",
        "incorrect": "rewrite_query"
    }
)


# ------------------------------------------------------------
# CORRECT / AMBIGUOUS PATH
# ------------------------------------------------------------

workflow.add_conditional_edges(
    "refine_local",
    route_after_classification,
    {
        "correct": "build_context",
        "ambiguous": "rewrite_query",
        "incorrect": "rewrite_query"
    }
)


# ------------------------------------------------------------
# WEB PATH
# ------------------------------------------------------------

workflow.add_edge(
    "rewrite_query",
    "web_search"
)

workflow.add_edge(
    "web_search",
    "refine_web"
)

workflow.add_edge(
    "refine_web",
    "build_context"
)


# ------------------------------------------------------------
# FINAL PATH
# ------------------------------------------------------------

workflow.add_edge(
    "build_context",
    "generate"
)

workflow.add_edge(
    "generate",
    END
)


# ============================================================
# 15. COMPILE GRAPH
# ============================================================

graph = workflow.compile()