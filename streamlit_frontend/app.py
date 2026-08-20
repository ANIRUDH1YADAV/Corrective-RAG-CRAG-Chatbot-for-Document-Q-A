import re
import requests
import streamlit as st


# ============================================================
# Configuration
# ============================================================

st.set_page_config(
    page_title="Corrective RAG",
    layout="wide"
)

# Local FastAPI backend
BACKEND_URL = "http://127.0.0.1:8000"

QUERY_URL = f"{BACKEND_URL}/query"
UPLOAD_URL = f"{BACKEND_URL}/upload"
INDEXED_FILES_URL = f"{BACKEND_URL}/indexed-files"
THRESHOLDS_URL = f"{BACKEND_URL}/thresholds"
HEALTH_URL = f"{BACKEND_URL}/health"


# ============================================================
# Styling
# ============================================================

st.markdown(
    """
    <style>

    [data-testid="chatAvatarIcon-user"] {
        background-color: #1E88E5 !important;
        color: white !important;
    }

    [data-testid="chatAvatarIcon-assistant"] {
        background-color: #424242 !important;
        color: white !important;
    }

    [data-testid="chat-message-user"] .stChatMessageContent {
        background-color: #E3F2FD !important;
    }

    [data-testid="chat-message-assistant"] .stChatMessageContent {
        background-color: #F5F5F5 !important;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# Helper Functions
# ============================================================

def split_response(full_response: str):
    """
    Separate model reasoning inside <think> tags
    from the final answer.
    """

    think_match = re.search(
        r"<think>(.*?)</think>",
        full_response,
        re.DOTALL
    )

    if think_match:
        thinking = think_match.group(1).strip()

        answer = re.sub(
            r"<think>.*?</think>",
            "",
            full_response,
            flags=re.DOTALL
        ).strip()

    else:
        thinking = None
        answer = full_response.strip()

    return thinking, answer


def format_sources(sources):
    """
    Format backend sources for display.
    """

    if not sources:
        return "No sources."

    formatted = []

    for source in sources:

        if isinstance(source, dict):

            source_name = (
                source.get("source")
                or source.get("title")
                or source.get("url")
                or "Unknown source"
            )

            url = source.get("url")

            if url:
                formatted.append(
                    f"{source_name}\n{url}"
                )

            else:
                formatted.append(
                    str(source_name)
                )

        else:
            formatted.append(
                str(source)
            )

    return "\n\n".join(formatted)


def get_indexed_files():
    """
    Get currently indexed files from FastAPI backend.
    """

    try:
        response = requests.get(
            INDEXED_FILES_URL,
            timeout=30
        )

        response.raise_for_status()

        data = response.json()

        return data.get(
            "indexed_files",
            []
        )

    except requests.exceptions.RequestException:
        return []


def get_thresholds():
    """
    Get thresholds from FastAPI backend.
    """

    try:
        response = requests.get(
            THRESHOLDS_URL,
            timeout=30
        )

        response.raise_for_status()

        return response.json()

    except requests.exceptions.RequestException:

        return {
            "upper_threshold": 8.0,
            "lower_threshold": 3.0,
            "strip_threshold": 5.0
        }


def check_backend_health():
    """
    Check whether the local FastAPI backend is running.
    """

    try:
        response = requests.get(
            HEALTH_URL,
            timeout=5
        )

        response.raise_for_status()

        data = response.json()

        return data.get("status") == "ok"

    except requests.exceptions.RequestException:
        return False


# ============================================================
# Session State
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "vectorstore_ready" not in st.session_state:
    st.session_state.vectorstore_ready = False

if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []


# ============================================================
# Load Backend State
# ============================================================

if not st.session_state.indexed_files:

    backend_files = get_indexed_files()

    if backend_files:

        st.session_state.indexed_files = backend_files
        st.session_state.vectorstore_ready = True


thresholds = get_thresholds()

backend_is_healthy = check_backend_health()


# ============================================================
# Sidebar - Document Upload
# ============================================================

st.sidebar.title("📁 Document Upload")

uploaded_files = st.sidebar.file_uploader(
    "Upload PDF, DOCX, or TXT files",
    type=["pdf", "docx", "txt"],
    accept_multiple_files=True
)


# ============================================================
# Upload Documents
# ============================================================

if uploaded_files and st.sidebar.button("Index Documents"):

    with st.sidebar.status(
        "Uploading and indexing documents...",
        expanded=True
    ) as status:

        try:

            files = []

            for uploaded_file in uploaded_files:

                files.append(
                    (
                        "files",
                        (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            uploaded_file.type
                        )
                    )
                )

            response = requests.post(
                UPLOAD_URL,
                files=files,
                timeout=120
            )

            response.raise_for_status()

            data = response.json()

            indexed_files = data.get(
                "indexed_files",
                []
            )

            st.session_state.indexed_files = indexed_files
            st.session_state.vectorstore_ready = True

            status.update(
                label="Indexing complete!",
                state="complete"
            )

        except requests.exceptions.RequestException as e:

            status.update(
                label="Indexing failed",
                state="error"
            )

            st.error(
                f"Could not reach backend API:\n\n{e}"
            )

        except Exception as e:

            status.update(
                label="Indexing failed",
                state="error"
            )

            st.error(
                f"Unexpected error:\n\n{e}"
            )


# ============================================================
# Indexed Files
# ============================================================

if st.session_state.indexed_files:

    st.sidebar.write("**Currently indexed:**")

    for filename in st.session_state.indexed_files:

        st.sidebar.write(
            f"- {filename}"
        )

else:

    st.sidebar.info(
        "No documents are currently indexed."
    )


# ============================================================
# Thresholds
# ============================================================

st.sidebar.divider()

st.sidebar.write("**Current thresholds**")

st.sidebar.info(
    f"UT: {thresholds.get('upper_threshold', 8.0)}\n\n"
    f"LT: {thresholds.get('lower_threshold', 3.0)}\n\n"
    f"Strip: {thresholds.get('strip_threshold', 5.0)}"
)


# ============================================================
# Backend Status
# ============================================================

st.sidebar.divider()

st.sidebar.write("**Backend**")

if backend_is_healthy:
    st.sidebar.success(
        "Connected to local FastAPI"
    )
else:
    st.sidebar.error(
        "FastAPI backend is not running"
    )


# ============================================================
# Main Interface
# ============================================================

st.title("💬 Corrective RAG (CRAG)")

st.caption(
    "Upload documents and ask questions using the Corrective RAG pipeline."
)


# ============================================================
# Chat History
# ============================================================

for message in st.session_state.messages:

    with st.chat_message(
        message["role"]
    ):

        st.markdown(
            message["content"]
        )

        if "sources" in message:

            with st.expander(
                "📄 Sources"
            ):

                st.text(
                    message["sources"]
                )


# ============================================================
# Chat Input
# ============================================================

if prompt := st.chat_input(
    "Ask a question about your documents..."
):

    # --------------------------------------------------------
    # User Message
    # --------------------------------------------------------

    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt
        }
    )

    with st.chat_message("user"):

        st.markdown(prompt)


    # --------------------------------------------------------
    # Assistant
    # --------------------------------------------------------

    with st.chat_message("assistant"):

        message_placeholder = st.empty()

        try:

            response = requests.post(
                QUERY_URL,
                json={
                    "question": prompt
                },
                timeout=120
            )

            response.raise_for_status()

            data = response.json()

            full_response = data.get(
                "answer",
                ""
            )

            sources = data.get(
                "sources",
                []
            )

            trace = data.get(
                "trace",
                {}
            )

        except requests.exceptions.RequestException as e:

            full_response = (
                "⚠️ Could not reach the backend API.\n\n"
                f"Error: {e}"
            )

            sources = []
            trace = {}

        except Exception as e:

            full_response = (
                "⚠️ An unexpected error occurred.\n\n"
                f"Error: {e}"
            )

            sources = []
            trace = {}


        # ----------------------------------------------------
        # Separate Thinking and Answer
        # ----------------------------------------------------

        thinking, clean_answer = split_response(
            full_response
        )


        message_placeholder.markdown(
            clean_answer
        )


        # ----------------------------------------------------
        # Model Reasoning
        # ----------------------------------------------------

        if thinking:

            with st.expander(
                "🧠 Model Reasoning (click to expand)"
            ):

                st.markdown(
                    thinking
                )


        # ----------------------------------------------------
        # Sources
        # ----------------------------------------------------

        with st.expander(
            "📄 Sources"
        ):

            if sources:

                st.text(
                    format_sources(sources)
                )

            else:

                st.write(
                    "No sources were used (fallback)."
                )


        # ----------------------------------------------------
        # Save Assistant Message
        # ----------------------------------------------------

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": full_response,
                "sources": (
                    format_sources(sources)
                    if sources
                    else "No sources."
                )
            }
        )


        # ====================================================
        # Pipeline Trace
        # ====================================================

        if trace:

            with st.expander(
                "🔍 Pipeline Trace (Internal Details)"
            ):

                # ------------------------------------------------
                # Retrieved Chunks
                # ------------------------------------------------

                st.markdown(
                    "#### 📄 Retrieved Chunks"
                )

                retrieved_chunks = trace.get(
                    "retrieved_chunks",
                    []
                )

                for chunk in retrieved_chunks:

                    source = chunk.get(
                        "source",
                        "Unknown"
                    )

                    chunk_id = chunk.get(
                        "id",
                        "N/A"
                    )

                    preview = chunk.get(
                        "text_preview",
                        ""
                    )

                    st.markdown(
                        f"- **{source}** "
                        f"(ID: {chunk_id})"
                    )

                    st.markdown(
                        f"  _Preview:_ {preview}..."
                    )


                # ------------------------------------------------
                # Chunk Scores
                # ------------------------------------------------

                st.markdown(
                    "#### Chunk Scores"
                )

                chunk_scores = trace.get(
                    "chunk_scores",
                    []
                )

                for score in chunk_scores:

                    source = score.get(
                        "source",
                        "Unknown"
                    )

                    value = score.get(
                        "score",
                        "N/A"
                    )

                    st.markdown(
                        f"- {source}: **{value}**"
                    )


                # ------------------------------------------------
                # Classification
                # ------------------------------------------------

                classification = trace.get(
                    "classification"
                )

                st.markdown(
                    f"#### Classification: "
                    f"**{classification or 'N/A'}**"
                )

                if classification == "correct":

                    st.success(
                        "Using local documents only"
                    )

                elif classification == "ambiguous":

                    st.warning(
                        "Ambiguous – refined local chunks + web search"
                    )

                elif classification == "incorrect":

                    st.error(
                        "Incorrect – web search only"
                    )


                # ------------------------------------------------
                # Refined Local Chunks
                # ------------------------------------------------

                refined_local = trace.get(
                    "refined_local",
                    []
                )

                if refined_local:

                    st.markdown(
                        "#### Refined Local Chunks"
                    )

                    for refined in refined_local:

                        chunk_id = refined.get(
                            "chunk_id",
                            "N/A"
                        )

                        strips_kept = refined.get(
                            "strips_kept",
                            "N/A"
                        )

                        preview = refined.get(
                            "preview",
                            ""
                        )

                        st.markdown(
                            f"- {chunk_id}: "
                            f"kept **{strips_kept}** strips"
                        )

                        st.markdown(
                            f"  _Preview:_ {preview}..."
                        )


                # ------------------------------------------------
                # Web Search
                # ------------------------------------------------

                if trace.get(
                    "web_search_used"
                ):

                    st.markdown(
                        "#### 🌐 Web Search"
                    )

                    rewritten_query = trace.get(
                        "rewritten_query",
                        "N/A"
                    )

                    st.markdown(
                        f"Rewritten query: "
                        f"`{rewritten_query}`"
                    )

                    web_results = trace.get(
                        "web_results",
                        []
                    )

                    for result in web_results:

                        title = result.get(
                            "title",
                            "Untitled"
                        )

                        url = result.get(
                            "url",
                            "#"
                        )

                        preview = result.get(
                            "preview",
                            ""
                        )

                        st.markdown(
                            f"- [{title}]({url})"
                        )

                        st.markdown(
                            f"  _Preview:_ {preview}..."
                        )


                # ------------------------------------------------
                # Final Context
                # ------------------------------------------------

                st.markdown(
                    "#### 📝 Final Context Preview"
                )

                final_context = trace.get(
                    "final_context",
                    "No context generated."
                )

                st.text(
                    final_context
                )