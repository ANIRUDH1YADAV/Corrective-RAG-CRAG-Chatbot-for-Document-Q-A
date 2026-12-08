"""Corrective RAG — ChatGPT-style Streamlit frontend (single file).

Run:  streamlit run streamlit_frontend/app.py
Backend URL: set BACKEND_URL (default http://127.0.0.1:8000).
Light/dark: follows Streamlit's theme setting (⋮ menu → Settings).
"""

from __future__ import annotations

import os
import re
from datetime import datetime, timedelta, timezone
from urllib.parse import urlparse

import requests
import streamlit as st

st.set_page_config(
    page_title="Corrective RAG",
    page_icon=":material/deployed_code:",
    layout="centered",
    initial_sidebar_state="expanded",
)


# ============================================================
# Configuration
# ============================================================

BACKEND_URL = os.getenv("BACKEND_URL", "https://corrective-rag-chatbot-for-document-q-a-1.onrender.com").rstrip("/")
QUERY_TIMEOUT = 300  # the full CRAG pipeline can take a while
DEFAULT_TIMEOUT = 30
ACCEPTED_TYPES = ["pdf", "docx", "txt"]

# Must match the backend's thread id pattern in main.py.
THREAD_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{8,128}$")
THINK_PATTERN = re.compile(r"<think>(.*?)</think>", re.DOTALL)

SUGGESTIONS = [
    "Summarize the key points of my documents",
    "What are the main topics covered?",
    "List the important dates, numbers or names mentioned",
    "What questions can these documents answer?",
]

# classification -> (badge label, icon, description)
ROUTES = {
    "correct": ("Documents", ":material/description:", "Answered from your documents"),
    "ambiguous": ("Docs + web", ":material/travel_explore:", "Documents + web search"),
    "incorrect": ("Web search", ":material/language:", "Answered from web search"),
    "conversation": ("Chat history", ":material/forum:", "Answered from this conversation"),
}


# ============================================================
# Backend API client
# ============================================================

class ApiError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class ApiClient:
    """Sends the browser's client id with every request (groups its chats)."""

    def __init__(self, client_id: str | None):
        self.headers = {"X-Client-Id": client_id} if client_id else {}

    def _request(self, method: str, path: str, timeout: int = DEFAULT_TIMEOUT, **kwargs):
        try:
            response = requests.request(
                method, f"{BACKEND_URL}{path}", headers=self.headers, timeout=timeout, **kwargs
            )
        except requests.RequestException as error:
            raise ApiError(0, f"Cannot reach the API at {BACKEND_URL}. Is the backend running?") from error

        if not response.ok:
            detail = f"Server returned {response.status_code}"
            try:
                body = response.json()
                if isinstance(body.get("detail"), str):
                    detail = body["detail"]
            except ValueError:
                pass
            raise ApiError(response.status_code, detail)
        return response.json()

    def thresholds(self) -> dict:
        return self._request("GET", "/thresholds")

    def indexed_files(self) -> list[str]:
        return self._request("GET", "/indexed-files").get("indexed_files", [])

    def upload(self, files) -> dict:
        """Returns per-file "results" and the updated "indexed_files" list."""
        payload = [
            ("files", (f.name, f.getvalue(), f.type or "application/octet-stream")) for f in files
        ]
        return self._request("POST", "/upload", timeout=QUERY_TIMEOUT, files=payload)

    def query(self, question: str, thread_id: str | None) -> dict:
        body = {"question": question}
        if thread_id:
            body["thread_id"] = thread_id
        return self._request("POST", "/query", timeout=QUERY_TIMEOUT, json=body)

    def conversations(self) -> list[dict]:
        return self._request("GET", "/conversations").get("conversations", [])

    def conversation(self, thread_id: str) -> list[dict]:
        return self._request("GET", f"/conversations/{thread_id}").get("messages", [])

    def delete_conversation(self, thread_id: str) -> None:
        self._request("DELETE", f"/conversations/{thread_id}")


# ============================================================
# Helpers
# ============================================================

def split_response(full_response: str) -> tuple[str | None, str]:
    """Separate the generator's <think> reasoning from the visible answer."""
    match = THINK_PATTERN.search(full_response or "")
    if not match:
        return None, (full_response or "").strip()
    answer = THINK_PATTERN.sub("", full_response, count=1).strip()
    return match.group(1).strip() or None, answer


def assistant_message(raw_answer: str, sources=None, trace=None) -> dict:
    thinking, answer = split_response(raw_answer)
    return {
        "role": "assistant",
        "content": answer,
        "thinking": thinking,
        "sources": sources or [],
        "trace": trace or {},
    }


def to_ui_message(message: dict) -> dict:
    """Stored history message -> the shape the chat renders."""
    if message.get("role") != "assistant":
        return {"role": "user", "content": message.get("content", "")}
    return assistant_message(message.get("content", ""), message.get("sources"), message.get("trace"))


def group_conversations(conversations: list[dict]) -> list[tuple[str, list[dict]]]:
    """ChatGPT-style sidebar sections, newest first."""
    start_of_today = datetime.now(timezone.utc).astimezone().replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    buckets = [
        ("Today", start_of_today),
        ("Yesterday", start_of_today - timedelta(days=1)),
        ("Previous 7 days", start_of_today - timedelta(days=7)),
        ("Previous 30 days", start_of_today - timedelta(days=30)),
        ("Older", None),
    ]
    groups: dict[str, list[dict]] = {label: [] for label, _ in buckets}
    for conversation in conversations:
        try:
            updated = datetime.fromisoformat(conversation["updated_at"]).astimezone()
        except (KeyError, ValueError):
            groups["Older"].append(conversation)
            continue
        for label, since in buckets:
            if since is None or updated >= since:
                groups[label].append(conversation)
                break
    return [(label, items) for label, items in groups.items() if items]


def is_url(value) -> bool:
    return isinstance(value, str) and value.lower().startswith(("http://", "https://"))


def source_url(source: dict) -> str | None:
    for key in ("url", "source"):
        if is_url(source.get(key)):
            return source[key]
    return None


def source_label(source: dict) -> str:
    url = source_url(source)
    if url:
        return urlparse(url).netloc.removeprefix("www.") or url
    return source.get("title") or source.get("source") or "Unknown source"


def md_escape(text) -> str:
    """Escape Markdown so document/web text renders literally."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|<>:~$])", r"\\\1", str(text or ""))


def md_code(text) -> str:
    """Inline code span. Escapes don't work inside backticks, so drop backticks instead."""
    return f"`{str(text or '').replace('`', "'")}`"


# ============================================================
# Browser-side components (Streamlit components v2, no build step)
# Fixed, trusted code. Dynamic text is passed as `data` and only
# written to the clipboard, never rendered as HTML.
# ============================================================

_CLIENT_ID_JS = """
export default function (component) {
    const { setStateValue } = component;
    const KEY = 'crag.clientId';
    let id = null;
    try { id = window.localStorage.getItem(KEY); } catch (e) {}
    if (!id) {
        id = crypto.randomUUID();
        // If storage is blocked, the id lasts for this page session only.
        try { window.localStorage.setItem(KEY, id); } catch (e) {}
    }
    setStateValue('client_id', id);
}
"""

_COPY_CSS = """
.copy { display:inline-flex; align-items:center; justify-content:center; width:30px; height:30px;
        padding:0; border:none; border-radius:8px; background:transparent; color:inherit;
        opacity:.6; cursor:pointer; }
.copy:hover { opacity:1; background:rgba(128,128,128,.15); }
.copy svg { width:16px; height:16px; }
"""

_COPY_JS = """
const COPY = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15V5a2 2 0 0 1 2-2h10"/></svg>';
const CHECK = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M20 6 9 17l-5-5"/></svg>';
export default function (component) {
    const { data, parentElement } = component;
    const button = parentElement.querySelector('.copy');
    button.innerHTML = COPY;
    button.onclick = async () => {
        try {
            await navigator.clipboard.writeText(String(data ?? ''));
            button.innerHTML = CHECK;
            setTimeout(() => { button.innerHTML = COPY; }, 1500);
        } catch (e) { /* clipboard blocked */ }
    };
}
"""

_client_id_component = st.components.v2.component("crag_client_id", js=_CLIENT_ID_JS)
_copy_component = st.components.v2.component(
    "crag_copy_button",
    html='<button class="copy" type="button" title="Copy" aria-label="Copy answer"></button>',
    css=_COPY_CSS,
    js=_COPY_JS,
)


def browser_client_id() -> str | None:
    """Random per-browser id kept in localStorage. None until the browser reports it."""
    result = _client_id_component(
        key="crag_client_id", on_client_id_change=lambda: None, width=1, height=1
    )
    return result.client_id


def copy_button(text: str, key: str) -> None:
    _copy_component(data=text, key=key, width=34, height=32)


# ============================================================
# Styling — monochrome, ChatGPT-like, for Streamlit's light and dark modes
# ============================================================

PALETTES = {
    "light": {
        "bg": "#ffffff", "sidebar": "#f9f9f9", "hover": "#ececec", "active": "#e3e3e3",
        "bubble": "#f4f4f4", "text": "#0d0d0d", "muted": "#6b6b6b", "border": "#e5e5e5",
        "strong": "#d1d1d1", "accent": "#0d0d0d", "accent_text": "#ffffff",
    },
    "dark": {
        "bg": "#212121", "sidebar": "#171717", "hover": "#2a2a2a", "active": "#333333",
        "bubble": "#303030", "text": "#ececec", "muted": "#a3a3a3", "border": "#333333",
        "strong": "#444444", "accent": "#ececec", "accent_text": "#0d0d0d",
    },
}


def inject_styles() -> None:
    mode = "dark" if (st.context.theme.type or "light") == "dark" else "light"
    p = PALETTES[mode]
    st.markdown(
        f"""
<style>
:root {{ --crag-accent: {p['accent']}; }}
.stApp, [data-testid="stHeader"], [data-testid="stBottom"] > div {{ background: {p['bg']}; }}
[data-testid="stAppDeployButton"] {{ display: none; }}
.block-container {{ max-width: 48rem; padding-top: 2.5rem; padding-bottom: 7rem; }}

/* Sidebar: list-style buttons like ChatGPT */
[data-testid="stSidebar"] > div:first-child {{ background: {p['sidebar']}; }}
[data-testid="stSidebar"] .stButton button {{
    justify-content: flex-start; border-radius: 8px; padding: 0.3rem 0.6rem; min-height: 2.2rem;
}}
[data-testid="stSidebar"] .stButton button > div {{ justify-content: flex-start; width: 100%; min-width: 0; }}
[data-testid="stSidebar"] .stButton button p {{
    text-align: left; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; font-size: 0.9rem;
}}
[data-testid="stSidebar"] .stButton button:hover {{ background: {p['hover']}; color: {p['text']}; }}
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {{
    background: {p['active']}; border-color: transparent;
}}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{
    font-size: 0.75rem; font-weight: 600; margin: 0.6rem 0 0 0.6rem; color: {p['muted']};
}}
[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] {{ gap: 0.15rem; }}

/* Primary buttons: black on light, white on dark */
[data-testid="stBaseButton-primary"] {{
    background: {p['accent']}; color: {p['accent_text']}; border-color: {p['accent']}; border-radius: 999px;
}}
[data-testid="stBaseButton-primary"]:hover {{ opacity: 0.85; background: {p['accent']}; color: {p['accent_text']}; }}

/* Chat messages: user = right-aligned bubble, assistant = plain text */
[data-testid="stChatMessage"] {{ background: transparent; padding: 0.25rem 0; gap: 0.9rem; }}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {{ flex-direction: row-reverse; }}
[data-testid="stChatMessageAvatarUser"] {{ display: none; }}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {{
    flex: 0 1 auto; max-width: 75%; background: {p['bubble']}; border-radius: 22px; padding: 0.55rem 1.1rem;
}}
[data-testid="stChatMessageAvatarCustom"], [data-testid="stChatMessageAvatarAssistant"] {{
    background: transparent; border: 1px solid {p['border']}; color: {p['text']}; border-radius: 50%;
}}

/* Chat input: rounded pill */
[data-testid="stChatInput"] > div {{
    border-radius: 28px; border: 1px solid {p['strong']}; background: {p['bubble'] if mode == 'dark' else p['bg']};
    box-shadow: 0 4px 24px rgba(0,0,0,{0.5 if mode == 'dark' else 0.08});
}}
[data-testid="stChatInput"] > div:focus-within {{ border-color: {p['muted']}; }}
[data-testid="stChatInputSubmitButton"] {{ background: {p['accent']}; color: {p['accent_text']}; border-radius: 50%; }}
/* Streamlit can mis-measure the empty textarea on first paint (renders ~180px
   tall); let the browser size it to its content instead. */
[data-testid="stChatInputTextArea"] {{
    field-sizing: content; height: auto !important; min-height: 1.75rem; max-height: 12rem;
}}

/* Welcome screen */
h1.crag-welcome {{
    text-align: center; font-size: 1.9rem !important; font-weight: 500 !important; margin: 16vh 0 1.5rem; padding: 0;
}}
/* Secondary buttons: outlined, monochrome */
.stMain [data-testid="stBaseButton-secondary"] {{
    background: transparent; border: 1px solid {p['border']}; border-radius: 999px; color: {p['muted']};
}}
.stMain [data-testid="stBaseButton-secondary"]:hover {{ background: {p['hover']}; color: {p['text']}; border-color: {p['strong']}; }}
.crag-hint {{ text-align: center; color: {p['muted']}; font-size: 0.8rem; }}
[data-testid="stPills"] {{ justify-content: center; }}
[data-testid="stPills"] > div {{ justify-content: center; }}
[data-testid="stPills"] button {{
    background: transparent; border: 1px solid {p['border']}; color: {p['muted']}; border-radius: 999px;
}}
[data-testid="stPills"] button:hover {{ background: {p['hover']}; color: {p['text']}; }}

/* Dialogs and popovers on the page background, not Streamlit's navy */
[data-testid="stDialog"] > div, [data-testid="stPopoverBody"] {{
    background: {p['bg'] if mode == 'light' else '#2a2a2a'}; border: 1px solid {p['border']};
}}

/* Small action buttons under answers */
[data-testid="stChatMessage"] [data-testid="stPopover"] button {{
    border: none; background: transparent; color: {p['muted']}; padding: 0.1rem 0.5rem; min-height: 2rem;
}}
[data-testid="stChatMessage"] [data-testid="stPopover"] button:hover {{ background: {p['hover']}; color: {p['text']}; }}
[data-testid="stChatMessage"] [data-testid="stExpander"] details {{ border: none; }}
[data-testid="stChatMessage"] [data-testid="stExpander"] summary {{ padding-left: 0; color: {p['muted']}; }}
</style>
""",
        unsafe_allow_html=True,
    )


# ============================================================
# Session state
# ============================================================

def init_state() -> None:
    defaults = {
        "messages": [],           # rendered chat messages
        "thread_id": None,        # active conversation
        "conversations": [],      # sidebar list
        "persistence": None,      # None unknown, False unavailable, True on
        "refresh_chats": True,
        "indexed_files": None,
        "thresholds": None,
        "pending_question": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def set_thread(thread_id: str | None) -> None:
    """Keep the active chat and the ?chat= URL parameter in sync (like /c/<id>)."""
    st.session_state.thread_id = thread_id
    if thread_id:
        st.query_params["chat"] = thread_id
    else:
        st.query_params.pop("chat", None)


def new_chat() -> None:
    st.session_state.messages = []
    set_thread(None)


def refresh_conversations(api: ApiClient) -> None:
    try:
        st.session_state.conversations = api.conversations()
        st.session_state.persistence = True
    except ApiError:
        # 503: no DATABASE_URL; 404: older backend; 0: unreachable.
        st.session_state.persistence = False
    st.session_state.refresh_chats = False


def open_conversation(api: ApiClient, thread_id: str) -> None:
    try:
        messages = api.conversation(thread_id)
    except ApiError as error:
        if error.status == 404:
            st.toast("That chat no longer exists.", icon=":material/info:")
        else:
            st.toast(f"Could not load chat: {error}", icon=":material/error:")
        new_chat()
        return
    st.session_state.messages = [to_ui_message(m) for m in messages]
    set_thread(thread_id)


def load_reference_data(api: ApiClient) -> None:
    if st.session_state.thresholds is None:
        try:
            st.session_state.thresholds = api.thresholds()
        except ApiError:
            st.session_state.thresholds = {}
    if st.session_state.indexed_files is None:
        try:
            st.session_state.indexed_files = api.indexed_files()
        except ApiError:
            st.session_state.indexed_files = []


def index_documents(api: ApiClient, files) -> bool:
    with st.spinner(f"Indexing {len(files)} file(s)…"):
        try:
            response = api.upload(files)
        except ApiError as error:
            st.toast(f"Indexing failed: {error}", icon=":material/error:")
            return False
    st.session_state.indexed_files = response.get("indexed_files", [])

    # Each file is indexed independently; report the ones that didn't make it.
    results = response.get("results", [])
    for result in results:
        name = md_escape(result.get("filename", "file"))
        if result.get("status") == "failed":
            st.toast(f"{name}: {result.get('error', 'indexing failed')}", icon=":material/error:")
        elif result.get("status") == "duplicate":
            st.toast(f"{name} is already in your documents.", icon=":material/info:")

    indexed = sum(1 for result in results if result.get("status") == "indexed")
    if indexed:
        st.toast(
            f"Indexed {indexed} file(s). You now have "
            f"{len(st.session_state.indexed_files)} document(s).",
            icon=":material/check_circle:",
        )
    return indexed > 0


# ============================================================
# Dialogs
# ============================================================

@st.dialog("Documents", width="medium")
def documents_dialog(api: ApiClient) -> None:
    files = st.file_uploader(
        "Drop PDF, DOCX or TXT files",
        type=ACCEPTED_TYPES,
        accept_multiple_files=True,
    )
    st.caption(":material/info: New files are added to your existing documents.")
    if st.button(
        f"Index {len(files)} file{'s' if len(files) != 1 else ''}" if files else "Index files",
        type="primary",
        disabled=not files,
        icon=":material/upload:",
    ):
        if index_documents(api, files):
            st.rerun()

    st.markdown("**Currently indexed**")
    indexed = st.session_state.indexed_files or []
    if not indexed:
        st.caption("No documents indexed yet.")
    for name in indexed:
        st.markdown(f":material/description: {md_escape(name)}")


@st.dialog("Pipeline settings", width="medium")
def settings_dialog() -> None:
    thresholds = st.session_state.thresholds or {}
    rows = [
        ("Upper threshold", thresholds.get("upper_threshold"),
         "If the best chunk scores at or above this, answer from documents only."),
        ("Lower threshold", thresholds.get("lower_threshold"),
         "If no chunk scores above this, use web search only. In between: documents + web."),
        ("Strip threshold", thresholds.get("strip_threshold"),
         "Minimum score (0–10) for a sentence to be kept when refining context."),
    ]
    if not thresholds:
        st.caption("Could not load settings from the server.")
    for label, value, help_text in rows:
        left, right = st.columns([0.8, 0.2], vertical_alignment="center")
        left.markdown(f"**{label}**  \n:gray[{help_text}]")
        right.markdown(f"### {value if value is not None else '–'}")
    history = {True: "On", False: "Off"}.get(st.session_state.persistence, "…")
    left, right = st.columns([0.8, 0.2], vertical_alignment="center")
    left.markdown("**Chat history**  \n:gray[Saved in PostgreSQL via the LangGraph checkpointer.]")
    right.markdown(f"### {history}")
    st.caption("Thresholds are configured on the server through environment variables. "
               "Switch light/dark mode from the ⋮ menu → Settings.")


@st.dialog("Delete chat?", width="small")
def delete_dialog(api: ApiClient, thread_id: str, title: str) -> None:
    st.markdown(f"“{md_escape(title)}” will be permanently deleted.")
    cancel, delete = st.columns(2)
    if cancel.button("Cancel", width="stretch"):
        st.rerun()
    if delete.button("Delete", type="primary", width="stretch"):
        try:
            api.delete_conversation(thread_id)
        except ApiError as error:
            if error.status != 404:
                st.error(f"Could not delete chat: {error}")
                return
        if thread_id == st.session_state.thread_id:
            new_chat()
        st.session_state.refresh_chats = True
        st.rerun()


# ============================================================
# Sidebar
# ============================================================

def render_sidebar(api: ApiClient) -> None:
    with st.sidebar:
        st.markdown("#### :material/deployed_code: CRAG Chat")

        if st.button("New chat", icon=":material/edit_square:", type="tertiary", width="stretch"):
            new_chat()
            st.rerun()

        if st.session_state.persistence is False:
            st.caption("Chat history is unavailable. The server needs DATABASE_URL set and must be reachable.")
        elif st.session_state.persistence and not st.session_state.conversations:
            st.caption("Your chats will appear here.")

        for label, chats in group_conversations(st.session_state.conversations):
            st.caption(label)
            for chat in chats:
                thread_id, title = chat["thread_id"], chat["title"]
                active = thread_id == st.session_state.thread_id
                title_col, delete_col = st.columns([0.85, 0.15], vertical_alignment="center")
                if title_col.button(
                    md_escape(title),
                    key=f"open_{thread_id}",
                    type="secondary" if active else "tertiary",
                    width="stretch",
                    help=title,
                ) and not active:
                    open_conversation(api, thread_id)
                    st.rerun()
                if delete_col.button(
                    "", icon=":material/delete:", key=f"delete_{thread_id}", type="tertiary", help="Delete chat"
                ):
                    delete_dialog(api, thread_id, title)

        st.divider()
        count = len(st.session_state.indexed_files or [])
        if st.button(
            f"Documents ({count})" if count else "Documents",
            icon=":material/description:", type="tertiary", width="stretch",
        ):
            documents_dialog(api)
        if st.button("Pipeline settings", icon=":material/tune:", type="tertiary", width="stretch"):
            settings_dialog()


# ============================================================
# Messages
# ============================================================

def render_trace(trace: dict) -> None:
    standalone = trace.get("standalone_query")
    if standalone and standalone != trace.get("query"):
        st.markdown("**Interpreted as**")
        st.text(standalone)

    st.markdown("**Retrieved chunks**")
    scores = {s.get("chunk_id"): s.get("score") for s in trace.get("chunk_scores") or []}
    chunks = trace.get("retrieved_chunks") or []
    if not chunks:
        st.caption("No chunks retrieved.")
    for chunk in chunks:
        score = scores.get(chunk.get("id"))
        st.markdown(md_code(chunk.get('source')) + (f" · **{score}/10**" if score is not None else ""))
        st.text(f"{chunk.get('text_preview', '')}…")

    classification = trace.get("classification")
    if classification:
        st.markdown(f"**Relevance decision:** `{classification}` — {ROUTES.get(classification, ('', '', ''))[2]}")

    refined = trace.get("refined_local") or []
    if refined:
        st.markdown("**Refined local context**")
        for item in refined:
            st.markdown(f"{md_code(item.get('chunk_id'))} · {item.get('strips_kept')} strips kept")
            st.text(f"{item.get('preview', '')}…")

    if trace.get("web_search_used"):
        st.markdown("**Web search**")
        st.markdown(f"Rewritten query: {md_code(trace.get('rewritten_query') or 'N/A')}")
        for result in trace.get("web_results") or []:
            url = result.get("url")
            title = md_escape(result.get("title") or url or "Result")
            st.markdown(f"[{title}]({url})" if is_url(url) else title)
            st.text(f"{result.get('preview', '')}…")

    st.markdown("**Final context**")
    st.code(trace.get("final_context") or "No context generated.", language=None, wrap_lines=True, height=200)


def render_message(message: dict, index: int) -> None:
    if message["role"] == "user":
        with st.chat_message("user"):
            st.markdown(message["content"])
        return

    with st.chat_message("assistant", avatar=":material/deployed_code:"):
        if message.get("error"):
            st.error(message["content"], icon=":material/error:")
            return

        if message.get("thinking"):
            with st.expander("Reasoning", icon=":material/psychology:"):
                st.markdown(message["thinking"])

        st.markdown(message["content"])

        sources = message.get("sources") or []
        route = (message.get("trace") or {}).get("classification")
        badges = []
        if route in ROUTES:
            label, icon, _ = ROUTES[route]
            badges.append(f":gray-badge[{icon} {label}]")
        for source in sources[:4]:
            icon = ":material/language:" if source_url(source) else ":material/description:"
            badges.append(f":gray-badge[{icon} {md_escape(source_label(source))[:40]}]")
        if len(sources) > 4:
            badges.append(f":gray-badge[+{len(sources) - 4}]")
        if badges:
            st.markdown(" ".join(badges))

        copy_col, sources_col, trace_col, _ = st.columns(
            [0.07, 0.22, 0.28, 0.43], gap="small", vertical_alignment="center"
        )
        with copy_col:
            copy_button(message["content"], key=f"copy_{index}")
        if sources:
            with sources_col.popover(f"Sources ({len(sources)})", width="content"):
                for source in sources:
                    url = source_url(source)
                    label = md_escape(source_label(source))
                    st.markdown(f"**[{label}]({url})**" if url else f"**{label}**")
                    for strip in source.get("strips_used") or []:
                        st.text(f"“{strip}”")
        if message.get("trace"):
            with trace_col.popover("Pipeline details", width="content"):
                render_trace(message["trace"])


# ============================================================
# App
# ============================================================

def pick_suggestion() -> None:
    choice = st.session_state.get("suggestion")
    if choice:
        st.session_state.pending_question = choice
    st.session_state.suggestion = None


def main() -> None:
    init_state()
    inject_styles()

    client_id = browser_client_id()
    if client_id is None:
        # First run: the browser reports its id and Streamlit reruns.
        st.stop()
    api = ApiClient(client_id)

    load_reference_data(api)
    if st.session_state.refresh_chats:
        refresh_conversations(api)

    # Restore the chat named in the URL (reload, shared tab, back button).
    url_thread = st.query_params.get("chat")
    if url_thread and not THREAD_ID_PATTERN.match(url_thread):
        set_thread(None)
    elif url_thread and url_thread != st.session_state.thread_id and st.session_state.persistence:
        open_conversation(api, url_thread)

    render_sidebar(api)

    # Read input first, so the welcome screen disappears as soon as you send.
    prompt = st.chat_input(
        "Ask anything about your documents",
        accept_file="multiple",
        file_type=ACCEPTED_TYPES,
    )
    question = None
    if prompt:
        if prompt.files:
            index_documents(api, prompt.files)
        question = (prompt.text or "").strip() or None
    elif st.session_state.pending_question:
        question = st.session_state.pending_question
        st.session_state.pending_question = None

    # Header
    title_col, docs_col = st.columns([0.7, 0.3], vertical_alignment="center")
    title_col.markdown("##### Corrective RAG")
    count = len(st.session_state.indexed_files or [])
    if docs_col.button(
        f"{count} document{'s' if count != 1 else ''}" if count else "Upload documents",
        icon=":material/description:", width="stretch",
    ):
        documents_dialog(api)

    messages = st.session_state.messages
    if question:
        messages.append({"role": "user", "content": question})

    if not messages:
        st.markdown('<h1 class="crag-welcome">What can I help with?</h1>', unsafe_allow_html=True)
        if count:
            st.pills(
                "Suggestions", SUGGESTIONS, key="suggestion",
                on_change=pick_suggestion, label_visibility="collapsed",
            )
        elif st.button("Upload PDF, DOCX or TXT files to ask questions about them",
                       icon=":material/attach_file:", type="tertiary", width="stretch"):
            documents_dialog(api)
        st.markdown(
            '<p class="crag-hint">Tip: attach files with the paperclip in the message box to index them.</p>',
            unsafe_allow_html=True,
        )
        return

    for index, message in enumerate(messages):
        render_message(message, index)

    if not question:
        st.markdown(
            '<p class="crag-hint">Answers come from your documents, with web search as a fallback. '
            "Check important information.</p>",
            unsafe_allow_html=True,
        )
        return

    with st.chat_message("assistant", avatar=":material/deployed_code:"):
        with st.spinner("Thinking…"):
            try:
                data = api.query(question, st.session_state.thread_id)
                messages.append(assistant_message(data.get("answer", ""), data.get("sources"), data.get("trace")))
                if data.get("thread_id"):
                    set_thread(data["thread_id"])
                    st.session_state.refresh_chats = True
            except ApiError as error:
                messages.append({"role": "assistant", "error": True, "content": f"Something went wrong: {error}"})
    st.rerun()


main()
