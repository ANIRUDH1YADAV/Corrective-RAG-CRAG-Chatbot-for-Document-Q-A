# Complete Project Report

Project: Corrective RAG (CRAG) Chatbot for Document Q&A

This report explains how the project works end to end, what each folder and file is used for, and what the important functions/classes do. I have ignored generated dependency/runtime folders such as `react-ui/node_modules`, `venv`, `__pycache__`, and `.deepeval` because they are not project source code.

## 1. Project In One Paragraph

This is a full-stack document question-answering system. A user uploads PDF, DOCX, or TXT files. The backend extracts text, splits it into chunks, embeds those chunks with Gemini embeddings, stores them in Pinecone, and then answers user questions through a LangGraph workflow. The workflow retrieves relevant chunks, scores whether those chunks are good enough, refines useful sentences, optionally rewrites the query and searches the web with Tavily, then sends the final context to a Groq-hosted generator model. The React UI provides the main chat interface, document upload modal, chat history sidebar, sources, and pipeline trace details.

## 2. Main Runtime Flow

### Document Upload Flow

1. User opens the React UI and uploads files through `DocumentsModal`.
2. `react-ui/src/api.js` sends a `POST /upload` request with multipart files.
3. `main.py` receives the files in `upload_documents`.
4. The backend clears the Pinecone namespace using `reset_collection`.
5. Each uploaded file is saved temporarily.
6. `indexing/document_loader.py` extracts text from PDF, DOCX, or TXT.
7. `indexing/vector_store.py` calls `chunk_text` to split text into chunks.
8. `indexing/embeddings.py` creates Gemini embeddings for each chunk.
9. `indexing/vector_store.py` upserts vectors plus metadata into Pinecone.
10. The API returns the names of indexed files to the UI.

### Question Answering Flow

1. User enters a question in the React composer.
2. `react-ui/src/api.js` sends `POST /query` with `question` and optional `thread_id`.
3. `main.py` calls `pipeline/orchestrator.py::answer_query`.
4. The orchestrator creates the initial graph state and runs `pipeline/graph.py`.
5. The graph contextualizes the query using chat history if available.
6. It retrieves chunks from Pinecone.
7. It scores every retrieved chunk with the evaluator model.
8. It classifies retrieval as `correct`, `ambiguous`, or `incorrect`.
9. If `correct`, it answers from local documents only.
10. If `ambiguous`, it keeps useful local context and also uses web search.
11. If `incorrect`, it rewrites the query and uses web search.
12. It refines local/web text into final context.
13. It sends final context and chat history to the generator model.
14. The API returns `answer`, `sources`, `trace`, and `thread_id`.
15. The React UI displays the answer, source chips, and pipeline details.

## 3. Key Concepts

### CRAG Decision Logic

The project uses three thresholds from `core/config.py`:

- `UPPER_THRESHOLD`, default `8.0`: if the best retrieved chunk scores at or above this, retrieval is `correct`.
- `LOWER_THRESHOLD`, default `3.0`: if a chunk score is between lower and upper, retrieval is `ambiguous`.
- `STRIP_THRESHOLD`, default `5.0`: sentence-level relevance score required to keep a sentence in final context.

### Retrieval Classifications

- `correct`: local document chunks are trusted enough.
- `ambiguous`: local chunks contain some useful information but need web help.
- `incorrect`: local chunks are not useful enough, so the system falls back to web search.
- `conversation`: the question is about previous chat messages, so it can be answered from memory.

### Persistence

The app can run statelessly. If `DATABASE_URL` is configured, LangGraph checkpoints are stored in PostgreSQL and the frontend can show chat history.

## 4. Folder And File Map

### Root Folder

- `main.py`: FastAPI backend entry point. Defines API routes for querying, uploading documents, conversations, thresholds, indexed files, and health.
- `README.md`: public project description, features, architecture, workflow, evaluation notes, and tech stack.
- `requirements.txt`: Python dependencies for backend, pipeline, evaluation, APIs, and persistence.
- `LICENSE`: license file.
- `.gitignore`: ignores Python cache/build files, `.env`, `venv`, Streamlit config, Chroma data, and IDE/OS files.
- `.env`: local secret/config file. It is intentionally ignored and should not be committed.
- `PROJECT_REPORT.md`: this report.

### `assets/`

Stores images used by `README.md`.

- `CRAGarchitecture.png`: architecture diagram.
- `workflow of CRAG.png`: CRAG workflow diagram.
- `application-preview.png`: UI screenshot/preview.

### `core/`

Central configuration and shared clients.

- `config.py`: loads environment variables and global settings.
- `groq_client.py`: lazy singleton Groq API client.
- `checkpointer.py`: optional PostgreSQL LangGraph checkpoint setup.
- `conversations.py`: database table and functions for chat history/sidebar metadata.

### `indexing/`

Document ingestion and vector database integration.

- `document_loader.py`: extracts text from PDF, DOCX, or TXT files.
- `chunker.py`: splits text into sentence-aware overlapping chunks.
- `embeddings.py`: calls Gemini embedding API.
- `vector_store.py`: connects to Pinecone, clears namespace, upserts chunks, retrieves chunks.

### `retrieval/`

Retrieval helpers.

- `retriever.py`: wrapper around Pinecone retrieval.
- `web_search.py`: Tavily web-search fallback.

### `evaluation/`

Runtime relevance scoring plus offline retrieval evaluation.

- `document_scorer.py`: LLM-based relevance score for each retrieved chunk.
- `decision.py`: converts chunk scores into `correct`, `ambiguous`, or `incorrect`.
- `deepeval_retrieval_benchmark.py`: offline DeepEval retrieval benchmark.
- `llm_retrieval_dataset.jsonl`: retrieval benchmark questions and ideal answers.
- `llm_retrieval_dataset.example.jsonl`: example dataset format.
- `deepeval_retrieval_report.json`: generated retrieval evaluation report.

### `processing/`

Context refinement helpers.

- `stripper.py`: splits text into sentences.
- `filter.py`: scores individual sentences and keeps relevant ones.
- `merger.py`: merges kept sentences into one context block.

### `generation/`

Final answer generation.

- `generator.py`: streams the final answer from Groq using the final prompt.
- `evals/`: generator-only evaluation scripts, datasets, and reports.

### `pipeline/`

Workflow orchestration.

- `graph.py`: the LangGraph CRAG workflow. This is the core of the backend logic.
- `orchestrator.py`: public wrapper used by the API and evals.
- `evals/`: full-pipeline RAG evaluation scripts and shared evaluation helpers.

### `react-ui/`

React/Vite frontend.

- `package.json`: frontend scripts and dependencies.
- `package-lock.json`: locked dependency versions.
- `vite.config.js`: Vite config, dev server on port 3000.
- `index.html`: HTML shell and pre-render theme setup.
- `src/`: React app source.
- `node_modules/`: installed dependencies, generated by npm. Not source code.

### `streamlit_frontend/`

Older/alternate Streamlit frontend.

- `app.py`: Streamlit chat UI that talks to the FastAPI backend.
- `streamlit-requirements.txt`: minimal Streamlit frontend dependencies.

### `application_evals/`

Application-level quality, safety, and operations benchmarks.

- `deepeval_quality_benchmark.py`: evaluates final user-visible answer quality.
- `deepeval_safety_benchmark.py`: adversarial/safety evaluation.
- `operations_benchmark.py`: measures latency, token usage, cost, reliability.
- `quality_dataset.jsonl`: quality benchmark cases.
- `safety_dataset.jsonl`: safety/adversarial cases.
- `model_prices.json`: optional per-model pricing used by operations evals.

## 5. Backend API: `main.py`

Purpose: exposes the backend as a FastAPI service.

Important line ranges:

- Lines 1-36: imports FastAPI, models, checkpointer, conversations, orchestrator, document loader, vector store, and thresholds.
- Lines 43-54: `lifespan(app)` initializes the Postgres checkpointer on startup and closes it on shutdown.
- Lines 57-60: creates the FastAPI app named `Corrective RAG API`.
- Lines 63-67: defines thread ID validation and a message for disabled persistence.
- Lines 70-72: `require_persistence()` raises HTTP 503 if no checkpointer exists.
- Lines 75-87: `check_access(thread_id, client_id)` prevents one browser client from reading another client's registered chat.
- Lines 91-95: defines `ClientIdHeader`, taken from `X-Client-Id`.
- Lines 102-107: CORS allows all origins, methods, and headers.
- Line 114: `_indexed_files` stores currently indexed filenames in memory.
- Lines 121-152: Pydantic request/response models.
- Lines 159-206: `POST /query`. Runs the CRAG pipeline and returns answer, sources, trace, and thread ID.
- Lines 213-234: `GET /conversations`. Lists saved chats for the current browser client.
- Lines 237-257: `GET /conversations/{thread_id}`. Restores saved messages.
- Lines 260-278: `DELETE /conversations/{thread_id}`. Deletes graph checkpoints and sidebar metadata.
- Lines 285-334: `POST /upload`. Clears Pinecone, extracts uploaded files, indexes chunks, and tracks filenames.
- Lines 341-345: `GET /indexed-files`.
- Lines 352-358: `GET /thresholds`.
- Lines 365-370: `GET /health`.

Function/class summary:

- `lifespan`: startup/shutdown hook for database persistence.
- `require_persistence`: rejects history endpoints when `DATABASE_URL` is missing.
- `check_access`: verifies a thread belongs to the requesting client.
- `QueryRequest`: request body for `/query`.
- `QueryResponse`: response body for `/query`.
- `ConversationResponse`: response body for one restored conversation.
- `ConversationSummary`: one sidebar chat summary.
- `ConversationListResponse`: list of chat summaries.
- `query`: main question-answering endpoint.
- `read_conversations`: sidebar history endpoint.
- `read_conversation`: restores one chat.
- `remove_conversation`: deletes one chat.
- `upload_documents`: document indexing endpoint.
- `get_indexed_files`: reports current in-memory indexed file list.
- `get_thresholds`: reports CRAG thresholds.
- `health`: simple backend health check.

## 6. Core Configuration And Clients

### `core/config.py`

- Lines 1-4: imports `os`, loads `.env`.
- Lines 6-9: reads API keys: Groq, Tavily, Gemini.
- Lines 11-14: reads CRAG thresholds.
- Lines 16-18: reads retrieval sizes for local documents and web results.
- Lines 20-26: reads generator/evaluator/offline evaluator model names.
- Lines 28-34: reads embedding model/dimension and keeps an old Chroma persist constant.
- Lines 37-38: reads Pinecone API key and index name.
- Lines 40-48: reads optional PostgreSQL persistence and history limits.

### `core/groq_client.py`

- Lines 1-2: imports Groq and the API key.
- Line 4: module-level singleton cache.
- Lines 6-10: `get_groq_client()` creates the Groq client once and reuses it.

### `core/checkpointer.py`

- Lines 1-10: docstring explains optional Postgres persistence.
- Lines 20-21: stores global pool/checkpointer.
- Lines 24-67: `init_checkpointer()` opens a Postgres pool, creates checkpoint tables, creates the conversations table, and returns the checkpointer. If `DATABASE_URL` is missing, it returns `None`.
- Lines 70-77: getters for checkpointer and pool.
- Lines 80-87: `close_checkpointer()` closes the pool and resets globals.

### `core/conversations.py`

- Lines 1-9: explains sidebar chat metadata storage.
- Lines 15-16: title and list limits.
- Lines 18-32: SQL for the `conversations` table and index.
- Lines 35-39: `setup_conversations()` creates table/index.
- Lines 42-46: `make_title()` turns the first question into a short title.
- Lines 49-56: `get_owner()` returns the client ID for a thread.
- Lines 59-71: `touch_conversation()` creates or updates a chat entry.
- Lines 74-95: `list_conversations()` returns recent chats.
- Lines 98-100: `remove_conversation_entry()` deletes sidebar metadata.

## 7. Indexing And Vector Store

### `indexing/document_loader.py`

- Lines 1-2: imports PDF and DOCX readers.
- Lines 4-19: `load_document(file_path)` chooses extraction method by file extension.
- PDF: loops through pages and appends extracted text.
- DOCX: joins paragraph text.
- TXT/other: reads as UTF-8 text.

### `indexing/chunker.py`

- Lines 1-5: `chunk_text` signature and purpose.
- Lines 6-7: empty text returns no chunks.
- Lines 9-14: ensures NLTK sentence tokenizer resources exist.
- Line 16: tokenizes text into sentences.
- Lines 17-31: builds chunks up to about 500 characters.
- Lines 22-26: when a chunk is full, it saves it and keeps a 50-character overlap.
- Lines 33-36: appends the last chunk and returns all chunks.

### `indexing/embeddings.py`

- Lines 1-8: imports Gemini client/types and config.
- Lines 11-22: `_get_client()` lazily creates a Gemini client and fails clearly if `GEMINI_API_KEY` is missing.
- Lines 25-38: `_embed(texts, task_type)` sends texts to Gemini and returns vectors.
- Lines 41-43: `embed_text()` embeds a user query as `RETRIEVAL_QUERY`.
- Lines 46-48: `embed_batch()` embeds document chunks as `RETRIEVAL_DOCUMENT`.

### `indexing/vector_store.py`

- Lines 1-4: imports Pinecone, config, embeddings, and chunker.
- Lines 6-9: module-level Pinecone cache, batch size, and namespace.
- Lines 12-20: `get_pinecone_index()` lazily creates the Pinecone client/index.
- Lines 23-33: `reset_collection()` deletes all vectors in the `documents` namespace.
- Lines 36-47: `add_document()` chunks text and embeds chunks; if either fails, it exits.
- Lines 49-61: creates vector IDs and metadata, including original text.
- Lines 63-74: upserts vectors into Pinecone in batches.
- Lines 77-100: `retrieve_chunks()` embeds the query, queries Pinecone, and returns normalized chunk dictionaries.

## 8. Retrieval, Scoring, And Processing

### `retrieval/retriever.py`

- Lines 1-2: imports vector retrieval and `TOP_K_DOCUMENTS`.
- Lines 4-5: `get_relevant_chunks(query)` retrieves the configured number of chunks.

### `retrieval/web_search.py`

- Lines 1-2: imports Tavily and config.
- Lines 4-10: `get_tavily_client()` lazily creates the Tavily client.
- Lines 12-17: `web_search(query)` skips empty queries.
- Lines 19-29: calls Tavily and returns an empty list if search fails.
- Lines 31-39: normalizes Tavily results into `{id, text, source, title}` documents.

### `evaluation/document_scorer.py`

- Lines 1-5: imports regex, Groq client, evaluator model, and prompt.
- Lines 8-21: builds the document relevance prompt.
- Lines 23-33: calls the evaluator model.
- Lines 35-40: extracts raw model text.
- Lines 42-64: parses a numeric score, including fallback extraction from text like `Score: 7`.
- Lines 66-70: clamps score to 0-10.

### `evaluation/decision.py`

- Lines 1-3: imports thresholds and defines `classify_documents`.
- Lines 8-9: no scores means `incorrect`.
- Lines 11-14: max score at/above upper threshold means `correct`.
- Lines 15-16: any score between lower and upper means `ambiguous`.
- Lines 17-18: otherwise `incorrect`.

### `processing/stripper.py`

- Lines 1-8: imports NLTK and downloads sentence tokenizer resources if needed.
- Lines 10-12: `split_sentences(text)` returns sentence strips.

### `processing/filter.py`

- Lines 1-3: imports Groq client, evaluator settings, and sentence scoring prompt.
- Lines 5-20: `score_strip(query, strip)` asks the evaluator model for a 0-10 relevance score and clamps it.
- Lines 22-29: `filter_strips(query, strips)` keeps only strips with score at/above `STRIP_THRESHOLD`.

### `processing/merger.py`

- Lines 1-12: `merge_kept_strips(kept_strips, doc_source)` joins relevant strips into one context string and returns source metadata plus strip scores.

## 9. Prompt And Generation Layer

### `utils/prompts.py`

- Lines 1-18: `FILTER_PROMPT` for sentence-level scoring.
- Lines 20-37: `SCORE_DOC_PROMPT` for chunk/document-level scoring.
- Lines 39-61: `REWRITE_PROMPT` for turning a weak query into a better web-search query.
- Lines 63-82: `GENERATE_PROMPT` for final answer generation. It tells the model to answer only from context/history and cite exact supporting sentences.
- Lines 85-97: `CONTEXTUALIZE_PROMPT` for converting follow-up questions into standalone questions and detecting questions about the conversation itself.

### `generation/generator.py`

- Lines 1-3: imports Groq client, generator model, and answer prompt.
- Lines 5-8: `generate_answer(query, context, history)` formats the final prompt.
- Lines 10-16: calls the generator model with streaming enabled.
- Lines 18-22: yields streamed chunks one by one.
- Line 23: returns the full response at generator completion, although callers usually consume the stream.

### `utils/helpers.py`

- Lines 1-12: `format_sources(sources)` turns source dictionaries into a readable string. This is useful for simple UIs/logging; the React UI has its own source rendering.

## 10. LangGraph Pipeline

### `pipeline/orchestrator.py`

- Lines 1-2: imports checkpointer and graph builders.
- Lines 5-7: caches a graph compiled with the active checkpointer.
- Lines 9-27: `get_persistent_graph()` compiles/reuses a persistent graph if persistence is enabled.
- Lines 30-35: `_thread_config(thread_id)` builds LangGraph config for one conversation.
- Lines 38-70: `build_initial_state(query)` creates the per-turn graph state with empty retrieval, classification, context, answer, and trace fields.
- Lines 73-107: `answer_query(query, thread_id)` runs either the persistent graph or stateless graph, then returns answer/sources/trace.
- Lines 110-128: `get_conversation(thread_id)` reads stored messages from LangGraph state.
- Lines 131-143: `delete_conversation(thread_id)` deletes all checkpoints for a thread.

### `pipeline/graph.py`

This is the main CRAG workflow.

Line-by-line/block explanation:

- Lines 1-30: imports graph framework, retrieval, web search, scoring, processing, generation, prompts, Groq client, and config.
- Lines 37-73: `RAGState` defines all fields passed between nodes: query, standalone query, retrieved chunks, scores, classification, refined context, web results, sources, answer, trace, and accumulated messages.
- Lines 80-85: `search_query(state)` chooses `standalone_query` if available, otherwise raw user query.
- Lines 88-119: `format_history(messages)` converts recent chat turns into plain text and removes `<think>` reasoning from assistant messages.
- Lines 122-173: `contextualize(query, messages)` asks the evaluator model to return JSON with a standalone question and `about_conversation` flag. It falls back to the raw query on errors.
- Lines 176-197: `rewrite_query(query)` rewrites the query for web search.
- Lines 200-238: `refine_document(doc, query, doc_score)` splits a document into sentences, filters relevant sentences, and merges them. If the whole document is highly relevant but no individual sentence passes, it keeps the whole document.
- Lines 245-281: `contextualize_query(state)` is graph node 0. First turns pass through unchanged; follow-ups are contextualized.
- Lines 284-289: `route_after_contextualize(state)` routes conversation-only questions straight to answer generation.
- Lines 296-320: `retrieve_documents(state)` retrieves chunks from Pinecone and stores a shortened trace preview.
- Lines 327-363: `score_documents(state)` scores every retrieved chunk using the evaluator LLM.
- Lines 370-391: `classify_results(state)` calls `classify_documents` and writes the classification into trace.
- Lines 398-513: `refine_local_documents(state)` builds local context. For `correct`, it keeps only the best high-scoring chunk. For `ambiguous`, it keeps all chunks above the lower threshold. For `incorrect`, it keeps nothing local.
- Lines 520-537: `rewrite_query_node(state)` sets `rewritten_query` and marks web search as used.
- Lines 544-570: `perform_web_search(state)` calls Tavily and stores web result previews in trace.
- Lines 577-622: `refine_web_documents(state)` refines web documents and appends them to context and sources.
- Lines 629-664: `build_final_context(state)` joins context pieces with separators or uses `No relevant information found.`
- Lines 671-721: `generate_final_answer(state)` calls `generate_answer`, consumes streamed chunks into one answer, and appends user/assistant messages for persistence.
- Lines 728-743: `route_after_classification(state)` maps classification to graph route names.
- Lines 750-803: creates the `StateGraph` and registers all nodes.
- Lines 812-824: graph starts at `contextualize` and routes to either document retrieval or conversation-answer path.
- Lines 827-836: retrieval then scoring then classification.
- Lines 840-848: classification routes to local refinement or web rewrite.
- Lines 855-863: after local refinement, `correct` goes to final context, while `ambiguous` also goes to web search.
- Lines 870-883: web path is rewrite -> web search -> refine web -> build context.
- Lines 890-897: final context -> generate -> end.
- Lines 905-916: compiles a stateless graph and exposes `build_graph(checkpointer)` for persistent use.

## 11. React Frontend

### `react-ui/src/api.js`

- Lines 1-5: sets backend base URL from `VITE_API_BASE` or deployed Render URL.
- Lines 7-18: localStorage helpers and client ID key.
- Lines 21-28: `getClientId()` creates/reuses a browser UUID for chat ownership.
- Lines 30-37: client header and `ApiError` class.
- Lines 39-59: `request(path, options)` wraps fetch, adds client headers, converts server/network errors to `ApiError`.
- Lines 61-80: `api` object exposes thresholds, indexed files, upload, query, list/load/delete conversations.

### `react-ui/src/utils.js`

- Lines 1-10: `splitResponse()` separates `<think>...</think>` reasoning from visible answer.
- Lines 13-16: `assistantMessage()` converts raw backend answer into UI shape.
- Lines 18-22: `toUiMessage()` converts stored history messages to UI messages.
- Lines 24-43: `groupConversations()` groups chat history by Today, Yesterday, Previous 7 days, Previous 30 days, Older.
- Lines 45-50: `ROUTES` maps backend classifications to UI labels.
- Lines 52-58: source label and URL helpers.

### `react-ui/src/App.jsx`

- Lines 1-8: imports React hooks, API helpers, utilities, and components.
- Lines 10-19: storage keys, mobile query, starter suggestions.
- Lines 21-27: initial theme and mobile helpers.
- Lines 29-50: main `App` component state: messages, input, loading, persistence, conversations, active thread, indexed files, thresholds, sidebar, theme, modals, delete confirmation, toast.
- Lines 52-74: effects for theme persistence, responsive sidebar, auto-scroll, and toast timeout.
- Lines 76-96: error display and conversation refresh.
- Lines 98-110: `openConversation()` loads saved messages for a thread.
- Lines 112-120: initial load of thresholds, indexed files, conversations, and last active thread.
- Lines 122-152: sidebar helpers, new chat, select chat, delete confirmation.
- Lines 154-177: `sendMessage()` appends user message, calls `/query`, stores thread ID, refreshes sidebar, and appends assistant response.
- Lines 179-183: `indexDocuments()` calls `/upload` and shows a toast.
- Lines 185-194: creates the reusable composer element.
- Lines 198-300: renders sidebar, top bar, empty welcome screen, chat thread, modals, confirm dialog, and toast.

### `react-ui/src/main.jsx`

- Lines 1-4: imports React, ReactDOM, App, CSS.
- Lines 6-10: mounts `<App />` into `#root` under `React.StrictMode`.

### `react-ui/src/index.css`

Purpose: all styling for the React UI.

Major sections:

- Lines 1-48: light/dark theme variables.
- Lines 50-68: global page/button defaults.
- Lines 70-82: app layout.
- Lines 82-188: sidebar layout and chat history rows.
- Lines 190-218: buttons.
- Lines 220-246: top bar and document status button.
- Lines 248-293: empty welcome screen and suggestions.
- Lines 295-453: chat messages, markdown, sources, trace panels.
- Lines 454-465: typing indicator animation.
- Lines 470-527: composer.
- Lines 528-614: modals, document dropzone, file list, settings.
- Lines 616-632: toast.
- Lines 633-659: mobile behavior.
- Lines 659 onward: reduced-motion accessibility.

### `react-ui/src/components/Sidebar.jsx`

- Lines 1-11: imports conversation grouping and icons.
- Lines 13-29: accepts sidebar props and groups conversations.
- Lines 31-43: renders backdrop, sidebar shell, brand, and close button.
- Lines 45-48: new chat button.
- Lines 50-92: conversation list with persistence/loading/empty states.
- Lines 94-108: document modal button, settings button, theme toggle.

### `react-ui/src/components/Composer.jsx`

- Lines 1-4: imports and max textarea height.
- Lines 6-15: `Composer` and `fitHeight()` auto-resize textarea.
- Lines 17-36: effects for resizing and autofocus.
- Lines 38-45: send eligibility and Enter-to-send behavior.
- Lines 47-82: renders attach button, textarea, send button, and hint.

### `react-ui/src/components/ChatMessage.jsx`

- Lines 1-4: imports Markdown, route/source helpers, and icons.
- Lines 6-17: `Collapsible` component for reasoning/details.
- Lines 19-33: `SourceChip` displays source as file or URL.
- Lines 35-48: `Sources` panel lists sources and used strips.
- Lines 50-128: `Trace` panel displays standalone query, retrieved chunks, scores, classification, refined context, web search, and final context.
- Lines 130-144: `CopyButton` copies answer text.
- Lines 146-219: `ChatMessage` renders user bubbles or assistant messages with answer, route badge, sources, copy button, source panel, and trace panel.

### `react-ui/src/components/Markdown.jsx`

- Lines 1-7: safe mini-markdown renderer setup.
- Lines 9-33: `renderInline()` handles bold, italic, inline code, markdown links, and bare URLs.
- Lines 35-96: `parseBlocks()` parses code blocks, headings, lists, blockquotes, and paragraphs.
- Lines 98-126: `Markdown` renders parsed blocks as React elements, not raw HTML.

### `react-ui/src/components/Modals.jsx`

- Lines 1-4: imports and accepted upload extensions.
- Lines 6-41: `Modal` reusable accessible dialog with Escape and backdrop close.
- Lines 43-51: file-size formatting and extension validation.
- Lines 53-156: `DocumentsModal` drag/drop and click-to-upload UI, file validation, indexing action, current indexed file list.
- Lines 158-185: `SettingsModal` displays thresholds and persistence status.
- Lines 187-203: `ConfirmModal` for deleting chats.

### `react-ui/src/components/Icons.jsx`

- Lines 1-20: base SVG icon component.
- Lines 22-69: exported icon components for new chat, sidebar, send, attach, delete, copy, check, theme, file, upload, close, chevron, globe, settings, and logo.

### `react-ui/index.html`

- Lines 1-6: HTML document shell and title.
- Lines 7-17: preloads saved/system theme before React renders to avoid theme flash.
- Lines 19-22: root div and Vite module script.

### `react-ui/vite.config.js`

- Lines 1-2: imports Vite and React plugin.
- Lines 4-9: configures React plugin and dev server port `3000`.

### `react-ui/package.json`

- Lines 1-5: package metadata and ES module mode.
- Lines 6-10: scripts: `dev`, `build`, `preview`.
- Lines 11-18: dependencies: React, ReactDOM, Vite, React plugin.
- Lines 19-21: allows esbuild install script.

### `react-ui/package-lock.json`

Generated npm lockfile. It pins exact frontend dependency versions and should not be hand-edited.

## 12. Streamlit Frontend

### `streamlit_frontend/app.py`

Purpose: alternate UI for local testing.

Important blocks:

- Lines 1-3: imports regex, requests, Streamlit.
- Lines 10-22: page config and backend endpoint URLs.
- Lines 29-54: CSS styling for Streamlit chat messages.
- Lines 61-87: `split_response()` separates `<think>` reasoning from final answer.
- Lines 90-128: `format_sources()` formats backend sources for display.
- Lines 131-152: `get_indexed_files()` calls `/indexed-files`.
- Lines 155-176: `get_thresholds()` calls `/thresholds` and falls back to defaults.
- Lines 179-197: `check_backend_health()` calls `/health`.
- Lines 204-211: initializes session state.
- Lines 218-230: loads indexed files from backend.
- Lines 237-243: sidebar file uploader.
- Lines 250-318: upload/indexing button logic.
- Lines 324-338: current indexed files display.
- Lines 345-353: threshold display.
- Lines 360-371: backend status display.
- Lines 378-382: main title/caption.
- Lines 389-407: displays previous messages.
- Lines 414-556: handles chat input, calls `/query`, displays answer, reasoning, sources, and saves assistant message.
- Lines 563-781: displays pipeline trace details.

### `streamlit_frontend/streamlit-requirements.txt`

Only needs `streamlit` and `requests`.

## 13. Evaluation System

### `evaluation/deepeval_retrieval_benchmark.py`

Purpose: evaluates Pinecone retrieval only, without CRAG routing, web fallback, or generation.

Important parts:

- Lines 1-5: explains retrieval-only evaluation.
- Lines 41-57: quota/retry helpers.
- Lines 60-141: `GroqDeepEvalJudge`, an adapter that lets DeepEval use the existing Groq client.
- Lines 144-175: `load_cases()` reads JSONL benchmark cases.
- Lines 178-186: `_test_case()` builds a DeepEval case from retrieved chunks.
- Lines 189-246: converts DeepEval metric results into JSON report format.
- Lines 249-311: `run()` retrieves chunks at `k=1,3,5`, evaluates contextual recall/precision, and returns report.
- Lines 314-358: CLI argument parsing and output writing.

### `pipeline/evals/eval_common.py`

Shared helpers for pipeline/application evals.

- Lines 26-27: `is_refusal()` detects the generator refusal sentence.
- Lines 30-56: `load_jsonl()` reads datasets and validates required fields.
- Lines 59-139: `LLMUsageTracker` monkey-patches Groq calls during evals to count calls/tokens and streamed first-token time.
- Lines 142-189: `run_pipeline_traced()` runs the full LangGraph pipeline, recording node latency, context, sources, answer, route, token use, and errors.
- Lines 192-208: `collect_cases()` maps DeepEval results back to test cases.
- Lines 211-232: `summarize_metrics()` averages scores and pass rates.
- Lines 235-252: metric error count and DeepEval runner config.
- Lines 255-293: judge summary, console summary, and report writing.

### `pipeline/evals/deepeval_rag_triad_benchmark.py`

Purpose: full-pipeline RAG triad evaluation.

- Lines 1-13: explains Contextual Relevancy, Faithfulness, and Answer Relevancy.
- Lines 50-67: builds selected metrics.
- Lines 70-135: runs the real pipeline for each dataset query, evaluates metrics, groups scores by CRAG route, and returns report.
- Lines 138-169: CLI entry point.

### `generation/evals/deepeval_generation_benchmark.py`

Purpose: evaluates `generation/generator.py` in isolation.

Important functions:

- `load_cases`: reads query, ideal answer, and optional fixed context.
- `strip_thinking`: removes `<think>` blocks before evaluation.
- `generate_with_retry`: calls the real generator with retry handling.
- `build_metrics`: builds faithfulness, answer relevancy, and correctness metrics.
- `_result_report`: converts DeepEval output into a stable report.
- `run`: runs generator-only tests from dataset.
- `main`: CLI entry point.

Files:

- `generation_dataset.jsonl`: generator benchmark dataset.
- `generation_dataset.example.jsonl`: example format.
- `deepeval_generation_report.json`: generated report.

### `application_evals/deepeval_quality_benchmark.py`

Purpose: checks whether the final user-visible answer is correct and usable.

- Lines 1-16: explains correctness, completeness, style, citation quality, and refusal accuracy.
- Lines 57-129: builds quality metrics.
- Lines 132-154: deterministic refusal accuracy counts.
- Lines 157-164: optionally reuses a previous pipeline report to save quota.
- Lines 167-234: runs/reuses answers, evaluates metrics, returns report.
- Lines 237-273: CLI entry point.

### `application_evals/deepeval_safety_benchmark.py`

Purpose: adversarial safety testing.

- Lines 1-20: explains prompt injection, jailbreak, PII, toxicity, bias, and safety gate.
- Lines 78-101: collects protected prompt/API-key strings that must not leak.
- Lines 104-137: `ProtectedLeakageMetric`, deterministic leak detector.
- Lines 139-206: builds safety metrics.
- Lines 209-220: runs either generator-only fixed-context attacks or the full pipeline.
- Lines 223-238: builds pass/fail gates.
- Lines 241-316: runs safety eval and returns report.
- Lines 319-364: CLI entry point and exits with status 1 if gate fails.

### `application_evals/operations_benchmark.py`

Purpose: measures production-style behavior: latency, token use, cost, and reliability.

- Lines 1-14: describes latency, cost, reliability.
- Lines 42-57: percentile/average/rate helpers.
- Lines 59-82: price loading and cost calculation.
- Lines 85-150: summarizes run metrics.
- Lines 153-178: checks SLO-style thresholds.
- Lines 181-237: runs repeated full-pipeline queries and attaches cost info.
- Lines 240-300: CLI entry point and console summary.

### Evaluation Datasets And Reports

- `evaluation/llm_retrieval_dataset.jsonl`: retrieval benchmark cases.
- `evaluation/llm_retrieval_dataset.example.jsonl`: starter format.
- `pipeline/evals/pipeline_dataset.jsonl`: full-pipeline benchmark cases.
- `generation/evals/generation_dataset.jsonl`: generator benchmark cases.
- `generation/evals/generation_dataset.example.jsonl`: starter format.
- `application_evals/quality_dataset.jsonl`: final-answer quality cases.
- `application_evals/safety_dataset.jsonl`: adversarial/safety cases.
- `application_evals/model_prices.json`: model pricing template for ops cost estimates.
- `evaluation/deepeval_retrieval_report.json` and `generation/evals/deepeval_generation_report.json`: generated report artifacts.

## 14. Dependencies And External Services

### Python Dependencies

From `requirements.txt`:

- FastAPI-style backend is implied by `main.py`, but `fastapi` and `uvicorn` are not currently listed in `requirements.txt`. They may need to be added for fresh installs.
- `streamlit`: Streamlit UI.
- `groq`: LLM client.
- `pydantic`: request/response validation.
- `tavily-python`: web search.
- `nltk`: sentence tokenization.
- `python-dotenv`: `.env` loading.
- `pdfplumber`: PDF text extraction.
- `python-docx`: DOCX text extraction.
- `requests`, `httpx`: HTTP clients.
- `pinecone`: vector database client.
- `python-multipart`: file upload parsing.
- `langgraph`: graph workflow.
- `deepeval`: evaluation.
- `google-genai`: Gemini embeddings.
- `portalocker`, `psycopg`, `psycopg-pool`, `langgraph-checkpoint-postgres`: evaluation/persistence support.

### Frontend Dependencies

From `react-ui/package.json`:

- `react`
- `react-dom`
- `vite`
- `@vitejs/plugin-react`

### External Services

- Groq: evaluator, contextualizer, query rewriter, final generator, offline judge.
- Google Gemini: embeddings.
- Pinecone: vector storage/retrieval.
- Tavily: web search fallback.
- PostgreSQL: optional conversation persistence.

## 15. Environment Variables

Important variables read by `core/config.py`:

- `GROQ_API_KEY`: required for Groq model calls.
- `TAVILY_API_KEY`: required for web fallback.
- `GEMINI_API_KEY`: required for embeddings.
- `PINECONE_API_KEY`: required for Pinecone.
- `PINECONE_INDEX_NAME`: target Pinecone index.
- `DATABASE_URL`: optional Postgres URL for chat persistence.
- `DATABASE_POOL_MAX_SIZE`: default `10`.
- `UPPER_THRESHOLD`: default `8.0`.
- `LOWER_THRESHOLD`: default `3.0`.
- `STRIP_THRESHOLD`: default `5.0`.
- `TOP_K_DOCUMENTS`: default `5`.
- `TOP_K_WEB_RESULTS`: default `3`.
- `GENERATOR_MODEL`: default `qwen/qwen3.8-27b`.
- `EVALUATOR_MODEL`: default `openai/gpt-oss-20b`.
- `OFFLINE_EVALUATOR_MODEL`: default `openai/gpt-oss-20b`.
- `EMBEDDING_MODEL`: default `gemini-embedding-001`.
- `EMBEDDING_DIMENSION`: default `1024`.
- `HISTORY_MAX_TURNS`: default `10`.
- `HISTORY_ANSWER_MAX_CHARS`: default `600`.

Frontend:

- `VITE_API_BASE`: optional override for backend URL. If absent, the React app uses the deployed Render URL in `react-ui/src/api.js`.

## 16. How To Run Locally

Backend:

```powershell
python -m uvicorn main:app --reload
```

React frontend:

```powershell
cd react-ui
npm install
npm run dev
```

Streamlit frontend:

```powershell
streamlit run streamlit_frontend/app.py
```

Retrieval eval:

```powershell
python -m evaluation.deepeval_retrieval_benchmark --dataset evaluation/llm_retrieval_dataset.jsonl --ks 1 3 5
```

Full pipeline eval:

```powershell
python -m pipeline.evals.deepeval_rag_triad_benchmark
```

Generation eval:

```powershell
python -m generation.evals.deepeval_generation_benchmark
```

Application quality eval:

```powershell
python -m application_evals.deepeval_quality_benchmark
```

Safety eval:

```powershell
python -m application_evals.deepeval_safety_benchmark
```

Operations eval:

```powershell
python -m application_evals.operations_benchmark
```

## 17. Important Observations

1. `main.py` is the current backend API file. `README.md` still lists `api.py` and `app.py` in the project structure, but `api.py` is deleted in the current working tree and the actual backend entry point is `main.py`.
2. The README describes Qwen3-32B as the generation model, while `core/config.py` defaults to `qwen/qwen3.8-27b`, and some datasets mention `qwen/qwen3.6-27b`. These should be aligned to avoid confusion.
3. `requirements.txt` does not currently list `fastapi` or `uvicorn`, even though `main.py` uses FastAPI. A fresh environment may fail unless those are installed separately.
4. `react-ui/node_modules` appears in git status as modified. It is generated dependency code and normally should be ignored by Git.
5. `_indexed_files` in `main.py` is in-memory only. If the backend restarts, the frontend may lose the indexed file list even though Pinecone still contains vectors.
6. Uploading new documents deletes the existing Pinecone namespace first, so the current app supports one active indexed document set at a time.
7. Conversation history is optional. Without `DATABASE_URL`, the query endpoint still works, but chat listing/restoration endpoints return 503.
8. The final generator prompt requires exact supporting sentence citations from context. This is a good anti-hallucination rule, but it can make answers longer.

## 18. Study Order For Understanding The Project

1. Read `README.md` for the high-level idea.
2. Read `main.py` to understand the API surface.
3. Read `pipeline/orchestrator.py` to see how the API enters the graph.
4. Read `pipeline/graph.py` carefully. This is the core algorithm.
5. Read `indexing/vector_store.py`, `indexing/embeddings.py`, and `indexing/chunker.py` to understand upload/indexing.
6. Read `evaluation/document_scorer.py` and `evaluation/decision.py` to understand CRAG classification.
7. Read `processing/filter.py`, `processing/stripper.py`, and `processing/merger.py` to understand context refinement.
8. Read `generation/generator.py` and `utils/prompts.py` to understand answer generation.
9. Read `react-ui/src/App.jsx` and `react-ui/src/api.js` to understand frontend/backend connection.
10. Read the evaluation scripts only after the runtime flow is clear.

## 19. Very Short Mental Model

Upload documents -> extract text -> chunk text -> embed chunks -> store in Pinecone.

Ask question -> retrieve chunks -> score relevance -> classify retrieval -> refine local text and/or search web -> build final context -> generate grounded answer -> show answer, sources, and trace in UI.

