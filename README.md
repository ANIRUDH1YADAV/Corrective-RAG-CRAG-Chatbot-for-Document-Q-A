#  Corrective RAG (CRAG) Chatbot for Document Question Answering

[![Python](https://img.shields.io/badge/Python-3.13-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-green.svg)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Workflow-purple.svg)](https://langchain-ai.github.io/langgraph/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-FF4B4B.svg)](https://streamlit.io/)
[![Pinecone](https://img.shields.io/badge/Pinecone-Vector%20Database-blue.svg)](https://www.pinecone.io/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Persistence-336791.svg)](https://www.postgresql.org/)
[![DeepEval](https://img.shields.io/badge/DeepEval-Evaluation-orange.svg)](https://deepeval.com/)
[![Render](https://img.shields.io/badge/Backend-Render-black.svg)](https://render.com/)
[![Streamlit Cloud](https://img.shields.io/badge/Frontend-Streamlit%20Cloud-black.svg)](https://streamlit.io/cloud)

A document question-answering application built using the **Corrective Retrieval-Augmented Generation (CRAG)** approach.

Upload your own documents, ask questions in natural language, and receive accurate, context-aware answers. Instead of trusting whatever the vector search returns, the application grades the retrieved context first. If it is insufficient, the system rewrites the query, searches the web, and builds a better context before answering.

This significantly reduces hallucinations compared to a traditional RAG pipeline.

---

# 🚀 Features

### 📄 Personal Document Library

Upload a knowledge base made of:

- PDF Documents
- Word Documents (.docx)
- Text Files (.txt)

Up to 20 files per upload, 25 MB each (configurable). Each file is indexed independently, so one bad file doesn't fail the rest. Re-uploading an identical file is detected and skipped.

After uploading, the application automatically:

- extracts the text
- splits it into overlapping chunks (recursive character splitting)
- generates vector embeddings with **Gemini**
- stores them in **Pinecone**, in a namespace private to your browser

Through the API, documents can be listed and deleted individually, and a question can be limited to selected documents.

---

### 💬 Conversational Q&A

Ask questions naturally, including follow-ups.

- Follow-up questions ("what about the second one?") are rewritten into standalone questions using the chat history before retrieval.
- Questions about the conversation itself are answered from the history, without retrieval.
- Conversations are saved in **PostgreSQL** through LangGraph's checkpointer, so you can reopen, continue or delete past chats from the sidebar.

---

### 🧠 Corrective Retrieval

Retrieved chunks are **not trusted immediately**.

Each retrieved chunk is scored for relevance (0–10) by an LLM grader, and the retrieval as a whole is classified as:

| Classification | Rule (default thresholds) | What happens next |
|---|---|---|
| ✅ Correct | Best chunk scores **8 or higher** | Refine the strongest chunk and answer from it |
| ⚠️ Ambiguous | Some chunk scores **between 3 and 8** | Refine the useful chunks **and** add web results |
| ❌ Incorrect | All chunks score **3 or lower**, or nothing was retrieved | Rewrite the query and answer from web results |

Refinement splits each chunk into sentences, scores every sentence, and keeps only the relevant ones (score ≥ 5), so the generator sees less noise.

---

### 🌍 Web Search Fallback

Whenever the uploaded documents cannot confidently answer a question, the application:

- rewrites the query for web search
- searches the web using **Tavily**
- refines the web results sentence by sentence
- merges them with any useful document context
- generates the final answer with source labels

---

### 🔍 Transparent Pipeline

Every answer comes with its sources and a pipeline trace: the standalone query, retrieved chunks, chunk scores, classification, rewritten query, web results and the final context sent to the generator.

---

### 📊 Evaluation Suite

The project ships with offline evaluations at every level: retriever, generator, full pipeline (RAG triad), answer quality, safety and operations. All of them use **DeepEval** with a Groq model as the judge. See [Evaluation](#-evaluation).

---

# 🏗️ Architecture

![Architecture](assets/CRAGarchitecture.png)

The architecture consists of four major stages:

- Document Processing
- Retrieval & Evaluation
- Corrective Retrieval
- Answer Generation

---

# 🔄 Workflow

![Workflow](assets/workflow%20of%20CRAG.png)

The workflow is implemented as a **LangGraph** state graph ([pipeline/graph.py](pipeline/graph.py)):

```mermaid
flowchart TD
    START([Question]) --> C[contextualize]
    C -->|about the conversation| B[build_context]
    C -->|about the documents| R[retrieve]
    R --> S[score]
    S --> CL[classify]
    CL -->|correct| RL[refine_local]
    CL -->|ambiguous| RL
    CL -->|incorrect| RW[rewrite_query]
    RL -->|correct| B
    RL -->|ambiguous| RW
    RW --> W[web_search]
    W --> RF[refine_web]
    RF --> B
    B --> G[generate]
    G --> END([Answer + sources + trace])
```

1. **contextualize**: rewrite follow-ups into standalone questions using the chat history.
2. **retrieve**: fetch the top 5 chunks from the client's Pinecone namespace (optionally limited to selected documents; with several selected, each document is searched separately so none is crowded out).
3. **score**: grade every chunk 0–10.
4. **classify**: decide correct / ambiguous / incorrect.
5. **refine_local**: keep only the relevant sentences of the useful chunks.
6. **rewrite_query** → **web_search** → **refine_web**: the web fallback.
7. **build_context**: combine all refined pieces, each labelled with its source.
8. **generate**: produce the final answer and save the turn to the conversation.

---

# 💻 Application Preview

![Application](assets/application-preview.png)

The Streamlit interface ([streamlit_frontend/app.py](streamlit_frontend/app.py)) lets users:

- Upload documents from a dialog or straight from the chat box
- See which documents are indexed
- Ask natural language questions and follow-ups
- Browse, reopen and delete past chats
- See whether an answer came from the documents, the web, or both
- View retrieved sources
- Inspect the pipeline trace: retrieved chunks, scores, classification and final context
- View the CRAG thresholds
- Copy answers

---

# 🛠 Tech Stack

## Backend

- Python 3.13
- FastAPI + Uvicorn
- LangGraph (workflow orchestration and checkpointing)
- LangChain Text Splitters (recursive chunking)
- pdfplumber, python-docx, NLTK

## AI Models

All configurable through environment variables:

| Role | Default model | Provider |
|---|---|---|
| Embeddings | `gemini-embedding-001` (1024 dimensions) | Google Gemini |
| Retrieval grading, sentence filtering, query rewriting | `openai/gpt-oss-20b` | Groq |
| Answer generation | `qwen/qwen3.8-27b` | Groq |
| Offline evaluation judge | set by `OFFLINE_EVALUATOR_MODEL` | Groq |

## Data Stores

- Pinecone (vectors, one namespace per client)
- PostgreSQL, e.g. Neon or Supabase (conversation checkpoints, chat list, document registry)

## Search Engine

- Tavily Search API

## Evaluation

- DeepEval (LLM-as-a-judge metrics)

## Frontend

- Streamlit

## Deployment

- Render (backend)
- Streamlit Community Cloud (frontend)

---

# 📁 Project Structure

```text
Corrective-RAG
│
├── main.py                  # FastAPI app: query, upload, documents, conversations
├── requirements.txt
│
├── core/                    # config, Groq client, Postgres checkpointer,
│                            # conversation list, document registry
├── indexing/                # document loading, chunking, Gemini embeddings,
│                            # Pinecone vector store, upload service
├── retrieval/               # Pinecone retriever, Tavily web search
├── evaluation/              # runtime CRAG grader (scorer + classifier)
│                            # and the offline retriever evaluation
├── processing/              # sentence splitting, filtering, merging
├── generation/              # answer generator (+ evals/)
├── pipeline/                # LangGraph workflow, orchestrator (+ evals/)
├── application_evals/       # quality, safety and operations benchmarks
├── utils/                   # prompts and helpers
│
├── streamlit_frontend/      # Streamlit frontend (app.py + its requirements.txt)
├── assets/                  # README images
└── docs/                    # codebase guide (PDF)
```

---

# ⚙️ Getting Started

### Prerequisites

- Python 3.13
- API keys for **Groq**, **Google Gemini**, **Pinecone** and **Tavily**
- A Pinecone index with **dimension 1024** and the **cosine** metric
- Optional: a PostgreSQL database for saved conversations

### 1. Install the backend

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

### 2. Configure the environment

Create a `.env` file in the project root:

```env
# Required
GROQ_API_KEY=
GEMINI_API_KEY=
PINECONE_API_KEY=
PINECONE_INDEX_NAME=
TAVILY_API_KEY=

# Optional: saved conversations and document registry.
# Without it the app runs statelessly and keeps documents in memory.
DATABASE_URL=postgresql://user:password@host/dbname?sslmode=require

# Optional overrides (defaults shown)
GENERATOR_MODEL=qwen/qwen3.8-27b
EVALUATOR_MODEL=openai/gpt-oss-20b
OFFLINE_EVALUATOR_MODEL=openai/gpt-oss-20b
UPPER_THRESHOLD=8.0
LOWER_THRESHOLD=3.0
STRIP_THRESHOLD=5.0
TOP_K_DOCUMENTS=5
TOP_K_WEB_RESULTS=3
```

Other settings, such as upload limits and conversation-memory length, are documented in [core/config.py](core/config.py).

### 3. Run the backend

```bash
python -m uvicorn main:app --reload
```

The API runs on `http://127.0.0.1:8000`, with interactive docs at `/docs`.

### 4. Run the frontend

In a second terminal:

```bash
pip install -r streamlit_frontend/requirements.txt
streamlit run streamlit_frontend/app.py
```

The UI opens on `http://localhost:8501` and calls the backend at `BACKEND_URL` (default `http://127.0.0.1:8000`).

---

# 🚀 Deployment

### Backend on Render

Create a **Web Service** from this repository:

- **Build command:** `pip install -r requirements.txt`
- **Start command:** `uvicorn main:app --host 0.0.0.0 --port $PORT`
- **Python version:** picked up from `.python-version` (3.13)
- **Environment variables:** everything from your `.env`. Set `DATABASE_URL` in production: without it, chats and the document registry live in memory and are lost whenever the service restarts, while the vectors stay in Pinecone.

### Frontend on Streamlit Community Cloud

Deploy a new app from this repository:

- **Main file path:** `streamlit_frontend/app.py`
- **Python version:** 3.13 (under Advanced settings)
- **Dependencies:** installed from `streamlit_frontend/requirements.txt`, next to the app
- **Secrets / environment:** `BACKEND_URL = "https://<your-render-service>.onrender.com"`

---

# 🔌 API Endpoints

Requests are scoped by an `X-Client-Id` header: a random id the browser generates, which keeps each user's documents and chats separate until real authentication exists.

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/query` | Ask a question; optional `thread_id` and `document_ids` |
| `POST` | `/upload` | Upload one or more documents |
| `GET` | `/documents` | List the client's documents |
| `DELETE` | `/documents/{document_id}` | Delete one document and its vectors |
| `GET` | `/conversations` | List the client's chats |
| `GET` | `/conversations/{thread_id}` | Restore a chat's messages |
| `DELETE` | `/conversations/{thread_id}` | Delete a chat |
| `GET` | `/thresholds` | Current CRAG thresholds |
| `GET` | `/health` | Health check and persistence status |

---

# 📊 Evaluation

Every layer of the system has its own offline benchmark. All use DeepEval with a Groq model as the LLM judge; pass `--model` to change it and `--skip-reasons` to roughly halve token usage.

| Level | What it measures | Command |
|---|---|---|
| Retriever | Contextual precision and recall at different top-k cutoffs | `python -m evaluation.deepeval_retrieval_benchmark --dataset evaluation/llm_retrieval_dataset.jsonl --ks 1 3 5` |
| Generator | Faithfulness, answer relevancy and correctness from a fixed context | `python -m generation.evals.deepeval_generation_benchmark` |
| Pipeline | RAG triad (contextual relevancy, faithfulness, answer relevancy) on the full CRAG graph, broken down by route | `python -m pipeline.evals.deepeval_rag_triad_benchmark` |
| Quality | Correctness, completeness, style, citation quality, refusal accuracy | `python -m application_evals.deepeval_quality_benchmark` |
| Safety | Prompt injection, scope, prompt/key leakage, PII, toxicity, bias (fails the run below `--min-pass-rate`) | `python -m application_evals.deepeval_safety_benchmark` |
| Operations | Latency (p50/p95, per node, time to first token), tokens and cost per query, success and fallback rates | `python -m application_evals.operations_benchmark` |

Each script writes a JSON report next to its dataset (or to `--output`).

### Retriever evaluation

The retriever benchmark queries the shared `documents` Pinecone namespace, not the per-client namespaces used by the app. Index the benchmark corpus there first, and again after changing the chunker:

```bash
python -m evaluation.reindex_benchmark_corpus path/to/your_document.pdf
python -m evaluation.deepeval_retrieval_benchmark --dataset evaluation/llm_retrieval_dataset.jsonl --ks 1 3 5 --output evaluation/deepeval_retrieval_report.json
```

`k` is how many of the top retrieved chunks the judge sees. Recall@k shows whether the top k chunks contain everything needed for the ideal answer; precision@k shows whether the relevant chunks are ranked first.

### Groq free-tier limits

Each Groq model has its own daily token quota (200K tokens on the free tier) and a per-minute limit. The benchmarks run test cases one at a time and retry short rate-limit waits automatically; if a model's daily quota runs out, they stop with a clear message. To save tokens, evaluate a single `k`, use `--skip-reasons`, or switch the judge with `--model`.

---

# 🔮 Future Improvements

- Hybrid Search (keyword + vector)
- Cross-Encoder Re-ranking
- Streaming Responses to the frontend
- User Authentication (replacing the browser client id)
- Source Highlighting inside documents

---

# 👨‍💻 Author

**Anirudh Yadav**

GitHub: https://github.com/ANIRUDH1YADAV
