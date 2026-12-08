import os
from dotenv import load_dotenv

load_dotenv()

# API Keys
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Thresholds
UPPER_THRESHOLD = float(os.getenv("UPPER_THRESHOLD", 8.0))
LOWER_THRESHOLD = float(os.getenv("LOWER_THRESHOLD", 3.0))
STRIP_THRESHOLD = float(os.getenv("STRIP_THRESHOLD", 5.0))

# Retrieval
TOP_K_DOCUMENTS = int(os.getenv("TOP_K_DOCUMENTS", 5))
TOP_K_WEB_RESULTS = int(os.getenv("TOP_K_WEB_RESULTS", 3))

# Models
GENERATOR_MODEL = os.getenv("GENERATOR_MODEL", "qwen/qwen3.8-27b")
EVALUATOR_MODEL = os.getenv("EVALUATOR_MODEL", "openai/gpt-oss-20b")
OFFLINE_EVALUATOR_MODEL = os.getenv(
	"OFFLINE_EVALUATOR_MODEL",
	"openai/gpt-oss-20b"
)

# Embedding
EMBEDDING_MODEL = os.getenv(
	"EMBEDDING_MODEL",
	"gemini-embedding-001"
)
EMBEDDING_DIMENSION = int(os.getenv("EMBEDDING_DIMENSION", 1024))
CHROMA_PERSIST_DIR = "chroma_data"


PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")

# Conversation persistence (LangGraph Postgres checkpointer)
# e.g. postgresql://user:password@host/dbname?sslmode=require (Neon/Supabase)
DATABASE_URL = os.getenv("DATABASE_URL")
DATABASE_POOL_MAX_SIZE = int(os.getenv("DATABASE_POOL_MAX_SIZE", 10))

# Conversation memory: how many previous turns the contextualizer and the
# answer prompt see, and how much of each earlier answer is kept.
HISTORY_MAX_TURNS = int(os.getenv("HISTORY_MAX_TURNS", 10))
HISTORY_ANSWER_MAX_CHARS = int(os.getenv("HISTORY_ANSWER_MAX_CHARS", 600))

# Multi-document support
# Each browser/client gets its own Pinecone namespace ("client-<id>").
# Calls with no client (offline evals, scripts) use this shared namespace.
PINECONE_DEFAULT_NAMESPACE = os.getenv("PINECONE_DEFAULT_NAMESPACE", "documents")
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", 25))
MAX_FILES_PER_UPLOAD = int(os.getenv("MAX_FILES_PER_UPLOAD", 20))
# Gemini embeds at most this many chunks per request.
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", 100))
# With up to this many selected documents, each is searched separately so
# every one is represented (helps comparison questions).
MAX_PER_DOCUMENT_SEARCH = int(os.getenv("MAX_PER_DOCUMENT_SEARCH", 8))
