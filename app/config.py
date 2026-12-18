import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class Settings:
    # --- GEMINI EMBEDDINGS (optional; falls back to local all-mpnet-base-v2) ---
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

    # --- VECTOR DB (QDRANT: cloud URL or embedded local disk path) ---
    QDRANT_URL = os.getenv("QDRANT_CLUSTER_ENDPOINT")
    QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
    QDRANT_LOCAL_PATH = os.getenv("QDRANT_LOCAL_PATH", "./qdrant_local")
    QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "enterprise_rag")

    # --- REASONING ENGINE (GROQ / OLLAMA / PORTKEY) ---
    LLM_PROVIDER = os.getenv("LLM_PROVIDER", "auto").lower()  # auto | portkey | groq | ollama
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    GROQ_BASE_URL = "https://api.groq.com/openai/v1"
    GROQ_FALLBACK_API_KEY = os.getenv("GROQ_FALLBACK_API_KEY")

    # --- LOCAL OLLAMA (100% offline, zero accounts/keys) ---
    OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
    OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
    OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "all-minilm")

    # --- LLM GATEWAY (PORTKEY — optional in local dev) ---
    PORTKEY_API_KEY = os.getenv("PORTKEY_API_KEY")
    GROQ_SLUG = "rag"      # primary: @rag/llama-3.3-70b-versatile
    GROQ_SLUG_2 = "brag"   # fallback: @brag/llama-3.1-8b-instant

    # --- OBSERVABILITY ---
    LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING", "true")
    LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")
    LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "rag_scale_test")
    LANGSMITH_ENDPOINT = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")


# Apply LangChain environment variables only when a LangSmith API key is configured
_langsmith_key = os.getenv("LANGSMITH_API_KEY", "").strip()
_tracing_requested = os.getenv("LANGSMITH_TRACING", "true").lower() == "true"
os.environ["LANGCHAIN_TRACING_V2"] = "true" if (_langsmith_key and _tracing_requested) else "false"
os.environ["LANGCHAIN_API_KEY"] = _langsmith_key
os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGSMITH_PROJECT", "rag_scale_test")
os.environ["LANGCHAIN_ENDPOINT"] = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")

settings = Settings()
