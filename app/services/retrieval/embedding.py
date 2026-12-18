import time
import logfire
from app.config import settings

BATCH_SIZE = 50
_GEMINI_DIM = 3072
_FALLBACK_DIM = 768  # all-mpnet-base-v2

_active_model = None
_model_type: str | None = None  # "gemini" | "ollama" | "fallback"
_active_dim: int | None = None


def _probe_gemini():
    """Try one embed call to verify Gemini is reachable. Returns model or None."""
    if not settings.GEMINI_API_KEY:
        return None
    try:
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        model = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-2-preview",
            google_api_key=settings.GEMINI_API_KEY,
        )
        model.embed_query("probe")
        logfire.info("Gemini embeddings ready (gemini-embedding-2-preview, 3072-dim).")
        return model
    except Exception as e:
        logfire.warning(f"Gemini probe failed: {e}. Trying local fallbacks.")
        return None


def _probe_ollama():
    """Try Ollama's OpenAI-compatible /v1/embeddings endpoint (zero PyTorch required)."""
    try:
        from openai import OpenAI

        client = OpenAI(api_key="ollama", base_url=settings.OLLAMA_BASE_URL)
        resp = client.embeddings.create(model=settings.OLLAMA_EMBED_MODEL, input="probe")
        dim = len(resp.data[0].embedding)
        logfire.info(f"Ollama embeddings ready ({settings.OLLAMA_EMBED_MODEL}, {dim}-dim).")
        return client, dim
    except Exception as e:
        logfire.warning(f"Ollama embeddings unavailable ({e}). Trying sentence-transformers fallback.")
        return None, None


def _load_fallback():
    from sentence_transformers import SentenceTransformer

    logfire.info("Loading sentence-transformers fallback (all-mpnet-base-v2, 768-dim).")
    return SentenceTransformer("all-mpnet-base-v2")


def _init():
    """Initialise embedding model once per process. Called lazily on first use."""
    global _active_model, _model_type, _active_dim
    if _active_model is not None:
        return

    gemini = _probe_gemini()
    if gemini:
        _active_model = gemini
        _model_type = "gemini"
        _active_dim = _GEMINI_DIM
        return

    ollama_client, ollama_dim = _probe_ollama()
    if ollama_client is not None:
        _active_model = ollama_client
        _model_type = "ollama"
        _active_dim = ollama_dim
        return

    _active_model = _load_fallback()
    _model_type = "fallback"
    _active_dim = _FALLBACK_DIM


def get_embedding_dim() -> int:
    """Return the vector dimension for the active model."""
    _init()
    return int(_active_dim or _FALLBACK_DIM)


def _embed_batch(batch: list[str]) -> list[list[float]]:
    if _model_type == "gemini":
        for attempt in range(4):
            try:
                return _active_model.embed_documents(batch)
            except Exception as e:
                err = str(e).lower()
                is_rate_limit = any(x in err for x in ("429", "rate", "quota", "resource_exhausted"))
                if is_rate_limit and attempt < 3:
                    wait = 2**attempt
                    logfire.warning(f"Gemini rate limit hit — retrying in {wait}s (attempt {attempt + 1}/4).")
                    time.sleep(wait)
                else:
                    logfire.error(f"Gemini embedding failed: {e}")
                    raise
        raise RuntimeError("Gemini rate limit persisted after 4 attempts.")

    if _model_type == "ollama":
        resp = _active_model.embeddings.create(model=settings.OLLAMA_EMBED_MODEL, input=batch)
        return [item.embedding for item in resp.data]

    return _active_model.encode(batch, show_progress_bar=False).tolist()


def embed_query(query: str) -> list[float]:
    _init()
    if _model_type == "gemini":
        return _active_model.embed_query(query)
    if _model_type == "ollama":
        resp = _active_model.embeddings.create(model=settings.OLLAMA_EMBED_MODEL, input=query)
        return resp.data[0].embedding
    return _active_model.encode([query])[0].tolist()


def embed_texts(texts: list[str]) -> list[list[float]]:
    _init()
    all_embeddings: list[list[float]] = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        with logfire.span("Embed batch", model=_model_type, start=i, size=len(batch)):
            all_embeddings.extend(_embed_batch(batch))
    return all_embeddings
