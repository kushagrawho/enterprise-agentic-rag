import logfire
from app.config import settings


# Production gateway config (used when PORTKEY_API_KEY is configured):
#   - Fallback: primary @rag/llama-3.3-70b-versatile -> @brag/llama-3.1-8b-instant on failure
#   - Cache: simple mode (semantic mode requires Portkey Enterprise)
#   - Retry: 2 attempts on rate limit / server error before triggering the fallback target
GATEWAY_CONFIG = {
    "strategy": {"mode": "fallback"},
    "cache": {"mode": "simple"},
    "retry": {
        "attempts": 2,
        "on_status_codes": [429, 503],
    },
    "targets": [
        {"override_params": {"model": f"@{settings.GROQ_SLUG}/llama-3.3-70b-versatile"}},
        {"override_params": {"model": f"@{settings.GROQ_SLUG_2}/llama-3.1-8b-instant"}},
    ],
}

_llm_client = None


def resolve_llm_backend() -> str:
    """
    Determine the active LLM backend:
      - 'portkey' if explicitly requested or PORTKEY_API_KEY is set
      - 'groq'    if explicitly requested or GROQ_API_KEY is set (direct, no Portkey needed)
      - 'ollama'  otherwise (100% local, zero API keys / zero card required)
    """
    provider = (settings.LLM_PROVIDER or "auto").strip().lower()
    if provider in ("portkey", "groq", "ollama"):
        return provider

    if settings.PORTKEY_API_KEY:
        return "portkey"
    if settings.GROQ_API_KEY:
        return "groq"
    return "ollama"


class _DefaultModelCompletionsAdapter:
    """Injects a default `model` when calling direct OpenAI-compatible endpoints (Groq/Ollama)."""

    def __init__(self, completions, default_model: str):
        self._completions = completions
        self._default_model = default_model

    def create(self, *args, **kwargs):
        kwargs.setdefault("model", self._default_model)
        return self._completions.create(*args, **kwargs)


class _OpenAICompatAdapter:
    """Presents the same `.chat.completions.create(...)` interface as the Portkey client."""

    def __init__(self, client, default_model: str):
        self._client = client
        self.chat = type(
            "_ChatNamespace",
            (),
            {"completions": _DefaultModelCompletionsAdapter(client.chat.completions, default_model)},
        )()


def get_portkey_client():
    """
    Lazily initialize and return the inference client.
    - Production (PORTKEY_API_KEY set): Portkey gateway with fallback/retry/cache.
    - Direct Groq (GROQ_API_KEY set):   OpenAI-compatible Groq client.
    - Offline Local (no keys set):      OpenAI-compatible Ollama client.
    """
    global _llm_client
    if _llm_client is not None:
        return _llm_client

    backend = resolve_llm_backend()

    if backend == "portkey":
        from portkey_ai import Portkey

        logfire.info("Using Portkey LLM Gateway (production mode).")
        _llm_client = Portkey(api_key=settings.PORTKEY_API_KEY, config=GATEWAY_CONFIG)
        return _llm_client

    from openai import OpenAI

    if backend == "groq":
        logfire.info(f"Using direct Groq client ({settings.GROQ_MODEL}).")
        raw = OpenAI(api_key=settings.GROQ_API_KEY, base_url=settings.GROQ_BASE_URL)
        _llm_client = _OpenAICompatAdapter(raw, settings.GROQ_MODEL)
        return _llm_client

    logfire.info(f"Using local Ollama client ({settings.OLLAMA_MODEL} @ {settings.OLLAMA_BASE_URL}).")
    raw = OpenAI(api_key="ollama", base_url=settings.OLLAMA_BASE_URL)
    _llm_client = _OpenAICompatAdapter(raw, settings.OLLAMA_MODEL)
    return _llm_client


class _LazyPortkeyProxy:
    """Backward-compatible proxy so `portkey_client.chat...` stays lazy at import time."""

    def __getattr__(self, item):
        return getattr(get_portkey_client(), item)


portkey_client = _LazyPortkeyProxy()


def get_langchain_llm(feature: str = "rag"):
    """
    Returns an OpenAI-compatible LangChain ChatOpenAI configured for the active backend:
      - Portkey Gateway (production)
      - Direct Groq API (1-key mode)
      - Local Ollama (zero-key local mode)
    """
    from langchain_openai import ChatOpenAI

    backend = resolve_llm_backend()

    if backend == "portkey":
        from portkey_ai import PORTKEY_GATEWAY_URL, createHeaders

        return ChatOpenAI(
            api_key=settings.PORTKEY_API_KEY,
            base_url=PORTKEY_GATEWAY_URL,
            model=f"@{settings.GROQ_SLUG}/llama-3.3-70b-versatile",
            temperature=0,
            default_headers=createHeaders(
                api_key=settings.PORTKEY_API_KEY,
                config=GATEWAY_CONFIG,
                metadata={
                    "feature": feature,
                    "_user": "rag-system",
                    "environment": "production",
                },
            ),
        )

    if backend == "groq":
        return ChatOpenAI(
            api_key=settings.GROQ_API_KEY,
            base_url=settings.GROQ_BASE_URL,
            model=settings.GROQ_MODEL,
            temperature=0,
        )

    return ChatOpenAI(
        api_key="ollama",
        base_url=settings.OLLAMA_BASE_URL,
        model=settings.OLLAMA_MODEL,
        temperature=0,
    )


def extract_cache_status(response) -> str:
    """
    Pull x-portkey-cache-status from the Portkey native client response headers.
    Tries multiple attribute paths defensively — returns 'MISS' if not found.
    """
    for attr in ("_raw_response", "_response", "_http_response"):
        raw = getattr(response, attr, None)
        if raw is not None:
            headers = getattr(raw, "headers", None) or {}
            for k, v in headers.items():
                if k.lower() == "x-portkey-cache-status" and v:
                    return str(v).upper()
    return "MISS"
