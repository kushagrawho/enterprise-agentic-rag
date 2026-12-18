from typing import Optional
from app.config import settings


# Production gateway config:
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

_portkey_client = None


def get_portkey_client():
    """Lazily initialize and return the singleton Portkey client."""
    global _portkey_client
    if _portkey_client is None:
        from portkey_ai import Portkey

        _portkey_client = Portkey(
            api_key=settings.PORTKEY_API_KEY,
            config=GATEWAY_CONFIG,
        )
    return _portkey_client


class _LazyPortkeyProxy:
    """Backward-compatible proxy so `portkey_client.chat...` stays lazy at import time."""

    def __getattr__(self, item):
        return getattr(get_portkey_client(), item)


portkey_client = _LazyPortkeyProxy()


def get_langchain_llm(feature: str = "rag"):
    """
    Returns a Portkey-backed ChatOpenAI — a drop-in for ChatGroq in LangChain nodes.

    Why ChatOpenAI and not ChatGroq:
      Portkey is a proxy exposing an OpenAI-compatible endpoint at PORTKEY_GATEWAY_URL.
      ChatGroq is hardwired to Groq's API and does not support routing through a proxy.
      ChatOpenAI supports base_url (pointing at Portkey) and default_headers (passing
      Portkey auth + config).
    """
    from portkey_ai import PORTKEY_GATEWAY_URL, createHeaders
    from langchain_openai import ChatOpenAI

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


def extract_cache_status(response) -> str:
    """
    Pull x-portkey-cache-status from the Portkey native client response headers.
    Tries multiple attribute paths defensively — returns 'MISS' if not found.
    """
    for attr in ("_raw_response", "_response", "_http_response"):
        raw = getattr(response, attr, None)
        if raw is not None:
            headers = getattr(raw, "headers", None) or {}
            # Case-insensitive lookup for HTTP headers
            for k, v in headers.items():
                if k.lower() == "x-portkey-cache-status" and v:
                    return str(v).upper()
    return "MISS"
