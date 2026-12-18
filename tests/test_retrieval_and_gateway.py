import sys
from types import SimpleNamespace

from app.config import settings
from app.gateway import client as gateway_client
from app.gateway.client import extract_cache_status, resolve_llm_backend
from app.services.retrieval import qdrant_service, ranking_service
from app.services.retrieval.qdrant_service import hybrid_rrf_rerank


def test_hybrid_rrf_boosts_exact_technical_match():
    candidates = [
        {"content": "Kubernetes cluster administration general concepts overview.", "score": 0.89},
        {"content": "Container scheduling and resource management notes.", "score": 0.87},
        {
            "content": "Run kubectl apply -f redis-pod.yaml and rpush job2 to enqueue tasks.",
            "score": 0.85,
        },
    ]

    reranked = hybrid_rrf_rerank("kubectl apply redis-pod.yaml rpush job2", candidates)
    assert "redis-pod.yaml" in reranked[0]["content"]
    assert "rrf_score" in reranked[0]


def test_rerank_documents_falls_back_cleanly_on_error(monkeypatch):
    def _broken_ranker():
        raise RuntimeError("ONNX runtime unavailable")

    monkeypatch.setattr(ranking_service, "_get_ranker", _broken_ranker)
    docs = ["doc1", "doc2", "doc3", "doc4"]
    result = ranking_service.rerank_documents("test query", docs, top_n=2)
    assert result == ["doc1", "doc2"]


def test_extract_cache_status_handles_hit_miss_and_case():
    hit_resp = SimpleNamespace(
        _raw_response=SimpleNamespace(headers={"X-Portkey-Cache-Status": "hit"})
    )
    miss_resp = SimpleNamespace(_http_response=SimpleNamespace(headers={}))

    assert extract_cache_status(hit_resp) == "HIT"
    assert extract_cache_status(miss_resp) == "MISS"
    assert extract_cache_status(SimpleNamespace()) == "MISS"


def test_resolve_llm_backend_priority(monkeypatch):
    monkeypatch.setattr(settings, "LLM_PROVIDER", "auto")
    monkeypatch.setattr(settings, "PORTKEY_API_KEY", "pk-test")
    monkeypatch.setattr(settings, "GROQ_API_KEY", "gsk-test")
    assert resolve_llm_backend() == "portkey"

    monkeypatch.setattr(settings, "PORTKEY_API_KEY", "")
    assert resolve_llm_backend() == "groq"

    monkeypatch.setattr(settings, "GROQ_API_KEY", "")
    assert resolve_llm_backend() == "ollama"

    monkeypatch.setattr(settings, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(settings, "PORTKEY_API_KEY", "pk-test")
    assert resolve_llm_backend() == "ollama"


def test_openai_compat_adapter_injects_default_model():
    captured = {}

    class _FakeCompletions:
        def create(self, *args, **kwargs):
            captured.update(kwargs)
            return "ok"

    fake_raw = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    adapted = gateway_client._OpenAICompatAdapter(fake_raw, default_model="llama3.1:8b")

    assert adapted.chat.completions.create(messages=[{"role": "user", "content": "hi"}], temperature=0.1) == "ok"
    assert captured["model"] == "llama3.1:8b"


def test_qdrant_client_falls_back_to_local_disk_mode(monkeypatch):
    captured = {}

    class _FakeQdrantClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(qdrant_service, "_client", None)
    monkeypatch.setattr(settings, "QDRANT_URL", "")
    monkeypatch.setattr(settings, "QDRANT_LOCAL_PATH", "./tmp_qdrant_test")
    monkeypatch.setitem(sys.modules, "qdrant_client", SimpleNamespace(QdrantClient=_FakeQdrantClient))

    qdrant_service.get_qdrant_client()
    assert captured == {"path": "./tmp_qdrant_test"}
    monkeypatch.setattr(qdrant_service, "_client", None)
