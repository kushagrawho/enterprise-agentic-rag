from types import SimpleNamespace

from app.gateway.client import extract_cache_status
from app.services.retrieval.qdrant_service import hybrid_rrf_rerank
from app.services.retrieval import ranking_service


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
