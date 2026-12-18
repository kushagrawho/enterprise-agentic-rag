import os
import re
import time
from collections import Counter
import logfire

# Lazy initialization - Ranker is loaded on first use to ensure logfire.configure() has run
_ranker = None


def _get_ranker():
    """
    Initializes the FlashRank engine lazily.
    FlashRank uses a local ONNX model (ms-marco-MiniLM-L-6-v2) for fast reranking.
    """
    global _ranker
    if _ranker is None:
        from flashrank import Ranker

        logfire.info("🧠 Initializing FlashRank Model locally...")
        try:
            # Use /tmp cache directory to avoid permission issues in Cloud Run / containers
            _ranker = Ranker(cache_dir="/tmp/flashrank")
        except Exception:
            _ranker = Ranker()
    return _ranker


def _lexical_rerank(query: str, documents: list[str], top_n: int) -> list[str]:
    """Pure-Python lexical+position reranker used when ONNX/FlashRank is disabled or unavailable."""
    q_terms = set(re.findall(r"[a-z0-9][a-z0-9_\-\.]*", query.lower()))
    if not q_terms:
        return documents[:top_n]

    scored = []
    for idx, doc in enumerate(documents):
        tokens = Counter(re.findall(r"[a-z0-9][a-z0-9_\-\.]*", doc.lower()))
        overlap = sum(1 for t in q_terms if tokens[t] > 0) / len(q_terms)
        # Blend lexical overlap with incoming RRF/vector rank prior
        prior = 1.0 / (idx + 1)
        scored.append((0.7 * overlap + 0.3 * prior, doc))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [doc for _, doc in scored[:top_n]]


def rerank_documents(query: str, documents: list[str], top_n: int = 5) -> list[str]:
    """
    Refines retrieval results by re-scoring documents against the query semantically
    using a quantized ONNX cross-encoder (FlashRank), with a pure-Python lexical
    fallback selectable via RERANKER_BACKEND=lexical.
    """
    if not documents:
        return []

    backend = os.getenv("RERANKER_BACKEND", "flashrank").strip().lower()
    if backend == "lexical":
        logfire.info(f"⚖️ [Reranker] Using lexical reranker on {len(documents)} docs.")
        return _lexical_rerank(query, documents, top_n=top_n)

    start_time = time.time()
    logfire.info(f"📡 [Reranker] Sending {len(documents)} docs to FlashRank Cross-Encoder...")

    try:
        from flashrank import RerankRequest

        ranker = _get_ranker()
        passages = [{"id": i, "text": doc} for i, doc in enumerate(documents)]

        request = RerankRequest(query=query, passages=passages)
        results = ranker.rerank(request)

        reranked_docs = [res["text"] for res in results[:top_n]]

        duration = time.time() - start_time
        top_score = results[0]["score"] if results else "N/A"
        logfire.info(f"✅ [Reranker] Done in {duration:.2f}s. Top semantic score: {top_score}")

        return reranked_docs

    except Exception as e:
        logfire.error(f"❌ [Reranker] Semantic Reranking Failed: {e}")
        # Fallback to the original order so the user still gets an answer
        return documents[:top_n]
