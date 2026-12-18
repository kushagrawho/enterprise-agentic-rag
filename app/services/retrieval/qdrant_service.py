import re
from collections import Counter
from typing import Optional

import logfire
from app.config import settings

_client = None


def get_qdrant_client():
    """
    Lazily initialize and return the singleton QdrantClient.
    Uses Qdrant Cloud when QDRANT_CLUSTER_ENDPOINT is set; otherwise falls back to
    embedded local disk mode (`QDRANT_LOCAL_PATH`) with zero signup or Docker needed.
    """
    global _client
    if _client is None:
        from qdrant_client import QdrantClient

        if settings.QDRANT_URL:
            logfire.info(f"Connecting to remote Qdrant cluster: {settings.QDRANT_URL}")
            _client = QdrantClient(
                url=settings.QDRANT_URL,
                api_key=settings.QDRANT_API_KEY,
            )
        else:
            logfire.info(f"Using embedded local Qdrant at: {settings.QDRANT_LOCAL_PATH}")
            _client = QdrantClient(path=settings.QDRANT_LOCAL_PATH)
    return _client


def _tokenize(text: str) -> list[str]:
    """Simple alphanumeric tokenizer preserving CLI flags/identifiers (e.g. kubectl, job-wq-2)."""
    return re.findall(r"[a-z0-9][a-z0-9_\-\.]*", text.lower())


def hybrid_rrf_rerank(
    query: str,
    candidates: list[dict],
    k: int = 60,
) -> list[dict]:
    """
    Fuse dense semantic rank with lightweight lexical term-overlap rank via
    Reciprocal Rank Fusion (RRF). Helps exact technical tokens (CLI commands,
    Kubernetes flags, error codes) surface ahead of vague semantic matches
    without requiring a schema migration on existing Qdrant collections.
    """
    if not candidates:
        return []

    query_terms = set(_tokenize(query))
    if not query_terms:
        return candidates

    # Dense order is the incoming Qdrant order
    dense_ranks = {idx: rank for rank, idx in enumerate(range(len(candidates)), start=1)}

    # Lexical score: weighted overlap normalized by query length + term frequency bonus
    lexical_scores = []
    for idx, item in enumerate(candidates):
        tokens = _tokenize(item.get("content", ""))
        counts = Counter(tokens)
        matched_unique = sum(1 for t in query_terms if counts[t] > 0)
        tf_bonus = sum(min(counts[t], 3) for t in query_terms) / max(len(query_terms), 1)
        lex_score = (matched_unique / len(query_terms)) + 0.1 * tf_bonus
        lexical_scores.append((idx, lex_score))

    lexical_matched = sorted(
        [(idx, score) for idx, score in lexical_scores if score > 0],
        key=lambda pair: pair[1],
        reverse=True,
    )
    lexical_ranks = {idx: rank for rank, (idx, _) in enumerate(lexical_matched, start=1)}

    scored = []
    for idx, item in enumerate(candidates):
        dense_term = 1.0 / (k + dense_ranks[idx])
        # Only documents with actual lexical matches contribute to the sparse RRF term
        lexical_term = (1.0 / (k + lexical_ranks[idx])) if idx in lexical_ranks else 0.0
        rrf_score = dense_term + lexical_term
        scored.append({**item, "rrf_score": round(rrf_score, 6)})

    scored.sort(key=lambda item: item["rrf_score"], reverse=True)
    return scored


def search_enterprise_knowledge(
    query: str,
    limit: int = 8,
    source_filter: Optional[str] = None,
    use_hybrid_rrf: bool = True,
) -> list[dict]:
    """
    Performs semantic retrieval against Qdrant with optional metadata filtering
    and Reciprocal Rank Fusion (RRF) lexical-semantic fusion.
    """
    try:
        from app.services.retrieval.embedding import embed_query

        query_vector = embed_query(query)
        client = get_qdrant_client()

        query_filter = None
        if source_filter:
            from qdrant_client.http import models

            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="source",
                        match=models.MatchValue(value=source_filter),
                    )
                ]
            )

        response = client.query_points(
            collection_name=settings.QDRANT_COLLECTION,
            query=query_vector,
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        )

        results = [
            {
                "content": res.payload.get("text", ""),
                "source": res.payload.get("source", "Unknown"),
                "score": res.score,
            }
            for res in response.points
        ]

        if use_hybrid_rrf and results:
            results = hybrid_rrf_rerank(query, results)

        return results
    except Exception as e:
        logfire.error(f"❌ Qdrant Search Failed: {e}")
        return []
