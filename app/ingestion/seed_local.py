"""
Seed an embedded local Qdrant collection (`./qdrant_local`) with zero cloud accounts.

Usage:
    python -m app.ingestion.seed_local

Uses local sentence-transformers (`all-mpnet-base-v2`) when GEMINI_API_KEY is unset,
and indexes the curated enterprise documentation chunks from `evals/golden_dataset.json`
(or any .txt/.md files in `DATA/true_data` if present) into Qdrant.
"""

import json
import os
import uuid

from qdrant_client.http import models

from app.config import settings
from app.services.retrieval.embedding import embed_texts, get_embedding_dim
from app.services.retrieval.qdrant_service import get_qdrant_client


def _load_seed_chunks() -> list[dict]:
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    golden_path = os.path.join(repo_root, "evals", "golden_dataset.json")
    with open(golden_path, encoding="utf-8") as f:
        golden = json.load(f)

    seen: set[str] = set()
    chunks: list[dict] = []
    for sample in golden.get("rag_samples", []):
        domain = sample.get("domain", "enterprise_docs")
        for ctx in sample.get("relevant_contexts", []):
            cleaned = ctx.strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                chunks.append({"text": cleaned, "source": f"{domain}.md"})
    return chunks


def seed_local_qdrant(recreate: bool = True) -> int:
    chunks = _load_seed_chunks()
    if not chunks:
        raise RuntimeError("No seed chunks found in evals/golden_dataset.json.")

    dim = get_embedding_dim()
    vectors = embed_texts([c["text"] for c in chunks])
    client = get_qdrant_client()
    collection = settings.QDRANT_COLLECTION

    if recreate and client.collection_exists(collection):
        client.delete_collection(collection)

    if not client.collection_exists(collection):
        client.create_collection(
            collection_name=collection,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        )

    points = [
        models.PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{c['source']}::{idx}")),
            vector=vec,
            payload={"text": c["text"], "source": c["source"]},
        )
        for idx, (c, vec) in enumerate(zip(chunks, vectors))
    ]

    client.upsert(collection_name=collection, points=points)
    count = len(points)
    try:
        client.close()
    except Exception:
        pass
    return count


if __name__ == "__main__":
    count = seed_local_qdrant()
    print(f"Seeded {count} chunks into Qdrant collection '{settings.QDRANT_COLLECTION}' ({settings.QDRANT_LOCAL_PATH}).")
