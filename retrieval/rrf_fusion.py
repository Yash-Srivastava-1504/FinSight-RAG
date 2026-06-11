"""
FinSight RAG — Reciprocal Rank Fusion (RRF)
Merges dense and sparse retrieval results.
Configurable alpha parameter for dense/sparse weighting.
"""
from typing import Optional

from loguru import logger


def reciprocal_rank_fusion(
    dense_results: list[dict],
    sparse_results: list[dict],
    alpha: float = 0.7,
    k: int = 60,
    top_k: int = 20,
) -> list[dict]:
    """
    Merge dense (vector) and sparse (BM25) results using Reciprocal Rank Fusion.
    
    RRF formula: score(d) = alpha * (1/(k + rank_dense)) + (1-alpha) * (1/(k + rank_sparse))
    
    Args:
        dense_results: Results from dense (ChromaDB) retrieval, ranked by relevance
        sparse_results: Results from BM25 retrieval, ranked by score
        alpha: Weight for dense results (default 0.7). (1-alpha) for sparse.
        k: RRF constant (default 60, literature-proven)
        top_k: Number of results to return
    
    Returns:
        Merged list sorted by RRF score
    """
    # Map chunk_id → chunk data and RRF scores
    scores: dict[str, float] = {}
    chunks_map: dict[str, dict] = {}

    # Dense results (higher alpha weight)
    for rank, result in enumerate(dense_results):
        chunk_id = result["chunk_id"]
        rrf_score = alpha * (1.0 / (k + rank + 1))
        scores[chunk_id] = scores.get(chunk_id, 0.0) + rrf_score
        if chunk_id not in chunks_map:
            chunks_map[chunk_id] = result

    # Sparse results ((1-alpha) weight)
    for rank, result in enumerate(sparse_results):
        chunk_id = result["chunk_id"]
        rrf_score = (1.0 - alpha) * (1.0 / (k + rank + 1))
        scores[chunk_id] = scores.get(chunk_id, 0.0) + rrf_score
        if chunk_id not in chunks_map:
            chunks_map[chunk_id] = result

    # Sort by RRF score descending
    sorted_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)

    results = []
    for chunk_id in sorted_ids[:top_k]:
        chunk = {**chunks_map[chunk_id]}
        chunk["rrf_score"] = scores[chunk_id]
        chunk["relevance_score"] = scores[chunk_id]  # Use RRF as relevance
        results.append(chunk)

    logger.debug(
        f"RRF fusion: {len(dense_results)} dense + {len(sparse_results)} sparse → {len(results)} merged"
    )
    return results
