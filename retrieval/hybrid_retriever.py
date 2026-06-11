"""
FinSight RAG — Hybrid Retrieval Orchestrator
Combines Dense → BM25 → RRF → CrossEncoder → Boosting in one pipeline.
Graceful fallback: cross-encoder failure → dense-only results.
"""
import os
from typing import Optional

from loguru import logger

from embeddings.chroma_store import ChromaStore
from embeddings.minilm_embedder import get_embedder
from .bm25_retriever import BM25Retriever
from .cross_encoder import CrossEncoderReranker
from .dense_retriever import DenseRetriever
from .rrf_fusion import reciprocal_rank_fusion
from .scoring import apply_all_boosts


class HybridRetriever:
    """
    Full hybrid retrieval pipeline per PRD:
    1. Dense retrieval (ChromaDB top-20)
    2. Sparse BM25 (top-20)
    3. Reciprocal Rank Fusion (merge)
    4. Cross-encoder re-ranking (top-5)
    5. Financial keyword boosting + recency + section priority
    """

    def __init__(
        self,
        chroma_store: ChromaStore = None,
        bm25_retriever: BM25Retriever = None,
        cross_encoder: CrossEncoderReranker = None,
        embedder=None,
        top_k_retrieval: int = 20,
        top_k_final: int = 5,
        rrf_alpha: float = None,
    ):
        embedder = embedder or get_embedder()
        self.dense = DenseRetriever(chroma_store=chroma_store, embedder=embedder, top_k=top_k_retrieval)
        self.bm25 = bm25_retriever or BM25Retriever(top_k=top_k_retrieval)
        self.cross_encoder = cross_encoder or CrossEncoderReranker(top_k=top_k_final)
        self.rrf_alpha = rrf_alpha or float(os.getenv("RRF_ALPHA", "0.7"))
        self.top_k_final = int(os.getenv("RERANK_TOP_K", str(top_k_final)))

    def retrieve(
        self,
        query: str,
        filing_types: Optional[list[str]] = None,
        tickers: Optional[list[str]] = None,
        years: Optional[list[int]] = None,
        sections: Optional[list[str]] = None,
        skip_rerank: bool = False,
    ) -> list[dict]:
        """
        Execute the full hybrid retrieval pipeline.
        
        Returns top-5 most relevant chunks with full scoring metadata.
        """
        logger.info(f"Hybrid retrieval for: '{query[:80]}...'")

        # Stage 1 — Dense Retrieval
        dense_results = self.dense.retrieve(
            query=query,
            filing_types=filing_types,
            tickers=tickers,
            years=years,
            sections=sections,
        )

        # Stage 2 — Sparse BM25 Retrieval
        sparse_results = self.bm25.retrieve(
            query=query,
            tickers=tickers,
            years=years,
        )

        # Stage 3 — RRF Fusion
        fused_results = reciprocal_rank_fusion(
            dense_results=dense_results,
            sparse_results=sparse_results,
            alpha=self.rrf_alpha,
            top_k=20,
        )

        # Stage 4 — Cross-Encoder Re-ranking (with graceful fallback)
        if skip_rerank:
            reranked = fused_results[:self.top_k_final]
        else:
            try:
                reranked = self.cross_encoder.rerank(query=query, candidates=fused_results)
            except Exception as e:
                logger.warning(f"Cross-encoder failed, using RRF results: {e}")
                reranked = fused_results[:self.top_k_final]

        # Stage 5 — Financial Boosting + Recency + Section Priority
        final_results = apply_all_boosts(reranked, query)

        logger.info(
            f"Retrieved: dense={len(dense_results)}, sparse={len(sparse_results)}, "
            f"fused={len(fused_results)}, final={len(final_results)}"
        )
        return final_results

    def build_bm25_index(self, chunks: list[dict]) -> None:
        """Build or rebuild the BM25 index from chunks."""
        self.bm25.build_index(chunks)
