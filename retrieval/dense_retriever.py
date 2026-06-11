"""
FinSight RAG — Dense Retriever (ChromaDB)
Stage 1 of hybrid retrieval: cosine similarity over FinBERT embeddings.
"""
from typing import Optional

from embeddings.chroma_store import ChromaStore
from embeddings.minilm_embedder import get_embedder
from loguru import logger


class DenseRetriever:
    """
    Dense retrieval using ChromaDB cosine similarity.
    Returns top-K candidates with relevance scores.
    """

    def __init__(
        self,
        chroma_store: ChromaStore = None,
        embedder=None,
        top_k: int = 20,
    ):
        self.store = chroma_store or ChromaStore()
        self.embedder = embedder or get_embedder()
        self.top_k = top_k

    def retrieve(
        self,
        query: str,
        filing_types: Optional[list[str]] = None,
        tickers: Optional[list[str]] = None,
        years: Optional[list[int]] = None,
        sections: Optional[list[str]] = None,
    ) -> list[dict]:
        """
        Retrieve top-K chunks most similar to the query.
        Supports optional metadata filtering.
        """
        query_embedding = self.embedder.embed_single(query).tolist()

        # Build ChromaDB 'where' filter
        where = self._build_filter(tickers=tickers, years=years, sections=sections)

        results = []
        target_types = filing_types or ["10-K", "10-Q"]

        for filing_type in target_types:
            type_results = self.store.query(
                query_embedding=query_embedding,
                filing_type=filing_type,
                top_k=self.top_k,
                where=where if where else None,
            )
            results.extend(type_results)

        # Sort by relevance and return top-K
        results.sort(key=lambda x: x["relevance_score"], reverse=True)
        logger.debug(f"Dense retrieval: {len(results)} candidates")
        return results[:self.top_k]

    def _build_filter(
        self,
        tickers: Optional[list[str]] = None,
        years: Optional[list[int]] = None,
        sections: Optional[list[str]] = None,
    ) -> Optional[dict]:
        """Build ChromaDB metadata filter."""
        conditions = []

        if tickers and len(tickers) == 1:
            conditions.append({"ticker": {"$eq": tickers[0]}})
        elif tickers:
            conditions.append({"ticker": {"$in": tickers}})

        if years and len(years) == 1:
            conditions.append({"year": {"$eq": str(years[0])}})
        elif years:
            conditions.append({"year": {"$in": [str(y) for y in years]}})

        if sections and len(sections) == 1:
            conditions.append({"section": {"$eq": sections[0]}})

        if not conditions:
            return None
        if len(conditions) == 1:
            return conditions[0]
        return {"$and": conditions}
