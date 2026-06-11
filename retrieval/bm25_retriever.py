"""
FinSight RAG — BM25 Sparse Retriever
Stage 2 of hybrid retrieval: keyword-based BM25 over the same corpus.
Critical for exact number lookups like '$1.2B' that dense retrieval misses.
"""
import re
from typing import Optional

from loguru import logger
from rank_bm25 import BM25Okapi


# Financial abbreviations that should be preserved as single tokens
FINANCIAL_TERMS = {
    "p/e", "p/b", "p/s", "ev/ebitda", "d/e", "roe", "roa", "roic",
    "ebitda", "ebit", "eps", "yoy", "qoq", "cagr", "wacc", "fcf",
    "10-k", "10-q", "10k", "10q", "s&p", "r&d",
}

# Stop words to remove — too common to be useful for BM25 ranking
BM25_STOP_WORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "to", "of", "in", "for",
    "on", "with", "at", "by", "from", "as", "into", "through", "during",
    "it", "its", "this", "that", "these", "those", "and", "or", "but",
}


def tokenize(text: str) -> list[str]:
    """
    Financial-aware tokenizer for BM25.
    Preserves financial ratios (P/E), dollar amounts ($1.2B), and abbreviations.
    Removes stop words to improve ranking signal.
    """
    text_lower = text.lower()

    tokens = []
    # First, extract and preserve financial terms with special characters
    for term in FINANCIAL_TERMS:
        if term in text_lower:
            tokens.append(term.replace("/", "").replace("&", ""))  # normalize: p/e → pe
            text_lower = text_lower.replace(term, " ")

    # Extract dollar amounts as single tokens (e.g. $383,285 → 383285)
    dollar_amounts = re.findall(r'\$[\d,]+(?:\.\d+)?', text_lower)
    for amt in dollar_amounts:
        tokens.append(re.sub(r'[,$]', '', amt))

    # Extract percentage values (e.g. 12.5% → 12.5%)
    percentages = re.findall(r'\d+\.?\d*\s*%', text_lower)
    for pct in percentages:
        tokens.append(pct.replace(' ', ''))

    # Standard alphanumeric tokenization for the rest
    word_tokens = re.findall(r"\b[a-z0-9]+\b", text_lower)
    tokens.extend(t for t in word_tokens if t not in BM25_STOP_WORDS and len(t) > 1)

    return tokens


class BM25Retriever:
    """
    BM25 keyword retrieval over the chunk corpus.
    Built from stored chunks; rebuilt when corpus changes.
    """

    def __init__(self, top_k: int = 20):
        self.top_k = top_k
        self._corpus: list[dict] = []
        self._tokenized: list[list[str]] = []
        self._bm25: Optional[BM25Okapi] = None

    def build_index(self, chunks: list[dict]) -> None:
        """
        Build BM25 index from a list of chunk dicts.
        Each chunk must have 'text' field.
        """
        self._corpus = chunks
        self._tokenized = [tokenize(c["text"]) for c in chunks]
        self._bm25 = BM25Okapi(self._tokenized)
        logger.info(f"BM25 index built with {len(chunks)} documents.")

    def retrieve(
        self,
        query: str,
        tickers: Optional[list[str]] = None,
        years: Optional[list[int]] = None,
    ) -> list[dict]:
        """
        Retrieve top-K chunks using BM25 keyword matching.
        Supports optional in-memory filtering by ticker/year.
        """
        if not self._bm25 or not self._corpus:
            logger.warning("BM25 index not built. Call build_index() first.")
            return []

        query_tokens = tokenize(query)
        scores = self._bm25.get_scores(query_tokens)

        # Pair scores with chunks
        scored = list(zip(scores, self._corpus))

        # Apply metadata filtering
        if tickers or years:
            scored = [
                (score, chunk)
                for score, chunk in scored
                if self._matches_filter(chunk, tickers, years)
            ]

        # Sort by BM25 score descending
        scored.sort(key=lambda x: x[0], reverse=True)

        results = []
        for score, chunk in scored[:self.top_k]:
            result = {**chunk, "bm25_score": float(score), "relevance_score": float(score)}
            results.append(result)

        logger.debug(f"BM25 retrieval: {len(results)} candidates")
        return results

    def _matches_filter(
        self,
        chunk: dict,
        tickers: Optional[list[str]],
        years: Optional[list[int]],
    ) -> bool:
        if tickers and chunk.get("ticker") not in tickers:
            return False
        if years and int(chunk.get("year", 0)) not in years:
            return False
        return True

    def add_chunks(self, new_chunks: list[dict]) -> None:
        """Add new chunks to the BM25 index (rebuild index)."""
        all_chunks = self._corpus + new_chunks
        self.build_index(all_chunks)
