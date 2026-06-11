"""
FinSight RAG — Cross-Encoder Re-Ranker
Stage 4 of retrieval: full attention query+passage scoring.
Uses cross-encoder/ms-marco-MiniLM-L-6-v2 for precise relevance.
"""
from typing import Optional

from loguru import logger
from sentence_transformers import CrossEncoder

CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class CrossEncoderReranker:
    """
    Cross-encoder re-ranker for precise passage-query relevance scoring.
    Processes full query+passage pairs (unlike bi-encoder retrieval).
    Takes top-20 candidates, returns top-5 re-ranked results.
    """

    def __init__(
        self,
        model_name: str = CROSS_ENCODER_MODEL,
        top_k: int = 5,
        max_length: int = 512,
    ):
        self.model_name = model_name
        self.top_k = top_k
        self.max_length = max_length
        self._model: Optional[CrossEncoder] = None
        self._loaded = False

    def load(self) -> None:
        """Load model (lazy loading)."""
        if self._loaded:
            return
        logger.info(f"Loading cross-encoder: {self.model_name}")
        self._model = CrossEncoder(self.model_name, max_length=self.max_length)
        self._loaded = True
        logger.success("Cross-encoder loaded.")

    def rerank(self, query: str, candidates: list[dict]) -> list[dict]:
        """
        Re-rank candidate chunks using the cross-encoder.
        
        Args:
            query: User's search query
            candidates: List of chunk dicts from RRF fusion (top-20)
        
        Returns:
            Top-K re-ranked chunks sorted by cross-encoder score
        """
        if not candidates:
            return []

        if not self._loaded:
            self.load()

        # Create query-passage pairs for cross-encoder
        pairs = [(query, c["text"]) for c in candidates]

        try:
            scores = self._model.predict(pairs)
        except Exception as e:
            logger.error(f"Cross-encoder scoring failed: {e}. Falling back to RRF ordering.")
            return candidates[:self.top_k]

        # Attach cross-encoder scores to chunks
        scored = list(zip(scores, candidates))

        # HEURISTIC: MS-MARCO penalizes non-natural language sequences (tables, numbers).
        # Apply proportional boosts based on content type to counter this bias.
        import re as _re
        adjusted_scored = []
        for score, chunk in scored:
            text = chunk.get("text", "")
            boost = 0.0

            # Markdown table detection — boost proportional to table density
            pipe_count = text.count("|")
            if pipe_count > 10 and "-|-" in text.replace(" ", ""):
                table_density = min(pipe_count / 50.0, 1.0)  # Normalize to [0, 1]
                boost += 8.0 + (7.0 * table_density)  # 8-15 range

            # Numeric-heavy chunk boost (financial statements full of numbers)
            numbers = _re.findall(r'\$?\d[\d,]*(?:\.\d+)?', text)
            if len(numbers) > 5:
                boost += min(len(numbers) * 0.5, 5.0)  # Up to +5 for number-rich chunks

            adjusted_scored.append((float(score) + boost, chunk))

        adjusted_scored.sort(key=lambda x: float(x[0]), reverse=True)

        results = []
        for score, chunk in adjusted_scored[:self.top_k]:
            result = {**chunk}
            result["cross_encoder_score"] = float(score)
            result["relevance_score"] = float(score)  # Override with cross-encoder score
            results.append(result)

        logger.debug(f"Cross-encoder re-ranked {len(candidates)} → top-{len(results)}")
        return results
