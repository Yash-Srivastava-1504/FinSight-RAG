"""
FinSight RAG — MiniLM Embedding Model Wrapper
Fallback embedder using sentence-transformers/all-MiniLM-L6-v2 (384-dim).
Faster than FinBERT, suitable for speed-sensitive scenarios.
"""
import os
from typing import Optional

import numpy as np
from loguru import logger
from sentence_transformers import SentenceTransformer

MINILM_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384


class MiniLMEmbedder:
    """
    Wraps sentence-transformers/all-MiniLM-L6-v2 for fast embeddings.
    384-dimensional unit-normalized embeddings.
    Used as fallback when FinBERT is too slow or unavailable.
    """

    def __init__(
        self,
        model_name: str = MINILM_MODEL_NAME,
        batch_size: int = 64,
        device: Optional[str] = None,
    ):
        self.model_name = model_name
        self.batch_size = int(os.getenv("EMBEDDING_BATCH_SIZE", str(batch_size)))
        self.device = device  # None = auto-select
        self.model: Optional[SentenceTransformer] = None
        self._loaded = False

    def load(self) -> None:
        """Load model (lazy loading)."""
        if self._loaded:
            return
        logger.info(f"Loading MiniLM model: {self.model_name}")
        self.model = SentenceTransformer(self.model_name, device=self.device)
        self._loaded = True
        logger.success("MiniLM loaded.")

    def embed(self, texts: list[str]) -> np.ndarray:
        """
        Embed a list of texts.
        Returns unit-normalized embeddings of shape (N, 384).
        """
        if not self._loaded:
            self.load()

        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 100,
        )
        return np.array(embeddings)

    def embed_single(self, text: str) -> np.ndarray:
        """Embed a single text. Returns 1D array of shape (384,)."""
        return self.embed([text])[0]

    @property
    def dimension(self) -> int:
        return EMBEDDING_DIM


def get_embedder(model_name: str = None):
    """
    Factory function: return FinBERT or MiniLM embedder based on config.
    Default reads from EMBEDDING_MODEL env var.
    """
    from embeddings.finbert_embedder import FinBERTEmbedder

    model_choice = model_name or os.getenv("EMBEDDING_MODEL", "finbert")
    if model_choice.lower() == "finbert":
        return FinBERTEmbedder()
    else:
        return MiniLMEmbedder()
