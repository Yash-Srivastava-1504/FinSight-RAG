"""
FinSight RAG — FinBERT Embedding Model Wrapper
Primary embedder using ProsusAI/finbert (768-dim).
Domain-adapted for financial text — outperforms generic models on financial NLP.
"""
import os
from typing import Optional

import numpy as np
import torch
from loguru import logger
from transformers import AutoModel, AutoTokenizer


FINBERT_MODEL_NAME = "ProsusAI/finbert"
EMBEDDING_DIM = 768


class FinBERTEmbedder:
    """
    Wraps ProsusAI/finbert for financial-domain text embeddings.
    768-dimensional unit-normalized embeddings via mean pooling.
    """

    def __init__(
        self,
        model_name: str = FINBERT_MODEL_NAME,
        batch_size: int = 64,
        device: Optional[str] = None,
        max_length: int = 512,
    ):
        self.model_name = model_name
        self.batch_size = int(os.getenv("EMBEDDING_BATCH_SIZE", str(batch_size)))
        self.max_length = max_length
        
        # Device selection
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        self.tokenizer = None
        self.model = None
        self._loaded = False

    def load(self) -> None:
        """Load model and tokenizer (lazy loading)."""
        if self._loaded:
            return
        
        logger.info(f"Loading FinBERT model: {self.model_name} on {self.device}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(self.model_name)
        self.model.eval()
        self.model.to(self.device)
        self._loaded = True
        logger.success(f"FinBERT loaded. Device: {self.device}")

    def _mean_pool(self, token_embeddings: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Mean pooling over token embeddings using attention mask."""
        mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        return torch.sum(token_embeddings * mask_expanded, 1) / torch.clamp(
            mask_expanded.sum(1), min=1e-9
        )

    def embed(self, texts: list[str]) -> np.ndarray:
        """
        Embed a list of texts using FinBERT.
        Returns unit-normalized embeddings of shape (N, 768).
        """
        if not self._loaded:
            self.load()

        all_embeddings = []
        
        for batch_start in range(0, len(texts), self.batch_size):
            batch = texts[batch_start : batch_start + self.batch_size]
            
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            
            with torch.no_grad():
                outputs = self.model(**encoded)
            
            embeddings = self._mean_pool(
                outputs.last_hidden_state,
                encoded["attention_mask"],
            )
            
            # Move to CPU and normalize to unit sphere
            embeddings = embeddings.cpu().numpy()
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            embeddings = embeddings / np.clip(norms, a_min=1e-9, a_max=None)
            all_embeddings.append(embeddings)
        
        return np.vstack(all_embeddings)

    def embed_single(self, text: str) -> np.ndarray:
        """Embed a single text. Returns 1D array of shape (768,)."""
        return self.embed([text])[0]

    @property
    def dimension(self) -> int:
        return EMBEDDING_DIM
