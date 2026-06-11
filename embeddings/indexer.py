"""
FinSight RAG — Batch Indexer
Embeds chunks in batches and stores in ChromaDB.
"""
import os
from loguru import logger

from .chroma_store import ChromaStore
from .minilm_embedder import get_embedder


class Indexer:
    """
    Orchestrates embedding + ChromaDB storage.
    Selects embedder based on EMBEDDING_MODEL env var.
    """

    def __init__(
        self,
        chroma_store: ChromaStore = None,
        embedder=None,
    ):
        self.store = chroma_store or ChromaStore()
        self.embedder = embedder or get_embedder()

    def index_chunks(
        self,
        chunks: list[dict],
        filing_type: str = "10-K",
    ) -> int:
        """
        Embed and store a list of chunk dicts.
        Returns number of chunks indexed.
        """
        if not chunks:
            return 0

        texts = [c["text"] for c in chunks]
        
        logger.info(f"Embedding {len(texts)} chunks using {type(self.embedder).__name__}...")
        embeddings = self.embedder.embed(texts)
        embedding_list = embeddings.tolist()

        self.store.add_chunks(
            chunks=chunks,
            embeddings=embedding_list,
            filing_type=filing_type,
        )
        logger.success(f"Indexed {len(chunks)} chunks → {filing_type} collection")
        return len(chunks)
