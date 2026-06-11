"""
FinSight RAG — ChromaDB Vector Store
Manages separate collections for 10-K and 10-Q filings.
Supports metadata filtering, HNSW indexing, and persistence.
"""
import os
from pathlib import Path
from typing import Optional

import chromadb
from chromadb.config import Settings
from loguru import logger

COLLECTION_10K = "collection_10k"
COLLECTION_10Q = "collection_10q"
COLLECTION_UPLOADS = "collection_uploads"

# HNSW index settings for recall/speed balance (per PRD)
HNSW_SETTINGS = {
    "hnsw:space": "cosine",
    "hnsw:construction_ef": 200,
    "hnsw:M": 16,
}


class ChromaStore:
    """
    ChromaDB persistent vector store.
    Separate collections per filing type (10-K, 10-Q).
    Supports rich metadata filtering: ticker, year, section.
    """

    def __init__(
        self,
        persist_dir: Optional[str] = None,
        host: Optional[str] = None,
        port: Optional[int] = None,
    ):
        self.persist_dir = persist_dir or os.getenv("CHROMADB_PERSIST_DIR", "./data/chromadb")
        self.host = host or os.getenv("CHROMADB_HOST")
        self.port = port or int(os.getenv("CHROMADB_PORT", "8001"))
        self._client: Optional[chromadb.Client] = None
        self._collections: dict = {}

    def _get_client(self) -> chromadb.Client:
        """Initialize ChromaDB client (persistent local or client-server)."""
        if self._client:
            return self._client

        # Local persistent mode (SQLite)
        Path(self.persist_dir).mkdir(parents=True, exist_ok=True)
        logger.info(f"Using ChromaDB persistent storage at: {self.persist_dir}")
        self._client = chromadb.PersistentClient(
            path=self.persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )

        return self._client

    def get_collection(self, filing_type: str) -> chromadb.Collection:
        """
        Get or create the ChromaDB collection for a filing type.
        10-K → collection_10k, 10-Q → collection_10q, upload → collection_uploads
        """
        if filing_type == "upload":
            collection_name = COLLECTION_UPLOADS
        elif "10-K" in filing_type:
            collection_name = COLLECTION_10K
        else:
            collection_name = COLLECTION_10Q

        if collection_name in self._collections:
            return self._collections[collection_name]

        client = self._get_client()
        collection = client.get_or_create_collection(
            name=collection_name,
            metadata=HNSW_SETTINGS,
        )
        self._collections[collection_name] = collection
        logger.debug(f"Using collection: {collection_name} ({collection.count()} docs)")
        return collection

    def add_chunks(
        self,
        chunks: list[dict],
        embeddings: list[list[float]],
        filing_type: str,
    ) -> None:
        """
        Add chunks with their pre-computed embeddings to ChromaDB.
        
        Args:
            chunks: List of chunk dicts (must contain chunk_id and text)
            embeddings: Corresponding embedding vectors
            filing_type: '10-K' or '10-Q'
        """
        if not chunks:
            return

        collection = self.get_collection(filing_type)

        ids = [c["chunk_id"] for c in chunks]
        documents = [c["text"] for c in chunks]
        metadatas = []
        for c in chunks:
            meta = {
                "ticker": c.get("ticker", ""),
                "year": str(c.get("year", "")),
                "filing_type": c.get("filing_type", ""),
                "section": c.get("section", ""),
                "chunk_index": str(c.get("chunk_index", 0)),
                "char_start": str(c.get("char_start", 0)),
                "char_end": str(c.get("char_end", 0)),
                "parent_chunk_id": c.get("parent_chunk_id") or "",
                "chunk_type": c.get("chunk_type", "primary"),
                "accession_number": c.get("accession_number", ""),
            }
            # Include upload-specific metadata if present
            if c.get("session_id"):
                meta["session_id"] = c["session_id"]
            if c.get("doc_name"):
                meta["doc_name"] = c["doc_name"]
            metadatas.append(meta)

        # Add in batches of 100 to avoid memory issues
        batch_size = 100
        for i in range(0, len(ids), batch_size):
            batch_ids = ids[i : i + batch_size]
            batch_docs = documents[i : i + batch_size]
            batch_metas = metadatas[i : i + batch_size]
            batch_embs = embeddings[i : i + batch_size]

            collection.add(
                ids=batch_ids,
                embeddings=batch_embs,
                documents=batch_docs,
                metadatas=batch_metas,
            )

        logger.debug(f"Added {len(ids)} chunks to {filing_type} collection")

    def query(
        self,
        query_embedding: list[float],
        filing_type: str,
        top_k: int = 20,
        where: Optional[dict] = None,
    ) -> list[dict]:
        """
        Perform cosine similarity search in ChromaDB.
        Supports metadata filtering via 'where' dict.
        
        Returns list of result dicts with id, text, metadata, distance.
        """
        collection = self.get_collection(filing_type)

        query_params = {
            "query_embeddings": [query_embedding],
            "n_results": min(top_k, collection.count()),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            query_params["where"] = where

        if query_params["n_results"] == 0:
            return []

        results = collection.query(**query_params)

        formatted = []
        for i, doc_id in enumerate(results["ids"][0]):
            formatted.append({
                "chunk_id": doc_id,
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i],
                "relevance_score": 1.0 - results["distances"][0][i],  # cosine → similarity
            })
        return formatted

    def query_all_collections(
        self,
        query_embedding: list[float],
        top_k: int = 20,
        where: Optional[dict] = None,
    ) -> list[dict]:
        """Query across both 10-K and 10-Q collections, merge results."""
        results_10k = self.query(query_embedding, "10-K", top_k, where)
        results_10q = self.query(query_embedding, "10-Q", top_k, where)
        combined = results_10k + results_10q
        # Sort by relevance descending
        combined.sort(key=lambda x: x["relevance_score"], reverse=True)
        return combined[:top_k]

    def get_all_chunks(self) -> list[dict]:
        """Fetch all chunks across all collections. Used for building BM25 index."""
        all_chunks = []
        for name in [COLLECTION_10K, COLLECTION_10Q]:
            try:
                col = self._get_client().get_collection(name)
                data = col.get(include=["documents", "metadatas"])
                if data and data.get("ids"):
                    for i, doc_id in enumerate(data["ids"]):
                        chunk = {
                            "chunk_id": doc_id,
                            "text": data["documents"][i],
                        }
                        if data["metadatas"] and data["metadatas"][i]:
                            chunk.update(data["metadatas"][i])
                        all_chunks.append(chunk)
            except Exception as e:
                logger.debug(f"Could not fetch chunks from {name}: {e}")
        return all_chunks

    def delete_by_accession(self, accession_number: str) -> None:
        """Remove all chunks associated with a filing accession number."""
        for collection_name in [COLLECTION_10K, COLLECTION_10Q]:
            try:
                collection = self._get_client().get_collection(collection_name)
                collection.delete(where={"accession_number": accession_number})
                logger.info(f"Deleted chunks for accession {accession_number} from {collection_name}")
            except Exception as e:
                logger.debug(f"Could not delete from {collection_name}: {e}")

    def query_uploads(
        self,
        query_embedding: list[float],
        session_id: str,
        top_k: int = 5,
    ) -> list[dict]:
        """Query the uploads collection filtered by session_id."""
        return self.query(
            query_embedding=query_embedding,
            filing_type="upload",
            top_k=top_k,
            where={"session_id": session_id},
        )

    def get_collection_stats(self) -> dict:
        """Return document counts per collection."""
        stats = {}
        for name in [COLLECTION_10K, COLLECTION_10Q, COLLECTION_UPLOADS]:
            try:
                col = self._get_client().get_collection(name)
                stats[name] = col.count()
            except Exception:
                stats[name] = 0
        return stats

    def health_check(self) -> bool:
        """Check if ChromaDB is accessible."""
        try:
            self._get_client().heartbeat()
            return True
        except Exception:
            return False
