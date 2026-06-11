"""
FinSight RAG — Ingestion Package
"""
from .edgar_client import EdgarClient
from .parser import FilingParser
from .chunker import DocumentChunker, DocumentChunk
from .pipeline import IngestionPipeline

__all__ = [
    "EdgarClient", "FilingParser", "DocumentChunker", 
    "DocumentChunk", "IngestionPipeline"
]
