"""
FinSight RAG — Ingest Router
POST /ingest — Trigger filing ingestion for a ticker + year
"""
from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from loguru import logger

from ..schemas import IngestRequest, IngestResponse
from db.connection import get_db

router = APIRouter(prefix="/ingest", tags=["Ingestion"])


async def _run_ingestion(request: IngestRequest) -> dict:
    from ingestion.pipeline import IngestionPipeline
    from embeddings.chroma_store import ChromaStore
    from embeddings.indexer import Indexer

    store = ChromaStore()
    indexer = Indexer(chroma_store=store)
    pipeline = IngestionPipeline()

    summary = await pipeline.run_batch(
        tickers=[request.ticker],
        filing_types=request.filing_types,
        years=request.years,
        indexer=indexer,
    )
    return summary


@router.post("", response_model=IngestResponse)
async def ingest(request: IngestRequest, background_tasks: BackgroundTasks):
    """
    Trigger ingestion for a given ticker + year.
    Runs in background to avoid blocking the request.
    """
    try:
        # Run ingestion inline for demo (use background_tasks for production)
        summary = await _run_ingestion(request)
        return IngestResponse(
            status="completed",
            ticker=request.ticker,
            filings_processed=summary.get("total_filings", 0),
            chunks_indexed=summary.get("total_chunks", 0),
            errors=summary.get("errors", []),
        )
    except Exception as e:
        logger.error(f"Ingestion error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
