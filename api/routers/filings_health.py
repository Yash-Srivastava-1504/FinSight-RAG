"""
FinSight RAG — Filings & Health Routers
"""
from fastapi import APIRouter, Depends, HTTPException
from loguru import logger
from sqlalchemy import select, func

from ..schemas import FilingInfo, FilingsListResponse, HealthResponse, MetricsResponse, ComponentStatus
from db.connection import get_db
from db.models import Filing, QueryLog

filings_router = APIRouter(prefix="/filings", tags=["Filings"])
health_router = APIRouter(tags=["System"])


@filings_router.get("", response_model=FilingsListResponse)
async def list_filings(db=Depends(get_db)):
    """List all ingested filings with metadata."""
    result = await db.execute(select(Filing).order_by(Filing.ingested_at.desc()))
    filings = result.scalars().all()
    return FilingsListResponse(
        filings=[FilingInfo(
            id=str(f.id), ticker=f.ticker, company_name=f.company_name,
            cik=f.cik, year=f.year, filing_type=f.filing_type,
            accession_number=f.accession_number, period_of_report=f.period_of_report,
            chunk_count=f.chunk_count, is_indexed=f.is_indexed, ingested_at=f.ingested_at,
        ) for f in filings],
        total=len(filings),
    )


@filings_router.get("/{ticker}", response_model=FilingsListResponse)
async def get_filings_by_ticker(ticker: str, db=Depends(get_db)):
    """Get filings for a specific company ticker."""
    result = await db.execute(
        select(Filing)
        .where(Filing.ticker == ticker.upper())
        .order_by(Filing.year.desc())
    )
    filings = result.scalars().all()
    if not filings:
        raise HTTPException(status_code=404, detail=f"No filings found for ticker: {ticker}")
    return FilingsListResponse(
        filings=[FilingInfo(
            id=str(f.id), ticker=f.ticker, company_name=f.company_name,
            cik=f.cik, year=f.year, filing_type=f.filing_type,
            accession_number=f.accession_number, period_of_report=f.period_of_report,
            chunk_count=f.chunk_count, is_indexed=f.is_indexed, ingested_at=f.ingested_at,
        ) for f in filings],
        total=len(filings),
    )


@filings_router.delete("/{accession_id}")
async def delete_filing(accession_id: str, db=Depends(get_db)):
    """Remove a filing from the index by accession number."""
    result = await db.execute(
        select(Filing).where(Filing.accession_number == accession_id)
    )
    filing = result.scalar_one_or_none()
    if not filing:
        raise HTTPException(status_code=404, detail="Filing not found")

    # Remove from ChromaDB
    from embeddings.chroma_store import ChromaStore
    store = ChromaStore()
    store.delete_by_accession(accession_id)

    # Remove from DB
    await db.delete(filing)
    return {"status": "deleted", "accession_number": accession_id}


@health_router.get("/health", response_model=HealthResponse)
async def health_check(db=Depends(get_db)):
    """System health check: ChromaDB, LLM APIs, Database."""
    # Check ChromaDB
    try:
        from embeddings.chroma_store import ChromaStore
        store = ChromaStore()
        chroma_ok = store.health_check()
        chroma_status = ComponentStatus(status="healthy" if chroma_ok else "unhealthy")
    except Exception as e:
        chroma_status = ComponentStatus(status="unhealthy", details=str(e))

    # Check LLM
    try:
        import os
        api_key = os.getenv("HUGGINGFACEHUB_API_TOKEN") or os.getenv("ANTHROPIC_API_KEY") or os.getenv("OPENAI_API_KEY")
        llm_status = ComponentStatus(status="healthy" if api_key else "unhealthy",
                                     details="API key configured" if api_key else "No API key")
    except Exception as e:
        llm_status = ComponentStatus(status="unhealthy", details=str(e))

    # Check Database
    try:
        await db.execute(select(1))
        db_status = ComponentStatus(status="healthy")
    except Exception as e:
        db_status = ComponentStatus(status="unhealthy", details=str(e))

    overall = "healthy" if all(
        s.status == "healthy" for s in [chroma_status, db_status]
    ) else "degraded"

    return HealthResponse(
        status=overall,
        chromadb=chroma_status,
        llm=llm_status,
        database=db_status,
    )


@health_router.get("/metrics", response_model=MetricsResponse)
async def get_metrics(db=Depends(get_db)):
    """Retrieval metrics, query count, avg latency, hallucination distribution."""
    # Query stats
    total_result = await db.execute(select(func.count(QueryLog.id)))
    total_queries = total_result.scalar() or 0

    avg_latency_result = await db.execute(select(func.avg(QueryLog.latency_ms)))
    avg_latency = float(avg_latency_result.scalar() or 0)

    avg_score_result = await db.execute(select(func.avg(QueryLog.hallucination_score)))
    avg_score = avg_score_result.scalar()

    # ChromaDB sizes
    from embeddings.chroma_store import ChromaStore
    store = ChromaStore()
    collection_sizes = store.get_collection_stats()

    return MetricsResponse(
        total_queries=total_queries,
        avg_latency_ms=round(avg_latency, 1),
        avg_hallucination_score=round(float(avg_score), 1) if avg_score else None,
        query_type_distribution={},
        hallucination_score_distribution={},
        collection_sizes=collection_sizes,
    )
