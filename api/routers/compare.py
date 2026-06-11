"""
FinSight RAG — Compare, Ingest, Filings, Health Routers
"""
# ============================================================
# compare.py
# ============================================================
from fastapi import APIRouter, HTTPException
from loguru import logger

from ..schemas import CompareRequest, CompareResponse, SourceChunk

compare_router = APIRouter(prefix="/compare", tags=["Comparison"])


@compare_router.post("", response_model=CompareResponse)
async def compare(request: CompareRequest):
    """Compare financials across companies/years with parallel retrieval."""
    import time
    try:
        from llm.compare_chain import ComparisonEngine
        engine = ComparisonEngine()
        result = await engine.compare(
            query=request.query,
            tickers=request.tickers,
            years=request.years,
            filing_types=request.filing_types,
            metrics=request.metrics,
        )
        sources = [
            SourceChunk(
                chunk_id=c.get("chunk_id", ""),
                section=c.get("metadata", {}).get("section", ""),
                text=c.get("text", "")[:400],
                ticker=c.get("metadata", {}).get("ticker", ""),
                year=int(c.get("metadata", {}).get("year", 0) or 0),
                filing_type=c.get("metadata", {}).get("filing_type", ""),
                relevance_score=round(c.get("relevance_score", 0), 4),
            )
            for c in result.get("sources", [])
        ]
        return CompareResponse(
            comparison_type=result.get("comparison_type", "company"),
            entities=result.get("entities", []),
            comparison_table=result.get("comparison_table"),
            deltas=result.get("deltas"),
            narrative=result.get("narrative", ""),
            sources=sources,
            latency_ms=result.get("latency_ms", 0),
        )
    except Exception as e:
        logger.error(f"Compare error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
