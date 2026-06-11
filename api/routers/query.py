"""
FinSight RAG — Query Router
POST /query — Full RAG pipeline with hallucination scoring
POST /query/stream — SSE streaming version
"""
import uuid
from functools import lru_cache
from typing import AsyncIterator

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from loguru import logger

from ..schemas import QueryRequest, QueryResponse, SourceChunk
from db.connection import get_db

router = APIRouter(prefix="/query", tags=["Query"])


@lru_cache(maxsize=1)
def _get_services():
    """Lazy-load services to avoid import-time ML model loading and reuse identical instances across queries."""
    from embeddings.minilm_embedder import get_embedder
    from embeddings.chroma_store import ChromaStore
    from retrieval.hybrid_retriever import HybridRetriever
    from llm.query_classifier import QueryClassifier
    from llm.chains import FinSightChain
    from hallucination.scorer import CompositeHallucinationScorer

    logger.info("Initializing RAG Services and Building BM25 Index...")
    store = ChromaStore()
    retriever = HybridRetriever(chroma_store=store)
    
    # Load all chunks and build BM25 index
    chunks = store.get_all_chunks()
    if chunks:
        retriever.build_bm25_index(chunks)
        logger.success(f"BM25 index built with {len(chunks)} documents during service initialization.")
    else:
        logger.warning("No chunks found in ChromaDB; BM25 index empty.")

    classifier = QueryClassifier()
    chain = FinSightChain()
    scorer = CompositeHallucinationScorer()
    return retriever, classifier, chain, scorer


@router.post("", response_model=QueryResponse)
async def query(request: QueryRequest, db=Depends(get_db)):
    """
    Submit a natural language financial query.
    Returns answer + sources + hallucination score.
    """
    import time
    start = time.monotonic()

    try:
        retriever, classifier, chain, scorer = _get_services()

        # Classify query
        classification = classifier.classify(request.query)
        
        # Use request overrides if provided
        tickers = request.tickers or classification.tickers or None
        years = request.years or classification.years or None

        # Retrieve relevant chunks
        chunks = retriever.retrieve(
            query=request.query,
            filing_types=request.filing_types,
            tickers=tickers,
            years=years,
        )

        if not chunks:
            raise HTTPException(
                status_code=404,
                detail="No relevant documents found for this query. Try ingesting filings first."
            )

        # Generate answer
        result = chain.invoke(
            query=request.query,
            chunks=chunks,
            query_type=classification.query_type,
            entities=classification.entities,
            time_period=classification.time_period,
        )

        # Hallucination detection
        hallucination_result = None
        if request.enable_hallucination_check:
            hallucination_result = scorer.score(
                answer=result["answer"],
                source_chunks=chunks,
                query=request.query,
                skip_nli=False,  # NLI enabled — critical for answer faithfulness
            )

        # Format sources
        sources = [
            SourceChunk(
                chunk_id=c.get("chunk_id", ""),
                section=c.get("metadata", {}).get("section", c.get("section", "")),
                text=c.get("text", "")[:500],  # Truncate for response
                ticker=c.get("metadata", {}).get("ticker", c.get("ticker", "")),
                year=int(c.get("metadata", {}).get("year", 0) or c.get("year", 0) or 0),
                filing_type=c.get("metadata", {}).get("filing_type", c.get("filing_type", "")),
                relevance_score=round(c.get("relevance_score", 0), 4),
            )
            for c in chunks
        ]

        latency_ms = int((time.monotonic() - start) * 1000)
        query_id = str(uuid.uuid4())

        # Log to DB (fire and forget)
        try:
            from db.models import QueryLog
            log = QueryLog(
                query_text=request.query,
                query_type=classification.query_type,
                tickers=tickers,
                years=years,
                answer=result["answer"],
                hallucination_score=hallucination_result["composite_score"] if hallucination_result else None,
                confidence_level=hallucination_result["confidence_level"] if hallucination_result else None,
                latency_ms=latency_ms,
            )
            db.add(log)
        except Exception as e:
            logger.warning(f"Failed to log query: {e}")

        return QueryResponse(
            answer=result["answer"],
            sources=sources,
            hallucination_score=hallucination_result["composite_score"] if hallucination_result else None,
            confidence_level=hallucination_result["confidence_level"] if hallucination_result else None,
            query_type=classification.query_type,
            latency_ms=latency_ms,
            query_id=query_id,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Query error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")


@router.post("/stream")
async def query_stream(request: QueryRequest):
    """
    Streaming version of /query using Server-Sent Events.
    Tokens appear word-by-word for ChatGPT-like feel.
    Reuses the same cached services (including BM25 index) as the non-streaming endpoint.
    """
    retriever, classifier, chain, _ = _get_services()

    classification = classifier.classify(request.query)
    tickers = request.tickers or classification.tickers or None
    years = request.years or classification.years or None

    chunks = retriever.retrieve(
        query=request.query,
        filing_types=request.filing_types,
        tickers=tickers,
        years=years,
    )

    async def event_generator() -> AsyncIterator[str]:
        # Send pipeline stages as metadata events
        yield f"data: {{\"stage\": \"retrieval\", \"chunks\": {len(chunks)}}}\n\n"

        if not chunks:
            yield "data: {\"error\": \"No documents found\"}\n\n"
            return

        yield f"data: {{\"stage\": \"generation\"}}\n\n"

        # Stream tokens
        async for token in chain.stream(
            query=request.query,
            chunks=chunks,
            query_type=classification.query_type,
            entities=classification.entities,
        ):
            # SSE format
            yield f"data: {{\"token\": {repr(token)}}}\n\n"

        yield "data: {\"stage\": \"done\"}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
