"""
FinSight RAG — Upload Router
POST /upload       — Upload a document (PDF, TXT, HTML, CSV) for analysis
POST /upload/query — Ask questions about the uploaded document
"""
import uuid
import time

from fastapi import APIRouter, File, HTTPException, UploadFile
from loguru import logger

from ..schemas import QueryResponse, SourceChunk, UploadQueryRequest, UploadResponse

router = APIRouter(prefix="/upload", tags=["Upload"])

# Allowed file types and max size (20 MB)
ALLOWED_EXTENSIONS = {".pdf", ".txt", ".html", ".htm", ".csv"}
MAX_FILE_SIZE = 20 * 1024 * 1024  # 20 MB


@router.post("", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """
    Upload a document for RAG analysis.
    Returns a session_id to use when querying the document.
    Supported formats: PDF, TXT, HTML, CSV.
    """
    from pathlib import Path

    # Validate file extension
    ext = Path(file.filename or "unknown.txt").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {ext}. Supported: {', '.join(ALLOWED_EXTENSIONS)}",
        )

    # Read file content
    file_bytes = await file.read()
    if len(file_bytes) > MAX_FILE_SIZE:
        raise HTTPException(status_code=400, detail="File too large. Maximum size is 20 MB.")

    if not file_bytes:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")

    session_id = str(uuid.uuid4())[:12]  # Short session ID for usability

    try:
        # Parse document
        from ingestion.upload_parser import UploadedDocumentParser
        parser = UploadedDocumentParser()
        parsed = parser.parse(file_bytes, file.filename or "document.txt")

        if not parsed["full_text"]:
            raise HTTPException(
                status_code=422,
                detail="Could not extract text from the uploaded file. The file may be empty, corrupted, or image-only.",
            )

        # Chunk document using the existing chunker
        from ingestion.chunker import DocumentChunker
        chunker = DocumentChunker(chunk_size=800, chunk_overlap=150)

        filing_meta = {
            "ticker": "UPLOAD",
            "year": 0,
            "filing_type": "upload",
            "accession_number": session_id,
        }

        chunks = chunker.chunk_filing(filing_meta, parsed)
        if not chunks:
            raise HTTPException(status_code=422, detail="Document too short to generate meaningful chunks.")

        chunk_dicts = [c.to_dict() for c in chunks]

        # Add session_id to each chunk's metadata for filtering
        for cd in chunk_dicts:
            cd["session_id"] = session_id
            cd["doc_name"] = file.filename or "document"

        # Embed and index
        from embeddings.indexer import Indexer
        from embeddings.chroma_store import ChromaStore

        store = ChromaStore()
        indexer = Indexer(chroma_store=store)
        indexed_count = indexer.index_chunks(chunk_dicts, filing_type="upload")

        doc_preview = parsed["full_text"][:300].strip()

        logger.success(
            f"Uploaded document '{file.filename}' → session={session_id}, "
            f"{indexed_count} chunks indexed"
        )

        return UploadResponse(
            status="ready",
            session_id=session_id,
            filename=file.filename or "document",
            chunks_indexed=indexed_count,
            doc_preview=doc_preview,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Upload processing error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to process document: {str(e)}")


@router.post("/query", response_model=QueryResponse)
async def query_uploaded_document(request: UploadQueryRequest):
    """
    Ask a question about a previously uploaded document.
    Uses the same RAG pipeline (embed → retrieve → LLM → hallucination check).
    """
    start = time.monotonic()

    try:
        from embeddings.chroma_store import ChromaStore
        from embeddings.minilm_embedder import get_embedder
        from llm.chains import FinSightChain
        from llm.query_classifier import QueryClassifier
        from hallucination.scorer import CompositeHallucinationScorer

        store = ChromaStore()
        embedder = get_embedder()
        classifier = QueryClassifier(use_llm=False)  # Rule-based only for speed
        chain = FinSightChain()
        scorer = CompositeHallucinationScorer()

        # Classify query type
        classification = classifier.classify(request.query)

        # Embed query and search uploaded doc chunks
        query_embedding = embedder.embed([request.query]).tolist()[0]
        chunks = store.query_uploads(
            query_embedding=query_embedding,
            session_id=request.session_id,
            top_k=request.top_k,
        )

        if not chunks:
            raise HTTPException(
                status_code=404,
                detail=f"No chunks found for session '{request.session_id}'. "
                       "The document may not have been uploaded or the session has expired.",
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
            )

        # Format sources
        sources = [
            SourceChunk(
                chunk_id=c.get("chunk_id", ""),
                section=c.get("metadata", {}).get("section", c.get("section", "")),
                text=c.get("text", "")[:500],
                ticker=c.get("metadata", {}).get("doc_name", "Uploaded Document"),
                year=0,
                filing_type="upload",
                relevance_score=round(c.get("relevance_score", 0), 4),
            )
            for c in chunks
        ]

        latency_ms = int((time.monotonic() - start) * 1000)

        return QueryResponse(
            answer=result["answer"],
            sources=sources,
            hallucination_score=hallucination_result["composite_score"] if hallucination_result else None,
            confidence_level=hallucination_result["confidence_level"] if hallucination_result else None,
            query_type=classification.query_type,
            latency_ms=latency_ms,
            query_id=str(uuid.uuid4()),
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Upload query error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")
