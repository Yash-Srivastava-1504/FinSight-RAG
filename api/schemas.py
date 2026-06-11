"""
FinSight RAG — Pydantic API Schemas
Request/Response models for all FastAPI endpoints.
"""
import uuid
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field, validator


# ============================================================
# Query Schemas
# ============================================================

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=2000, description="Natural language financial question")
    tickers: Optional[list[str]] = Field(None, max_items=10, description="Company ticker symbols to filter")
    years: Optional[list[int]] = Field(None, max_items=10, description="Fiscal years to filter")
    filing_types: Optional[list[str]] = Field(None, description="Filing types: 10-K, 10-Q")
    top_k: int = Field(5, ge=1, le=20, description="Number of chunks to retrieve")
    enable_hallucination_check: bool = Field(True, description="Run hallucination detection")

    class Config:
        json_schema_extra = {
            "example": {
                "query": "What was Apple's revenue in fiscal year 2023?",
                "tickers": ["AAPL"],
                "years": [2023],
                "filing_types": ["10-K"],
                "top_k": 5,
                "enable_hallucination_check": True,
            }
        }


class SourceChunk(BaseModel):
    chunk_id: str
    section: str
    text: str
    ticker: Optional[str] = None
    year: Optional[int] = None
    filing_type: Optional[str] = None
    relevance_score: float


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
    hallucination_score: Optional[float] = None
    confidence_level: Optional[str] = None  # HIGH, MEDIUM, LOW
    query_type: str
    latency_ms: int
    query_id: Optional[str] = None


# ============================================================
# Comparison Schemas
# ============================================================

class CompareRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=2000)
    tickers: Optional[list[str]] = Field(None, max_items=5)
    years: Optional[list[int]] = Field(None, max_items=10)
    filing_types: Optional[list[str]] = None
    metrics: Optional[list[str]] = Field(None, description="Specific metrics to compare")

    class Config:
        json_schema_extra = {
            "example": {
                "query": "Compare Apple and Microsoft gross margins from 2021 to 2023",
                "tickers": ["AAPL", "MSFT"],
                "years": [2021, 2022, 2023],
                "filing_types": ["10-K"],
            }
        }


class CompareResponse(BaseModel):
    comparison_type: str  # "company" or "year"
    entities: list[str]
    comparison_table: Optional[dict] = None
    deltas: Optional[dict] = None
    narrative: str
    sources: list[SourceChunk]
    latency_ms: int


# ============================================================
# Ingestion Schemas
# ============================================================

class IngestRequest(BaseModel):
    ticker: str = Field(..., min_length=1, max_length=10)
    years: Optional[list[int]] = None
    filing_types: list[str] = Field(["10-K"], description="Filing types to ingest")

    class Config:
        json_schema_extra = {
            "example": {
                "ticker": "AAPL",
                "years": [2021, 2022, 2023],
                "filing_types": ["10-K"],
            }
        }


class IngestResponse(BaseModel):
    status: str
    ticker: str
    filings_processed: int
    chunks_indexed: int
    errors: list[str]


# ============================================================
# Filing Schemas
# ============================================================

class FilingInfo(BaseModel):
    id: str
    ticker: str
    company_name: Optional[str]
    cik: str
    year: int
    filing_type: str
    accession_number: str
    period_of_report: Optional[str]
    chunk_count: int
    is_indexed: bool
    ingested_at: datetime


class FilingsListResponse(BaseModel):
    filings: list[FilingInfo]
    total: int


# ============================================================
# Health / Metrics Schemas
# ============================================================

class ComponentStatus(BaseModel):
    status: str  # "healthy" or "unhealthy"
    details: Optional[str] = None


class HealthResponse(BaseModel):
    status: str  # "healthy" or "degraded"
    chromadb: ComponentStatus
    llm: ComponentStatus
    database: ComponentStatus
    version: str = "1.0.0"


class MetricsResponse(BaseModel):
    total_queries: int
    avg_latency_ms: float
    avg_hallucination_score: Optional[float]
    query_type_distribution: dict
    hallucination_score_distribution: dict
    collection_sizes: dict


# ============================================================
# Upload Schemas
# ============================================================

class UploadResponse(BaseModel):
    status: str
    session_id: str
    filename: str
    chunks_indexed: int
    doc_preview: str = Field("", description="First 300 chars of parsed document")


class UploadQueryRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=2000, description="Question about the uploaded document")
    session_id: str = Field(..., description="Upload session ID returned from /upload")
    top_k: int = Field(5, ge=1, le=20)
    enable_hallucination_check: bool = Field(True)

    class Config:
        json_schema_extra = {
            "example": {
                "query": "What are the key findings in this document?",
                "session_id": "abc123",
                "top_k": 5,
                "enable_hallucination_check": True,
            }
        }
