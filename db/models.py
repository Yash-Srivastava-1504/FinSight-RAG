"""
FinSight RAG — SQLAlchemy Database Models
Models: Filing, QueryLog, HallucinationLog
"""
import uuid
from datetime import datetime
from typing import Optional

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSON, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy models."""
    pass


class Filing(Base):
    """Represents an ingested SEC EDGAR filing."""
    __tablename__ = "filings"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    ticker: Mapped[str] = mapped_column(String(10), nullable=False, index=True)
    company_name: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    cik: Mapped[str] = mapped_column(String(20), nullable=False)
    year: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    filing_type: Mapped[str] = mapped_column(String(10), nullable=False)  # 10-K or 10-Q
    accession_number: Mapped[str] = mapped_column(String(50), unique=True, nullable=False, index=True)
    filing_date: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    period_of_report: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    file_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0)
    is_indexed: Mapped[bool] = mapped_column(Boolean, default=False)
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now(), nullable=False
    )

    # Relationships
    query_logs: Mapped[list["QueryLog"]] = relationship(
        "QueryLog", back_populates="filing", lazy="selectin"
    )

    def __repr__(self) -> str:
        return f"<Filing {self.ticker} {self.filing_type} {self.year}>"


class QueryLog(Base):
    """Logs every query submitted to the system for audit trail."""
    __tablename__ = "query_logs"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    query_text: Mapped[str] = mapped_column(Text, nullable=False)
    query_type: Mapped[Optional[str]] = mapped_column(String(30), nullable=True)  # FACTUAL/COMPARATIVE/TREND/RISK
    tickers: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)
    years: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)
    filing_types: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)
    answer: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    sources: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    hallucination_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    confidence_level: Mapped[Optional[str]] = mapped_column(String(10), nullable=True)  # HIGH/MEDIUM/LOW
    latency_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    llm_provider: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    model_name: Mapped[Optional[str]] = mapped_column(String(60), nullable=True)
    filing_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey("filings.id"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), nullable=False, index=True
    )

    # Relationships
    filing: Mapped[Optional["Filing"]] = relationship("Filing", back_populates="query_logs")
    hallucination_log: Mapped[Optional["HallucinationLog"]] = relationship(
        "HallucinationLog", back_populates="query_log", uselist=False
    )

    def __repr__(self) -> str:
        return f"<QueryLog {self.id} score={self.hallucination_score}>"


class HallucinationLog(Base):
    """Stores detailed hallucination detection results for flagged responses."""
    __tablename__ = "hallucination_logs"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    query_log_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("query_logs.id"), nullable=False, index=True
    )
    composite_score: Mapped[float] = mapped_column(Float, nullable=False)
    nli_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    consistency_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    attribution_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    method_details: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    is_flagged: Mapped[bool] = mapped_column(Boolean, default=False)  # score < 60
    confidence_level: Mapped[str] = mapped_column(String(10), nullable=False)  # GREEN/YELLOW/RED
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), nullable=False
    )

    # Relationships
    query_log: Mapped["QueryLog"] = relationship("QueryLog", back_populates="hallucination_log")

    def __repr__(self) -> str:
        return f"<HallucinationLog score={self.composite_score} flagged={self.is_flagged}>"
