"""
FinSight RAG — Ingestion Pipeline Orchestrator
Coordinates: EDGAR fetch → parse → chunk → embed → store
Handles deduplication by accession number.
"""
import asyncio
from pathlib import Path
from typing import Optional

from loguru import logger
from sqlalchemy import select

from db.connection import db_session
from db.models import Filing
from .edgar_client import EdgarClient
from .parser import FilingParser
from .chunker import DocumentChunker


class IngestionPipeline:
    """
    End-to-end SEC EDGAR ingestion pipeline.
    Fetches → Downloads → Parses → Chunks → Indexes filings.
    """

    def __init__(
        self,
        data_dir: str = "./data/raw",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ):
        self.edgar_client = EdgarClient(data_dir=data_dir)
        self.parser = FilingParser()
        self.chunker = DocumentChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    async def is_already_ingested(self, accession_number: str) -> bool:
        """Check if a filing has already been ingested (deduplication)."""
        async with db_session() as session:
            result = await session.execute(
                select(Filing).where(
                    Filing.accession_number == accession_number,
                    Filing.is_indexed == True,
                )
            )
            return result.scalar_one_or_none() is not None

    async def save_filing_record(self, filing_meta: dict, chunk_count: int) -> Filing:
        """Persist a filing record to PostgreSQL."""
        async with db_session() as session:
            # Check if record exists (might be partially ingested)
            result = await session.execute(
                select(Filing).where(
                    Filing.accession_number == filing_meta["accession_number"]
                )
            )
            existing = result.scalar_one_or_none()

            if existing:
                existing.chunk_count = chunk_count
                existing.is_indexed = True
                return existing

            filing = Filing(
                ticker=filing_meta["ticker"],
                company_name=filing_meta.get("company_name"),
                cik=filing_meta["cik"],
                year=filing_meta.get("year") or 0,
                filing_type=filing_meta["filing_type"],
                accession_number=filing_meta["accession_number"],
                filing_date=None,  # Will be parsed from filing_date string
                period_of_report=filing_meta.get("period_of_report"),
                file_path=str(filing_meta.get("file_path", "")),
                chunk_count=chunk_count,
                is_indexed=True,
            )
            session.add(filing)
            return filing

    async def run_single(
        self,
        ticker: str,
        filing_type: str = "10-K",
        years: Optional[list[int]] = None,
        indexer=None,  # embeddings.indexer.Indexer injected to avoid circular import
    ) -> list[dict]:
        """
        Run the pipeline for a single ticker.
        Returns list of chunk dicts for all processed filings.
        """
        all_chunks = []

        async with self.edgar_client as client:
            filings_meta = await client.get_filings_metadata(
                ticker=ticker,
                filing_types=[filing_type],
                years=years,
            )

            for filing_meta in filings_meta:
                accession = filing_meta["accession_number"]
                
                # Deduplication check
                if await self.is_already_ingested(accession):
                    logger.info(f"Skipping already ingested: {ticker} {accession}")
                    continue

                logger.info(f"Processing: {ticker} {filing_type} {filing_meta.get('year')}")

                # Download filing
                file_path = await client.download_filing(filing_meta)
                if not file_path:
                    logger.warning(f"Could not download filing: {accession}")
                    continue

                filing_meta["file_path"] = str(file_path)

                # Parse filing
                parsed = self.parser.parse_html(Path(file_path))
                if not parsed["full_text"]:
                    logger.warning(f"Empty parsed content for: {accession}")
                    continue

                # Chunk document
                chunks = self.chunker.chunk_filing(filing_meta, parsed)
                if not chunks:
                    logger.warning(f"No chunks generated for: {accession}")
                    continue

                # Index embeddings (if indexer provided)
                if indexer:
                    chunk_dicts = [c.to_dict() for c in chunks]
                    await asyncio.get_event_loop().run_in_executor(
                        None, indexer.index_chunks, chunk_dicts, filing_meta["filing_type"]
                    )

                # Save record to DB
                primary_chunks = [c for c in chunks if c.metadata.get("chunk_type") == "primary"]
                await self.save_filing_record(filing_meta, chunk_count=len(primary_chunks))

                all_chunks.extend([c.to_dict() for c in chunks])
                logger.success(
                    f"✓ Ingested: {ticker} {filing_type} {filing_meta.get('year')} "
                    f"— {len(chunks)} chunks"
                )

        return all_chunks

    async def run_batch(
        self,
        tickers: list[str],
        filing_types: list[str] = None,
        years: Optional[list[int]] = None,
        indexer=None,
    ) -> dict:
        """
        Run ingestion pipeline for multiple tickers.
        Returns summary dict.
        """
        if filing_types is None:
            filing_types = ["10-K", "10-Q"]

        summary = {"total_filings": 0, "total_chunks": 0, "errors": []}

        for ticker in tickers:
            for filing_type in filing_types:
                try:
                    chunks = await self.run_single(
                        ticker=ticker,
                        filing_type=filing_type,
                        years=years,
                        indexer=indexer,
                    )
                    summary["total_filings"] += 1
                    summary["total_chunks"] += len(chunks)
                except Exception as e:
                    error_msg = f"{ticker} {filing_type}: {str(e)}"
                    logger.error(f"Ingestion error: {error_msg}")
                    summary["errors"].append(error_msg)

        logger.success(
            f"Batch ingestion complete: {summary['total_filings']} filings, "
            f"{summary['total_chunks']} chunks, {len(summary['errors'])} errors"
        )
        return summary
