"""
FinSight RAG — Comparison Mode
Parallel asyncio retrieval across multiple entities.
Produces structured JSON comparison output with delta calculation.
Uses python-sdk (inferencesh) for agent-based multi-doc reasoning.
"""
import asyncio
import json
import os
from typing import Optional

from loguru import logger

from .chains import FinSightChain
from .delta_calculator import calculate_deltas
from .prompts import format_context
from retrieval.hybrid_retriever import HybridRetriever


class ComparisonEngine:
    """
    Multi-entity comparison using parallel retrieval + structured LLM output.
    Supports company-vs-company and year-vs-year comparisons.
    """

    def __init__(
        self,
        retriever: HybridRetriever = None,
        chain: FinSightChain = None,
    ):
        self.retriever = retriever or HybridRetriever()
        self.chain = chain or FinSightChain()

    async def _retrieve_for_entity(
        self,
        query: str,
        ticker: str = None,
        year: int = None,
        filing_types: list[str] = None,
    ) -> tuple[str, list[dict]]:
        """Retrieve chunks for a single entity asynchronously."""
        loop = asyncio.get_event_loop()
        
        chunks = await loop.run_in_executor(
            None,
            lambda: self.retriever.retrieve(
                query=query,
                tickers=[ticker] if ticker else None,
                years=[year] if year else None,
                filing_types=filing_types,
            )
        )
        entity_key = ticker or str(year)
        return entity_key, chunks

    async def compare(
        self,
        query: str,
        tickers: list[str] = None,
        years: list[int] = None,
        filing_types: list[str] = None,
        metrics: Optional[list[str]] = None,
    ) -> dict:
        """
        Run parallel retrieval for each entity, then structured comparison.
        
        Returns:
            {
              "comparison_table": {...},  # Per-entity metrics
              "deltas": {...},            # YoY % changes
              "narrative": "...",         # LLM natural language summary
              "sources": [...]
            }
        """
        # Determine comparison axes
        if tickers and len(tickers) >= 2:
            # Company comparison — no per-entity year filter; years are applied inside retrieve()
            tasks = [
                self._retrieve_for_entity(query, ticker=ticker, filing_types=filing_types)
                for ticker in tickers
            ]
            comparison_type = "company"
        elif years and len(years) >= 2 and tickers:
            # Year-over-year for same company
            tasks = [
                self._retrieve_for_entity(query, ticker=tickers[0], year=year, filing_types=filing_types)
                for year in years
            ]
            comparison_type = "year"
        else:
            # Default: run single retrieval
            chunks = self.retriever.retrieve(query=query, tickers=tickers, years=years)
            return {"chunks": chunks, "comparison_type": "single"}

        # Execute parallel retrieval
        results = await asyncio.gather(*tasks, return_exceptions=True)

        entity_chunks: dict[str, list[dict]] = {}
        all_sources = []

        for result in results:
            if isinstance(result, Exception):
                logger.error(f"Parallel retrieval error: {result}")
                continue
            entity_key, chunks = result
            entity_chunks[entity_key] = chunks
            all_sources.extend(chunks)

        # Build combined context for LLM
        combined_context = ""
        for entity, chunks in entity_chunks.items():
            combined_context += f"\n\n=== {entity} ===\n"
            combined_context += format_context(chunks, max_tokens=3000)

        entities_list = list(entity_chunks.keys())

        # Get structured comparison from LLM
        result = self.chain.invoke(
            query=query,
            chunks=all_sources,
            query_type="COMPARATIVE",
            entities=entities_list,
        )

        # Try to extract JSON from answer
        comparison_table = self._extract_json(result["answer"])

        # Calculate numeric deltas
        deltas = calculate_deltas(comparison_table) if comparison_table else {}

        return {
            "comparison_type": comparison_type,
            "entities": entities_list,
            "comparison_table": comparison_table,
            "deltas": deltas,
            "narrative": result["answer"],
            "sources": all_sources[:10],  # Top 10 sources
            "latency_ms": result["latency_ms"],
        }

    def _extract_json(self, text: str) -> Optional[dict]:
        """Try to extract JSON object from LLM response."""
        import re
        # Look for JSON blocks
        json_match = re.search(r'\{[^{}]*\}', text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group())
            except json.JSONDecodeError:
                pass
        return None
