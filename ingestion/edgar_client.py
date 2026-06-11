"""
FinSight RAG — SEC EDGAR API Client
Fetches 10-K and 10-Q filings from SEC EDGAR full-text search API.
Handles rate limiting, retries, deduplication by accession number.
"""
import asyncio
import os
import re
import time
from pathlib import Path
from typing import Optional

import aiohttp
from loguru import logger
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

# SEC EDGAR base URLs
EDGAR_SEARCH_URL = "https://efts.sec.gov/LATEST/search-index"
EDGAR_SUBMISSIONS_URL = "https://data.sec.gov/submissions"
EDGAR_ARCHIVES_BASE = "https://www.sec.gov/Archives/edgar/data"
EDGAR_FILINGS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"

# Default user agent (required by SEC)
DEFAULT_USER_AGENT = os.getenv(
    "EDGAR_USER_AGENT",
    "FinSight-RAG/1.0 contact@example.com"
)
REQUEST_DELAY = float(os.getenv("EDGAR_REQUEST_DELAY", "1.0"))


class EdgarClient:
    """
    Async SEC EDGAR API client.
    Supports 10-K and 10-Q filings.
    """

    def __init__(
        self,
        user_agent: str = DEFAULT_USER_AGENT,
        request_delay: float = REQUEST_DELAY,
        data_dir: str = "./data/raw",
    ):
        self.user_agent = user_agent
        self.request_delay = request_delay
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._last_request_time: float = 0.0
        self._session: Optional[aiohttp.ClientSession] = None

    async def __aenter__(self):
        self._session = aiohttp.ClientSession(
            headers={
                "User-Agent": self.user_agent,
                "Accept": "application/json",
            },
            timeout=aiohttp.ClientTimeout(total=30),
        )
        return self

    async def __aexit__(self, *args):
        if self._session:
            await self._session.close()

    async def _throttle(self):
        """Enforce minimum delay between requests (SEC policy)."""
        elapsed = time.monotonic() - self._last_request_time
        if elapsed < self.request_delay:
            await asyncio.sleep(self.request_delay - elapsed)
        self._last_request_time = time.monotonic()

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((aiohttp.ClientError, asyncio.TimeoutError)),
        reraise=True,
    )
    async def _get(self, url: str, params: Optional[dict] = None) -> dict:
        """Perform an HTTP GET with throttling and retry."""
        await self._throttle()
        async with self._session.get(url, params=params) as resp:
            resp.raise_for_status()
            return await resp.json()

    async def get_cik(self, ticker: str) -> Optional[str]:
        """
        Resolve a ticker symbol to an SEC CIK number.
        Uses the EDGAR company search API.
        """
        url = "https://efts.sec.gov/LATEST/search-index"
        params = {
            "q": f'"{ticker}"',
            "dateRange": "custom",
            "forms": "10-K",
        }
        try:
            await self._throttle()
            # Use company search endpoint instead
            company_url = "https://efts.sec.gov/LATEST/search-index"
            tickers_url = "https://www.sec.gov/files/company_tickers.json"
            
            async with self._session.get(tickers_url) as resp:
                resp.raise_for_status()
                data = await resp.json()
            
            # Search for ticker (case-insensitive)
            ticker_upper = ticker.upper()
            for _, company in data.items():
                if company.get("ticker", "").upper() == ticker_upper:
                    cik = str(company["cik_str"]).zfill(10)
                    logger.info(f"Resolved {ticker} → CIK {cik}")
                    return cik
                    
            logger.warning(f"Could not resolve CIK for ticker: {ticker}")
            return None
            
        except Exception as e:
            logger.error(f"Error resolving CIK for {ticker}: {e}")
            return None

    async def get_filings_metadata(
        self,
        ticker: str,
        filing_types: list[str] = None,
        years: list[int] = None,
    ) -> list[dict]:
        """
        Fetch filing metadata for a ticker.
        Returns list of filing metadata dicts.
        """
        if filing_types is None:
            filing_types = ["10-K", "10-Q"]

        cik = await self.get_cik(ticker)
        if not cik:
            return []

        url = EDGAR_FILINGS_URL.format(cik=cik)
        try:
            data = await self._get(url)
        except Exception as e:
            logger.error(f"Error fetching filings for {ticker} (CIK={cik}): {e}")
            return []

        filings = []
        recent = data.get("filings", {}).get("recent", {})
        
        if not recent:
            return []

        forms = recent.get("form", [])
        dates = recent.get("filingDate", [])
        accessions = recent.get("accessionNumber", [])
        primary_docs = recent.get("primaryDocument", [])
        periods = recent.get("reportDate", [])

        for i, form in enumerate(forms):
            if form not in filing_types:
                continue

            filing_year = None
            period = periods[i] if i < len(periods) else ""
            if period:
                try:
                    filing_year = int(period[:4])
                except (ValueError, IndexError):
                    pass

            if years and filing_year not in years:
                continue

            accession = accessions[i] if i < len(accessions) else ""
            accession_clean = accession.replace("-", "")

            filing = {
                "ticker": ticker,
                "cik": cik,
                "filing_type": form,
                "filing_date": dates[i] if i < len(dates) else None,
                "period_of_report": period,
                "year": filing_year,
                "accession_number": accession,
                "accession_clean": accession_clean,
                "primary_document": primary_docs[i] if i < len(primary_docs) else "",
                "company_name": data.get("name", ticker),
            }
            filings.append(filing)

        logger.info(f"Found {len(filings)} {filing_types} filings for {ticker}")
        return filings

    async def download_filing(self, filing_meta: dict) -> Optional[Path]:
        """
        Download a filing's primary document and save to disk.
        Returns path to saved file or None on failure.
        """
        cik = filing_meta["cik"]
        accession_clean = filing_meta["accession_clean"]
        primary_doc = filing_meta["primary_document"]
        ticker = filing_meta["ticker"]
        year = filing_meta.get("year", "unknown")
        filing_type = filing_meta["filing_type"].replace("-", "").lower()

        # Build save path: /data/raw/{ticker}/{year}/{filing_type}/
        save_dir = self.data_dir / ticker / str(year) / filing_type
        save_dir.mkdir(parents=True, exist_ok=True)

        fname = primary_doc if primary_doc.endswith(".htm") or primary_doc.endswith(".html") else f"{accession_clean}.htm"
        save_path = save_dir / fname

        if save_path.exists():
            logger.debug(f"Filing already downloaded: {save_path}")
            return save_path

        # Construct document URL
        url = f"{EDGAR_ARCHIVES_BASE}/{int(cik)}/{accession_clean}/{primary_doc}"
        
        try:
            await self._throttle()
            async with self._session.get(url) as resp:
                resp.raise_for_status()
                content = await resp.read()
            
            save_path.write_bytes(content)
            logger.info(f"Downloaded: {ticker} {filing_type} {year} → {save_path}")
            return save_path
            
        except Exception as e:
            logger.error(f"Failed to download filing {url}: {e}")
            return None

    async def fetch_filings(
        self,
        tickers: list[str],
        filing_types: list[str] = None,
        years: list[int] = None,
    ) -> list[dict]:
        """
        Batch fetch metadata for multiple tickers.
        Returns list of all filing metadata dicts.
        """
        if filing_types is None:
            filing_types = ["10-K", "10-Q"]
            
        all_filings = []
        for ticker in tickers:
            logger.info(f"Fetching filings metadata for {ticker}...")
            filings = await self.get_filings_metadata(
                ticker=ticker,
                filing_types=filing_types,
                years=years,
            )
            all_filings.extend(filings)
        
        return all_filings
