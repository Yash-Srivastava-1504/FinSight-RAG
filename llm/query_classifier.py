"""
FinSight RAG — Query Classifier
Zero-shot LLM classification into: FACTUAL, COMPARATIVE, TREND, RISK.
Also extracts entities: tickers, company names, fiscal years, metrics.
"""
import os
import re
from dataclasses import dataclass, field
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage
from loguru import logger

from .llm_client import get_llm

# Current known companies (expandable)
KNOWN_TICKERS = {
    "AAPL": "Apple", "MSFT": "Microsoft", "JPM": "JPMorgan Chase",
    "GS": "Goldman Sachs", "BAC": "Bank of America", "AMZN": "Amazon",
    "GOOGL": "Alphabet", "META": "Meta", "NVDA": "NVIDIA", "TSLA": "Tesla",
    "BRK": "Berkshire Hathaway", "V": "Visa", "MA": "Mastercard",
    "JNJ": "Johnson & Johnson", "WMT": "Walmart", "XOM": "ExxonMobil",
}

COMPANY_TO_TICKER = {v.lower(): k for k, v in KNOWN_TICKERS.items()}

# Financial metrics keywords
FINANCIAL_METRICS = [
    "revenue", "earnings", "income", "profit", "margin", "eps", "ebitda",
    "cash flow", "debt", "equity", "assets", "liabilities", "dividend",
    "return", "growth", "guidance", "risk", "capital", "leverage",
]

@dataclass
class QueryClassification:
    """Result of query classification."""
    query_type: str  # FACTUAL, COMPARATIVE, TREND, RISK
    tickers: list[str] = field(default_factory=list)
    company_names: list[str] = field(default_factory=list)
    years: list[int] = field(default_factory=list)
    metrics: list[str] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)
    is_comparison: bool = False
    time_period: str = ""


class QueryClassifier:
    """
    Classifies financial queries and extracts entities.
    Uses rule-based pre-classification + LLM zero-shot for complex cases.
    """

    def __init__(self, use_llm: bool = True):
        self.use_llm = use_llm
        self._llm = None

    def _get_llm(self):
        if self._llm is None:
            self._llm = get_llm()
        return self._llm

    def classify(self, query: str, override_type: Optional[str] = None) -> QueryClassification:
        """
        Classify a user query and extract all entities.
        """
        if override_type:
            query_type = override_type.upper()
        else:
            query_type = self._rule_based_classify(query)
            # For complex cases, use LLM
            if query_type == "UNKNOWN" and self.use_llm:
                query_type = self._llm_classify(query)

        tickers, companies = self._extract_companies(query)
        years = self._extract_years(query)
        metrics = self._extract_metrics(query)
        is_comparison = len(tickers) > 1 or len(companies) > 1 or query_type == "COMPARATIVE"
        time_period = self._extract_time_period(query, years)

        result = QueryClassification(
            query_type=query_type,
            tickers=tickers,
            company_names=companies,
            years=years,
            metrics=metrics,
            entities=list(set(tickers + companies)),
            is_comparison=is_comparison,
            time_period=time_period,
        )
        logger.info(
            f"Query classified: type={result.query_type}, tickers={result.tickers}, "
            f"years={result.years}, comparison={result.is_comparison}"
        )
        return result

    def _rule_based_classify(self, query: str) -> str:
        """Fast rule-based classification."""
        q_lower = query.lower()

        # Comparison keywords
        if any(kw in q_lower for kw in ["compare", "comparison", "versus", "vs", "between", "difference"]):
            return "COMPARATIVE"

        # Trend keywords
        if any(kw in q_lower for kw in ["trend", "over time", "year over year", "yoy", "growing", "declined", "historically", "from 20"]):
            return "TREND"

        # Risk keywords
        if any(kw in q_lower for kw in ["risk", "risks", "risk factor", "concern", "threat", "challenge", "uncertainty"]):
            return "RISK"

        # Factual keywords
        if any(kw in q_lower for kw in ["what was", "what is", "how much", "what were", "revenue", "earnings", "eps"]):
            return "FACTUAL"

        return "FACTUAL"  # Default

    def _llm_classify(self, query: str) -> str:
        """LLM-based classification for ambiguous queries."""
        try:
            llm = self._get_llm()
            response = llm.invoke([
                SystemMessage(content="Classify the financial query into exactly one of: FACTUAL, COMPARATIVE, TREND, RISK. Reply with only the classification word."),
                HumanMessage(content=f"Query: {query}"),
            ])
            classification = response.content.strip().upper()
            if classification in ["FACTUAL", "COMPARATIVE", "TREND", "RISK"]:
                return classification
        except Exception as e:
            logger.warning(f"LLM classification failed: {e}")
        return "FACTUAL"

    def _extract_companies(self, query: str) -> tuple[list[str], list[str]]:
        """Extract ticker symbols and company names from query."""
        tickers = []
        companies = []
        q_upper = query.upper()
        q_lower = query.lower()

        # Match ticker symbols (2-5 uppercase letters, possibly in context)
        potential_tickers = re.findall(r'\b([A-Z]{2,5})\b', q_upper)
        for ticker in potential_tickers:
            if ticker in KNOWN_TICKERS:
                tickers.append(ticker)

        # Match company names
        for company_lower, ticker in COMPANY_TO_TICKER.items():
            if company_lower in q_lower and ticker not in tickers:
                tickers.append(ticker)
                companies.append(KNOWN_TICKERS[ticker])

        return list(dict.fromkeys(tickers)), list(dict.fromkeys(companies))  # Dedupe preserving order

    def _extract_years(self, query: str) -> list[int]:
        """Extract fiscal years from query."""
        year_pattern = re.compile(r'\b(20\d{2})\b')
        years = [int(y) for y in year_pattern.findall(query)]
        return sorted(set(years))

    def _extract_metrics(self, query: str) -> list[str]:
        """Extract financial metrics mentioned in the query."""
        q_lower = query.lower()
        return [m for m in FINANCIAL_METRICS if m in q_lower]

    def _extract_time_period(self, query: str, years: list[int]) -> str:
        """Build a human-readable time period string."""
        if not years:
            return ""
        if len(years) == 1:
            return str(years[0])
        return f"{min(years)}-{max(years)}"
