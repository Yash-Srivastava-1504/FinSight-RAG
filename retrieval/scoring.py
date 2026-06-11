"""
FinSight RAG — Financial Scoring & Boosting
Applies financial keyword boosting and recency scoring to retrieval results.
Also applies section priority multipliers per PRD spec.
"""
import math
import re
from datetime import datetime
from typing import Optional

# Financial keywords that get score boost
FINANCIAL_KEYWORDS = {
    "revenue", "net income", "earnings", "eps", "ebitda", "ebit",
    "operating income", "gross margin", "gross profit", "net margin",
    "total assets", "total liabilities", "equity", "cash flow",
    "free cash flow", "capex", "dividends", "shares outstanding",
    "market cap", "p/e ratio", "debt", "leverage", "liquidity",
    "working capital", "return on equity", "roe", "roa", "guidance",
    "outlook", "revenue growth", "profit margin", "cost of revenue",
}

# Section priority multipliers per PRD (MD&A and Financial Statements are highest value)
SECTION_MULTIPLIERS = {
    "item_7_mda": 1.20,
    "item_8_financials": 1.20,
    "item_7a_market_risk": 1.10,
    "item_1a_risk_factors": 1.10,
    "item_1_business": 1.05,
    "item_2_properties": 1.0,
    "item_5_market": 1.05,
    "item_6_selected": 1.10,
    "item_3_legal": 1.0,
    "item_1b_unresolved": 1.0,
    "item_9_disagreements": 0.95,
    "full_document": 0.90,
}

# Recency decay constant (days)
RECENCY_HALF_LIFE = 365  # 1 year half-life


def compute_keyword_boost(query: str, chunk_text: str) -> float:
    """
    Compute keyword boost: score increases when financial terms from query
    appear in the chunk text.
    """
    query_lower = query.lower()
    text_lower = chunk_text.lower()

    # Find which financial keywords appear in the query
    query_keywords = {kw for kw in FINANCIAL_KEYWORDS if kw in query_lower}
    if not query_keywords:
        return 1.0  # No boost

    # Count how many of these appear in the chunk too
    matches = sum(1 for kw in query_keywords if kw in text_lower)
    boost = 1.0 + (0.1 * matches)  # Up to 0.5 boost for 5+ matches
    return min(boost, 1.5)  # Cap at 1.5x


def compute_recency_score(filing_year: int, current_year: int = None) -> float:
    """
    Compute recency score using exponential decay.
    More recent filings score higher when relevance is equal.
    Returns value in [0.5, 1.0].
    """
    if current_year is None:
        current_year = datetime.now().year

    age_years = max(0, current_year - filing_year)
    # Exponential decay: score = e^(-age / half_life)
    # Normalized so current year = 1.0
    decay = math.exp(-age_years / 3.0)  # 3-year half-life
    return max(0.5, decay)  # Minimum 0.5 to not completely penalize old filings


def compute_section_multiplier(section: str) -> float:
    """Return section priority multiplier."""
    return SECTION_MULTIPLIERS.get(section, 1.0)


def apply_all_boosts(
    results: list[dict],
    query: str,
    current_year: Optional[int] = None,
) -> list[dict]:
    """
    Apply all scoring adjustments: keyword boost + recency + section priority.
    Modifies relevance_score in-place.
    """
    for result in results:
        base_score = result.get("relevance_score", result.get("cross_encoder_score", 0.5))

        # Keyword boost
        keyword_boost = compute_keyword_boost(query, result.get("text", ""))

        # Recency score
        year = int(result.get("metadata", {}).get("year", 0) or result.get("year", 0) or 0)
        recency = compute_recency_score(year, current_year) if year else 1.0

        # Section multiplier
        section = result.get("metadata", {}).get("section", "") or result.get("section", "")
        section_mult = compute_section_multiplier(section)

        # Final boosted score
        result["relevance_score"] = base_score * keyword_boost * recency * section_mult
        result["score_breakdown"] = {
            "base": base_score,
            "keyword_boost": keyword_boost,
            "recency": recency,
            "section_mult": section_mult,
        }

    # Re-sort by boosted relevance
    results.sort(key=lambda x: x["relevance_score"], reverse=True)
    return results
