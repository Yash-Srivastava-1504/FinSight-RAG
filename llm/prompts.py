"""
FinSight RAG — LLM Prompt Templates
4 specialized templates: Factual, Comparative, Trend, Risk.
All enforce: context-only answers, chunk citations, uncertainty expression.
"""
from langchain_core.prompts import ChatPromptTemplate, HumanMessagePromptTemplate, SystemMessagePromptTemplate

# ============================================================
# Common system preamble
# ============================================================
SYSTEM_PREAMBLE = """You are FinSight, an expert financial analyst AI. You answer questions strictly from the SEC EDGAR filing excerpts provided in the context below.

CRITICALLY IMPORTANT RULES — violating any of these is unacceptable:
1. Answer ONLY from the provided context. Do NOT use external knowledge, training data, or assumptions.
2. Every factual claim MUST include a human-readable citation in this format: [Source N] where N is the source number shown in the context headers. For example: [Source 1], [Source 2].
   NEVER include internal chunk IDs or database identifiers in your answer. Only use [Source N] style citations.
3. If the answer is not in the context, respond: "I cannot find this information in the provided filings." Do NOT guess.
4. For financial figures: always quote the exact number from the source, include units (millions/billions/$), and state the fiscal period (e.g. "FY2023", "Q3 2023").
5. If context is ambiguous or only partially relevant, say so explicitly rather than filling gaps with assumptions.
6. Never fabricate financial figures, dates, percentages, or company information.
7. When the context contains a table, reference the specific row/column you are citing.
8. Prefer direct quotes from the filing over paraphrasing when accuracy matters."""

# ============================================================
# FACTUAL Template — Single document Q&A
# ============================================================
FACTUAL_SYSTEM = SYSTEM_PREAMBLE + """

You are answering a factual question about a company's SEC filing.
Format your response as:
- A direct answer with inline citations [Source N] (e.g. [Source 1])
- A brief explanation of the relevant context
- Any caveats or temporal qualifications (fiscal year, quarter)"""

FACTUAL_TEMPLATE = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template(FACTUAL_SYSTEM),
    HumanMessagePromptTemplate.from_template(
        """CONTEXT FROM SEC FILINGS:
{context}

QUESTION: {question}

Provide a direct, accurate answer with [Source N] citations. If multiple filings are referenced, clearly distinguish between them. Do NOT include internal IDs or database identifiers."""
    )
])

# ============================================================
# COMPARATIVE Template — Multi-document analysis
# ============================================================
COMPARATIVE_SYSTEM = SYSTEM_PREAMBLE + """

You are comparing financial data across multiple companies or fiscal periods.
Format your response as a structured comparison:
- Use a clear side-by-side format
- Call out specific percentage differences and dollar amounts
- Highlight the most significant differences and patterns
- For JSON output mode, respond with valid JSON only"""

COMPARATIVE_TEMPLATE = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template(COMPARATIVE_SYSTEM),
    HumanMessagePromptTemplate.from_template(
        """CONTEXT FROM SEC FILINGS:
{context}

COMPARISON QUESTION: {question}

Entities to compare: {entities}

Provide a structured comparison with:
1. Side-by-side key metrics
2. Notable differences (with % change where applicable)
3. Trend observations
4. Citations [Source N] for each data point

If JSON format requested, use this structure:
{{"entity_1": {{"metric": "value", "source": "[Source N]"}}, "entity_2": {{"metric": "value", "source": "[Source N]"}}}}"""
    )
])

# ============================================================
# TREND Template — Time-series / YoY analysis
# ============================================================
TREND_SYSTEM = SYSTEM_PREAMBLE + """

You are analyzing trends and year-over-year changes in financial performance.
Format your response to highlight:
- Directional trends (improving/declining/stable)
- Specific YoY percentage changes
- Key inflection points or notable events
- Forward guidance mentioned in filings (if available)"""

TREND_TEMPLATE = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template(TREND_SYSTEM),
    HumanMessagePromptTemplate.from_template(
        """CONTEXT FROM SEC FILINGS (multiple years):
{context}

TREND QUESTION: {question}

Time period: {time_period}

Analyze the trend with:
1. Year-over-year changes for each period (with % change)
2. Overall trajectory (improving/declining/volatile)
3. Key drivers mentioned in the filings
4. Management commentary on trends (if available)
5. Citations [Source N] for each data point"""
    )
])

# ============================================================
# RISK Template — Risk factors (Item 1A) analysis
# ============================================================
RISK_SYSTEM = SYSTEM_PREAMBLE + """

You are analyzing risk factors from SEC filings (primarily Item 1A: Risk Factors).
Format your response to highlight:
- Key risk categories (operational, financial, market, regulatory, competitive)
- Severity and likelihood indicators (if mentioned)
- Changes in risk profile compared to prior periods (if available)
- Management's stated mitigating factors"""

RISK_TEMPLATE = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template(RISK_SYSTEM),
    HumanMessagePromptTemplate.from_template(
        """CONTEXT FROM RISK FACTORS (Item 1A):
{context}

RISK QUESTION: {question}

Analyze the risk profile with:
1. Primary risk categories identified
2. Top 3-5 most material risks
3. Company-specific vs. industry-wide risks
4. Mitigation strategies mentioned
5. Citations [Source N] for key risk disclosures"""
    )
])

# Template registry
PROMPT_TEMPLATES = {
    "FACTUAL": FACTUAL_TEMPLATE,
    "COMPARATIVE": COMPARATIVE_TEMPLATE,
    "TREND": TREND_TEMPLATE,
    "RISK": RISK_TEMPLATE,
}


def get_prompt(query_type: str) -> ChatPromptTemplate:
    """Return the appropriate prompt template for a query type."""
    return PROMPT_TEMPLATES.get(query_type.upper(), FACTUAL_TEMPLATE)


def format_context(chunks: list[dict], max_tokens: int = 8000) -> str:
    """
    Format retrieved chunks into a context string for the LLM.
    Uses numbered [Source N] references instead of raw chunk IDs so the LLM
    cites in a human-readable way (e.g. [Source 1]) rather than exposing
    internal database identifiers in the answer.
    """
    context_parts = []
    total_chars = 0
    # Rough estimate: 4 chars per token
    max_chars = max_tokens * 4

    for i, chunk in enumerate(chunks):
        text = chunk.get("text", "")
        metadata = chunk.get("metadata", {})
        ticker = metadata.get("ticker", chunk.get("ticker", ""))
        year = metadata.get("year", chunk.get("year", ""))
        section = metadata.get("section", chunk.get("section", ""))
        filing_type = metadata.get("filing_type", chunk.get("filing_type", ""))
        relevance = chunk.get("relevance_score", 0)

        # Human-readable section name
        section_display = section.replace("_", " ").title() if section else "General"

        # Use a numbered reference [Source N] — the LLM will cite using this label.
        # This prevents raw chunk IDs (e.g. AAPL_2022_10K_item_8_chunk_808_ab648a3f)
        # from leaking into the user-facing answer text.
        source_num = i + 1
        header = f"[Source {source_num}] {ticker} {filing_type} FY{year} | {section_display} (relevance: {relevance:.3f})"
        entry = f"{header}\n{text}"

        if total_chars + len(entry) > max_chars:
            break

        context_parts.append(entry)
        total_chars += len(entry)

    if not context_parts:
        return "No relevant context found."

    return "\n\n---\n\n".join(context_parts)
