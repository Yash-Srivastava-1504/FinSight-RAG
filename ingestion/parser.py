"""
FinSight RAG — Document Parser
Parses SEC EDGAR HTML filings into clean text with section extraction.
Strips boilerplate, normalizes financial figures, preserves table structure.
"""
import re
from pathlib import Path
from typing import Optional

from bs4 import BeautifulSoup, Tag
from loguru import logger

# SEC EDGAR section markers (Item headings)
# Flexible patterns to handle many formatting variations:
#   "Item 1. Business", "ITEM 1 — BUSINESS", "Item 1: Business", "Item1.Business"
_SEP = r'[\s.]*(?:—|–|-|:|\.|\s)*\s*'  # Separator between item number and title

SECTION_PATTERNS = {
    "item_1_business": re.compile(
        rf"item{_SEP}1(?!\d|[a-z]){_SEP}business", re.IGNORECASE
    ),
    "item_1a_risk_factors": re.compile(
        rf"item{_SEP}1\s*a{_SEP}risk\s*factors", re.IGNORECASE
    ),
    "item_1b_unresolved": re.compile(
        rf"item{_SEP}1\s*b{_SEP}unresolved", re.IGNORECASE
    ),
    "item_2_properties": re.compile(
        rf"item{_SEP}2{_SEP}properties", re.IGNORECASE
    ),
    "item_3_legal": re.compile(
        rf"item{_SEP}3{_SEP}legal\s*proceedings", re.IGNORECASE
    ),
    "item_5_market": re.compile(
        rf"item{_SEP}5{_SEP}market\s*for", re.IGNORECASE
    ),
    "item_6_selected": re.compile(
        rf"item{_SEP}6{_SEP}(?:selected|reserved)", re.IGNORECASE
    ),
    "item_7_mda": re.compile(
        rf"item{_SEP}7(?!\s*a){_SEP}management[''\u2019s]*\s*discussion", re.IGNORECASE
    ),
    "item_7a_market_risk": re.compile(
        rf"item{_SEP}7\s*a{_SEP}quantitative", re.IGNORECASE
    ),
    "item_8_financials": re.compile(
        rf"item{_SEP}8{_SEP}financial\s*statements", re.IGNORECASE
    ),
    "item_9_disagreements": re.compile(
        rf"item{_SEP}9(?!\s*[ab]){_SEP}changes?\s*in", re.IGNORECASE
    ),
}

# Boilerplate patterns to strip
BOILERPLATE_PATTERNS = [
    re.compile(r"table\s*of\s*contents", re.IGNORECASE),
    re.compile(r"^\s*page\s*\d+\s*$", re.MULTILINE),
    re.compile(r"^\s*f-\d+\s*$", re.MULTILINE),
    re.compile(r"^\s*\d+\s*$", re.MULTILINE),
]

# Financial figure normalization — keeps original text and appends normalized form
# e.g. "$1.2 billion" → "$1.2 billion (1200000000)"
# This preserves the original for attribution verification while aiding keyword search.
FINANCIAL_PATTERNS = [
    # $1.2B → $1.2B (1200000000)
    (re.compile(r'(\$\s*[\d,]+\.?\d*\s*[Bb](?:illion)?)'), lambda m: f"{m.group(1)} ({int(float(re.sub(r'[,$]', '', re.search(r'[\\d,.]+', m.group(1)).group())) * 1_000_000_000)})"),
    # $1.2M → $1.2M (1200000)
    (re.compile(r'(\$\s*[\d,]+\.?\d*\s*[Mm](?:illion)?)'), lambda m: f"{m.group(1)} ({int(float(re.sub(r'[,$]', '', re.search(r'[\\d,.]+', m.group(1)).group())) * 1_000_000)})"),
    # $1.2T → $1.2T (1200000000000)
    (re.compile(r'(\$\s*[\d,]+\.?\d*\s*[Tt](?:rillion)?)'), lambda m: f"{m.group(1)} ({int(float(re.sub(r'[,$]', '', re.search(r'[\\d,.]+', m.group(1)).group())) * 1_000_000_000_000)})"),
]


class FilingParser:
    """
    Parses SEC EDGAR HTML filings into structured text.
    Extracts sections, normalizes financial figures, strips boilerplate.
    """

    def parse_html(self, file_path: Path) -> dict:
        """
        Parse an HTML filing file into structured content.
        Returns dict with 'full_text', 'sections', and 'tables'.
        """
        try:
            content = file_path.read_bytes()
            # Try UTF-8 first, fallback to latin-1
            try:
                html_text = content.decode("utf-8")
            except UnicodeDecodeError:
                html_text = content.decode("latin-1")
        except Exception as e:
            logger.error(f"Failed to read file {file_path}: {e}")
            return {"full_text": "", "sections": {}, "tables": []}

        return self._parse_html_content(html_text)

    def _parse_html_content(self, html_text: str) -> dict:
        """Core parsing logic."""
        soup = BeautifulSoup(html_text, "lxml")

        # Remove script, style, header, footer tags
        for tag in soup.find_all(["script", "style", "header", "footer", "nav", "ix:header"]):
            tag.decompose()

        # Remove hidden elements (common in inline XBRL)
        for tag in soup.find_all(attrs={"style": re.compile(r"display:\s*none", re.IGNORECASE)}):
            tag.decompose()

        # Extract tables as structured markdown
        tables = self._extract_tables(soup)

        # Replace tables with markdown representations in soup
        for table in soup.find_all("table"):
            md_table = self._table_to_markdown(table)
            table.replace_with(soup.new_string(f"\n\n{md_table}\n\n"))

        # Get clean text
        full_text = soup.get_text(separator="\n", strip=True)

        # Clean up excessive whitespace
        full_text = re.sub(r"\n{3,}", "\n\n", full_text)
        full_text = re.sub(r" {2,}", " ", full_text)

        # Strip boilerplate
        full_text = self._strip_boilerplate(full_text)

        # Normalize financial figures
        full_text = self._normalize_financials(full_text)

        # Language filter — English only
        if not self._is_english(full_text):
            logger.warning("Non-English document detected, skipping.")
            return {"full_text": "", "sections": {}, "tables": tables}

        # Extract sections
        sections = self._extract_sections(full_text)

        return {
            "full_text": full_text,
            "sections": sections,
            "tables": tables,
        }

    def _extract_tables(self, soup: BeautifulSoup) -> list[dict]:
        """Extract tables as list of structured dicts."""
        tables = []
        for i, table in enumerate(soup.find_all("table")):
            rows = []
            for tr in table.find_all("tr"):
                cells = [td.get_text(strip=True) for td in tr.find_all(["td", "th"])]
                if any(cells):
                    rows.append(cells)
            if rows:
                tables.append({"table_index": i, "rows": rows})
        return tables

    def _table_to_markdown(self, table: Tag) -> str:
        """Convert HTML table to markdown format."""
        rows = []
        for tr in table.find_all("tr"):
            cells = [td.get_text(strip=True).replace("|", "\\|") for td in tr.find_all(["td", "th"])]
            rows.append("| " + " | ".join(cells) + " |")

        if not rows:
            return ""

        # Insert header separator after first row
        if len(rows) > 1:
            header = rows[0]
            separator = "| " + " | ".join(["---"] * header.count("|")) + " |"
            rows.insert(1, separator)

        return "\n".join(rows)

    def _strip_boilerplate(self, text: str) -> str:
        """Remove common boilerplate patterns from filing text."""
        for pattern in BOILERPLATE_PATTERNS:
            text = pattern.sub("", text)
        return text.strip()

    def _normalize_financials(self, text: str) -> str:
        """Normalize financial figures to standard numeric format."""
        for pattern, replacement in FINANCIAL_PATTERNS:
            try:
                text = pattern.sub(replacement, text)
            except Exception:
                pass  # Skip normalization failures
        return text

    def _is_english(self, text: str, sample_size: int = 5000) -> bool:
        """
        Heuristic: check if text is primarily English.
        Uses larger sample and word-boundary matching for reliability.
        SEC EDGAR filings are virtually always English, so threshold is lenient.
        """
        sample = text[:sample_size].lower()
        # Common English function words — highly frequent in any English text
        english_words = {
            "the", "and", "or", "of", "in", "to", "a", "is", "was", "for",
            "that", "with", "are", "on", "as", "by", "this", "be", "an",
            "from", "at", "not", "have", "has", "were", "been", "which",
            "their", "its", "our", "may", "will", "can", "any", "such",
        }
        # Use word boundaries instead of space-delimited to catch start/end of text
        words_in_sample = set(re.findall(r'\b[a-z]+\b', sample))
        found = len(english_words & words_in_sample)
        # Only 2 matches needed — SEC filings are guaranteed English
        return found >= 2

    def _extract_sections(self, text: str) -> dict[str, str]:
        """
        Extract named sections from the filing text.
        Returns dict mapping section name → section text.
        """
        sections = {}
        section_names = list(SECTION_PATTERNS.keys())
        
        # Find positions of each section header
        positions = []
        for section_name, pattern in SECTION_PATTERNS.items():
            for match in pattern.finditer(text):
                positions.append((match.start(), section_name, match.end()))
        
        # Sort by position
        positions.sort(key=lambda x: x[0])

        # Extract text between consecutive section headers
        for i, (start, name, end) in enumerate(positions):
            # Text goes from end of this header to start of next header
            next_pos = positions[i + 1][0] if i + 1 < len(positions) else len(text)
            section_text = text[end:next_pos].strip()
            
            # Keep the longer version if section appears multiple times
            if name not in sections or len(section_text) > len(sections[name]):
                sections[name] = section_text

        return sections
