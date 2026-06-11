"""
FinSight RAG — Uploaded Document Parser
Parses user-uploaded files (PDF, TXT, HTML, CSV) into clean text.
Reuses the same chunking pipeline as SEC filings.
"""
import re
from io import BytesIO
from pathlib import Path
from typing import Optional

from loguru import logger


class UploadedDocumentParser:
    """
    Parses uploaded documents into structured text suitable for chunking.
    Supports PDF, TXT, HTML, and CSV formats.
    """

    SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".html", ".htm", ".csv"}

    def parse(self, file_bytes: bytes, filename: str) -> dict:
        """
        Parse an uploaded file into structured content.

        Args:
            file_bytes: Raw file content as bytes
            filename: Original filename (used to detect format)

        Returns:
            dict with 'full_text', 'sections', 'tables', 'doc_name'
        """
        ext = Path(filename).suffix.lower()

        if ext not in self.SUPPORTED_EXTENSIONS:
            logger.warning(f"Unsupported file type: {ext}")
            return {"full_text": "", "sections": {}, "tables": [], "doc_name": filename}

        try:
            if ext == ".pdf":
                text, tables = self._parse_pdf(file_bytes)
            elif ext in (".html", ".htm"):
                text, tables = self._parse_html(file_bytes)
            elif ext == ".csv":
                text, tables = self._parse_csv(file_bytes)
            else:  # .txt
                text, tables = self._parse_text(file_bytes)
        except Exception as e:
            logger.error(f"Failed to parse uploaded file '{filename}': {e}")
            return {"full_text": "", "sections": {}, "tables": [], "doc_name": filename}

        # Clean up whitespace
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r" {2,}", " ", text)
        text = text.strip()

        if not text:
            logger.warning(f"Empty content after parsing: {filename}")

        return {
            "full_text": text,
            "sections": self._extract_headings(text),
            "tables": tables,
            "doc_name": filename,
        }

    def _parse_pdf(self, file_bytes: bytes) -> tuple[str, list]:
        """Extract text from PDF using pdfplumber."""
        import pdfplumber

        pages_text = []
        tables = []

        with pdfplumber.open(BytesIO(file_bytes)) as pdf:
            for i, page in enumerate(pdf.pages):
                # Extract text
                page_text = page.extract_text()
                if page_text:
                    pages_text.append(page_text)

                # Extract tables
                for table in page.extract_tables():
                    if table:
                        # Convert to markdown
                        md_rows = []
                        for j, row in enumerate(table):
                            cells = [str(c or "").strip() for c in row]
                            md_rows.append("| " + " | ".join(cells) + " |")
                            if j == 0:
                                md_rows.append("| " + " | ".join(["---"] * len(cells)) + " |")
                        tables.append({
                            "table_index": len(tables),
                            "page": i + 1,
                            "markdown": "\n".join(md_rows),
                            "rows": table,
                        })

        full_text = "\n\n".join(pages_text)

        # Append tables as markdown at their approximate positions
        if tables:
            full_text += "\n\n--- TABLES ---\n\n"
            for t in tables:
                full_text += f"\n[Table from page {t['page']}]\n{t['markdown']}\n\n"

        return full_text, tables

    def _parse_html(self, file_bytes: bytes) -> tuple[str, list]:
        """Extract text from HTML using BeautifulSoup."""
        from bs4 import BeautifulSoup

        try:
            html_text = file_bytes.decode("utf-8")
        except UnicodeDecodeError:
            html_text = file_bytes.decode("latin-1")

        soup = BeautifulSoup(html_text, "lxml")

        # Remove script/style
        for tag in soup.find_all(["script", "style", "nav", "footer", "header"]):
            tag.decompose()

        # Extract tables
        tables = []
        for i, table in enumerate(soup.find_all("table")):
            rows = []
            for tr in table.find_all("tr"):
                cells = [td.get_text(strip=True) for td in tr.find_all(["td", "th"])]
                if any(cells):
                    rows.append(cells)
            if rows:
                tables.append({"table_index": i, "rows": rows})

        text = soup.get_text(separator="\n", strip=True)
        return text, tables

    def _parse_csv(self, file_bytes: bytes) -> tuple[str, list]:
        """Parse CSV into markdown table + text."""
        import csv
        from io import StringIO

        try:
            content = file_bytes.decode("utf-8")
        except UnicodeDecodeError:
            content = file_bytes.decode("latin-1")

        reader = csv.reader(StringIO(content))
        rows = list(reader)

        if not rows:
            return "", []

        # Build markdown table
        md_rows = []
        for i, row in enumerate(rows):
            md_rows.append("| " + " | ".join(row) + " |")
            if i == 0:
                md_rows.append("| " + " | ".join(["---"] * len(row)) + " |")

        md_table = "\n".join(md_rows)
        tables = [{"table_index": 0, "rows": rows, "markdown": md_table}]

        return md_table, tables

    def _parse_text(self, file_bytes: bytes) -> tuple[str, list]:
        """Parse plain text file."""
        try:
            text = file_bytes.decode("utf-8")
        except UnicodeDecodeError:
            text = file_bytes.decode("latin-1")
        return text, []

    def _extract_headings(self, text: str) -> dict[str, str]:
        """
        Extract section-like headings from the document.
        Looks for patterns like all-caps lines, numbered sections, or markdown-style headers.
        """
        sections = {}

        # Match common heading patterns
        heading_patterns = [
            # ALL CAPS LINE (at least 3 words) — common in financial docs
            re.compile(r'^([A-Z][A-Z\s,&\-]{10,})$', re.MULTILINE),
            # Numbered sections: "1. Introduction", "Section 2: Analysis"
            re.compile(r'^(?:section\s+)?\d+[.\s:]+\s*(.+)$', re.MULTILINE | re.IGNORECASE),
            # Markdown headers
            re.compile(r'^#{1,3}\s+(.+)$', re.MULTILINE),
        ]

        all_headings = []
        for pattern in heading_patterns:
            for match in pattern.finditer(text):
                heading = match.group(1).strip() if match.lastindex else match.group(0).strip()
                if 5 < len(heading) < 100:  # Reasonable heading length
                    all_headings.append((match.start(), heading))

        # Sort by position and extract text between headings
        all_headings.sort(key=lambda x: x[0])
        for i, (start, heading) in enumerate(all_headings):
            next_start = all_headings[i + 1][0] if i + 1 < len(all_headings) else len(text)
            section_text = text[start:next_start].strip()
            section_key = re.sub(r'[^a-z0-9]+', '_', heading.lower()).strip('_')[:40]
            if section_key and len(section_text) > 100:
                sections[section_key] = section_text

        return sections
