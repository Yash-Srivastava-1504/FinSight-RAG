"""
FinSight RAG — Document Chunker
Implements recursive character splitting with metadata tagging.
Supports small-to-big retrieval and semantic section-aware chunking.

Uses langchain-rag skill patterns:
- RecursiveCharacterTextSplitter (chunk_size=1000, chunk_overlap=200)
- Metadata tagging per chunk
- Small child (256 tokens) linked to large parent (1024 tokens)
"""
import hashlib
from dataclasses import dataclass, field
from typing import Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter
from loguru import logger

# Min chunk size — discard artifacts
MIN_CHUNK_SIZE = 100


@dataclass
class DocumentChunk:
    """A single chunk of a filing document with full metadata."""
    chunk_id: str
    text: str
    ticker: str
    year: int
    filing_type: str
    accession_number: str
    section: str
    chunk_index: int
    char_start: int
    char_end: int
    parent_chunk_id: Optional[str] = None  # For small-to-big retrieval
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "ticker": self.ticker,
            "year": self.year,
            "filing_type": self.filing_type,
            "accession_number": self.accession_number,
            "section": self.section,
            "chunk_index": self.chunk_index,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "parent_chunk_id": self.parent_chunk_id,
            **self.metadata,
        }


class DocumentChunker:
    """
    Multi-strategy document chunker per PRD spec:
    1. Primary: RecursiveCharacterTextSplitter (1000/200)
    2. Small-to-big: child chunks (256) linked to parent (1024)
    3. Metadata tagging per chunk
    4. Minimum size filter (< 100 chars discarded)
    """

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        child_chunk_size: int = 256,
        parent_chunk_size: int = 1024,
        min_chunk_size: int = MIN_CHUNK_SIZE,
    ):
        # Primary splitter (langchain-rag skill pattern)
        self.primary_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )

        # Child splitter for small-to-big retrieval
        self.child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=child_chunk_size,
            chunk_overlap=30,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )

        # Parent splitter for large context
        self.parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=parent_chunk_size,
            chunk_overlap=100,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )

        self.min_chunk_size = min_chunk_size

    def _generate_chunk_id(
        self,
        ticker: str,
        year: int,
        filing_type: str,
        section: str,
        chunk_index: int,
    ) -> str:
        """Generate a stable, unique chunk ID."""
        base = f"{ticker}_{year}_{filing_type}_{section}_{chunk_index}"
        # Short hash suffix for uniqueness
        hash_suffix = hashlib.md5(base.encode()).hexdigest()[:8]
        return f"{ticker}_{year}_{filing_type.replace('-', '')}_{section[:10]}_chunk_{chunk_index}_{hash_suffix}"

    def chunk_filing(
        self,
        filing_meta: dict,
        parsed_content: dict,
    ) -> list[DocumentChunk]:
        """
        Chunk a parsed filing into DocumentChunks.
        
        Args:
            filing_meta: dict with ticker, year, filing_type, accession_number
            parsed_content: dict from FilingParser with 'full_text', 'sections'
        
        Returns:
            List of DocumentChunk objects (primary chunks + child chunks)
        """
        ticker = filing_meta["ticker"]
        year = filing_meta.get("year") or 0
        filing_type = filing_meta["filing_type"]
        accession_number = filing_meta["accession_number"]

        sections = parsed_content.get("sections", {})
        full_text = parsed_content.get("full_text", "")

        all_chunks: list[DocumentChunk] = []

        # Process named sections
        if sections:
            for section_name, section_text in sections.items():
                if not section_text or len(section_text) < self.min_chunk_size:
                    continue
                chunks = self._chunk_section(
                    text=section_text,
                    section=section_name,
                    ticker=ticker,
                    year=year,
                    filing_type=filing_type,
                    accession_number=accession_number,
                    base_index=len(all_chunks),
                )
                all_chunks.extend(chunks)
        
        # If no sections extracted, chunk the full text
        if not all_chunks and full_text:
            chunks = self._chunk_section(
                text=full_text,
                section="full_document",
                ticker=ticker,
                year=year,
                filing_type=filing_type,
                accession_number=accession_number,
                base_index=0,
            )
            all_chunks.extend(chunks)
        
        logger.info(
            f"Chunked {ticker} {filing_type} {year}: "
            f"{len(all_chunks)} chunks from {len(sections)} sections"
        )
        return all_chunks

    def _chunk_section(
        self,
        text: str,
        section: str,
        ticker: str,
        year: int,
        filing_type: str,
        accession_number: str,
        base_index: int = 0,
    ) -> list[DocumentChunk]:
        """
        Split a section text into primary chunks, then create child chunks
        for small-to-big retrieval.
        """
        chunks: list[DocumentChunk] = []
        
        # Primary chunks (1000/200)
        primary_texts = self.primary_splitter.split_text(text)
        
        offset = 0
        for i, chunk_text in enumerate(primary_texts):
            chunk_text = chunk_text.strip()
            if len(chunk_text) < self.min_chunk_size:
                continue

            # Calculate approximate character positions
            char_start = text.find(chunk_text, offset)
            if char_start == -1:
                char_start = offset
            char_end = char_start + len(chunk_text)
            offset = max(offset, char_start + 1)

            chunk_index = base_index + i
            chunk_id = self._generate_chunk_id(
                ticker, year, filing_type, section, chunk_index
            )

            primary_chunk = DocumentChunk(
                chunk_id=chunk_id,
                text=chunk_text,
                ticker=ticker,
                year=year,
                filing_type=filing_type,
                accession_number=accession_number,
                section=section,
                chunk_index=chunk_index,
                char_start=char_start,
                char_end=char_end,
                parent_chunk_id=None,
                metadata={"chunk_type": "primary"},
            )
            chunks.append(primary_chunk)

            # Generate child chunks (256 tokens) linked to parent
            child_texts = self.child_splitter.split_text(chunk_text)
            for j, child_text in enumerate(child_texts):
                child_text = child_text.strip()
                if len(child_text) < self.min_chunk_size:
                    continue
                
                child_id = f"{chunk_id}_child_{j}"
                child_char_start = chunk_text.find(child_text)
                if child_char_start != -1:
                    child_char_start += char_start

                child_chunk = DocumentChunk(
                    chunk_id=child_id,
                    text=child_text,
                    ticker=ticker,
                    year=year,
                    filing_type=filing_type,
                    accession_number=accession_number,
                    section=section,
                    chunk_index=chunk_index * 100 + j,
                    char_start=child_char_start if child_char_start != -1 else char_start,
                    char_end=char_end,
                    parent_chunk_id=chunk_id,
                    metadata={"chunk_type": "child"},
                )
                chunks.append(child_chunk)

        return chunks
