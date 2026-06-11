"""
FinSight RAG — Unit Tests: Chunker
"""
import pytest
from ingestion.chunker import DocumentChunker, DocumentChunk


@pytest.fixture
def chunker():
    return DocumentChunker(chunk_size=500, chunk_overlap=50)


@pytest.fixture
def sample_filing_meta():
    return {
        "ticker": "AAPL",
        "year": 2023,
        "filing_type": "10-K",
        "accession_number": "0000320193-23-000106",
    }


def test_chunk_filing_with_sections(chunker, sample_filing_meta):
    """Test that chunker produces chunks from section content."""
    parsed = {
        "full_text": "Full document text " * 200,
        "sections": {
            "item_7_mda": "Management discussion and analysis. " * 100,
            "item_1a_risk_factors": "Risk factors section. " * 50,
        },
        "tables": [],
    }
    chunks = chunker.chunk_filing(sample_filing_meta, parsed)
    assert len(chunks) > 0
    assert all(isinstance(c, DocumentChunk) for c in chunks)
    # Check metadata
    for chunk in chunks:
        if chunk.metadata.get("chunk_type") == "primary":
            assert chunk.ticker == "AAPL"
            assert chunk.year == 2023
            assert chunk.filing_type == "10-K"


def test_minimum_chunk_size_filter(chunker, sample_filing_meta):
    """Chunks shorter than MIN_CHUNK_SIZE should be discarded."""
    parsed = {
        "full_text": "Short.",
        "sections": {"item_7_mda": "Too short."},
        "tables": [],
    }
    chunks = chunker.chunk_filing(sample_filing_meta, parsed)
    # All chunks should meet minimum size
    primary_chunks = [c for c in chunks if c.metadata.get("chunk_type") == "primary"]
    for chunk in primary_chunks:
        assert len(chunk.text) >= chunker.min_chunk_size


def test_chunk_id_uniqueness(chunker, sample_filing_meta):
    """Chunk IDs must be unique."""
    parsed = {
        "full_text": "Test " * 500,
        "sections": {"item_7_mda": "MDA section content. " * 200},
        "tables": [],
    }
    chunks = chunker.chunk_filing(sample_filing_meta, parsed)
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids)), "Chunk IDs must be unique"


def test_child_chunks_have_parent_id(chunker, sample_filing_meta):
    """Child chunks should reference their parent chunk ID."""
    parsed = {
        "full_text": "",
        "sections": {"item_7_mda": "Content for chunking. " * 100},
        "tables": [],
    }
    chunks = chunker.chunk_filing(sample_filing_meta, parsed)
    child_chunks = [c for c in chunks if c.metadata.get("chunk_type") == "child"]
    for child in child_chunks:
        assert child.parent_chunk_id is not None
