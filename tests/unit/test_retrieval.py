"""
FinSight RAG — Unit Tests: RRF Fusion & Scoring
"""
import pytest
from retrieval.rrf_fusion import reciprocal_rank_fusion
from retrieval.scoring import (
    compute_keyword_boost, compute_recency_score,
    compute_section_multiplier, apply_all_boosts,
)


def make_chunks(n: int, prefix: str = "chunk") -> list[dict]:
    return [
        {"chunk_id": f"{prefix}_{i}", "text": f"Financial text {i}", "relevance_score": 1.0 / (i + 1)}
        for i in range(n)
    ]


class TestRRFFusion:
    def test_merged_results_deduped(self):
        dense = make_chunks(5, prefix="a")
        sparse = make_chunks(5, prefix="b")
        result = reciprocal_rank_fusion(dense, sparse, alpha=0.7, top_k=10)
        # All 10 unique, no duplicates
        ids = [r["chunk_id"] for r in result]
        assert len(ids) == len(set(ids))

    def test_overlapping_results_combined(self):
        shared = make_chunks(3, prefix="shared")
        dense = shared + make_chunks(2, prefix="dense_only")
        sparse = shared + make_chunks(2, prefix="sparse_only")
        result = reciprocal_rank_fusion(dense, sparse, alpha=0.7)
        # Shared chunks should have higher RRF scores
        shared_scores = [r["rrf_score"] for r in result if r["chunk_id"].startswith("shared")]
        dense_only_scores = [r["rrf_score"] for r in result if r["chunk_id"].startswith("dense_only")]
        assert all(s > d for s in shared_scores for d in dense_only_scores)

    def test_empty_sparse_uses_dense(self):
        dense = make_chunks(5)
        result = reciprocal_rank_fusion(dense, [], alpha=0.7)
        assert len(result) == len(dense)

    def test_alpha_weighting(self):
        dense = [{"chunk_id": "d1", "text": "dense", "relevance_score": 1.0}]
        sparse = [{"chunk_id": "s1", "text": "sparse", "relevance_score": 1.0}]
        result_high_dense = reciprocal_rank_fusion(dense, sparse, alpha=0.9)
        result_high_sparse = reciprocal_rank_fusion(dense, sparse, alpha=0.1)
        dense_scores_high = {r["chunk_id"]: r["rrf_score"] for r in result_high_dense}
        dense_scores_low = {r["chunk_id"]: r["rrf_score"] for r in result_high_sparse}
        assert dense_scores_high["d1"] > dense_scores_low["d1"]


class TestScoring:
    def test_keyword_boost_financial_terms(self):
        query = "What was the total revenue and net income?"
        text = "The company reported total revenue of $100 billion and net income guidance."
        boost = compute_keyword_boost(query, text)
        assert boost > 1.0

    def test_keyword_boost_no_match(self):
        query = "Hello world"
        text = "Generic text without financial terms"
        boost = compute_keyword_boost(query, text)
        assert boost == 1.0

    def test_recency_current_year(self):
        score = compute_recency_score(2024, current_year=2024)
        assert score == 1.0

    def test_recency_old_filing(self):
        score = compute_recency_score(2015, current_year=2024)
        assert score < 0.7  # Should be significantly decayed

    def test_section_multiplier_mda(self):
        mult = compute_section_multiplier("item_7_mda")
        assert mult == 1.15

    def test_apply_all_boosts_sorts_descending(self):
        chunks = [
            {"chunk_id": "c1", "relevance_score": 0.5, "text": "revenue income", 
             "metadata": {"year": "2023", "section": "item_7_mda"}},
            {"chunk_id": "c2", "relevance_score": 0.5, "text": "generic text",
             "metadata": {"year": "2020", "section": "full_document"}},
        ]
        result = apply_all_boosts(chunks, "What was the revenue?", current_year=2024)
        assert result[0]["relevance_score"] >= result[1]["relevance_score"]
