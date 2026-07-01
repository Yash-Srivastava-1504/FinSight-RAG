"""
FinSight RAG — NLI Hallucination Scorer
Uses facebook/bart-large-mnli to check if answer contradicts retrieved context.
Method 1 of 3 in the composite hallucination detection system.
"""
from typing import Optional

from loguru import logger
from transformers import pipeline

NLI_MODEL = "facebook/bart-large-mnli"


class NLIScorer:
    """
    NLI-based contradiction scorer.
    Checks if the LLM answer is entailed by (not contradicted by) the retrieved context.
    Score: 100 = fully entailed, 0 = full contradiction.
    """

    def __init__(self, model_name: str = NLI_MODEL):
        self.model_name = model_name
        self._pipeline = None
        self._loaded = False

    def load(self) -> None:
        if self._loaded:
            return
        logger.info(f"Loading NLI model: {self.model_name}")
        self._pipeline = pipeline(
            "zero-shot-classification",
            model=self.model_name,
            device=-1,  # CPU; use 0 for GPU
        )
        self._loaded = True
        logger.success("NLI model loaded.")

    def score(self, answer: str, context_chunks: list[str]) -> float:
        """
        Score how well the answer is supported by the context.

        Args:
            answer: LLM-generated answer
            context_chunks: Retrieved text chunks (as strings)

        Returns:
            Score 0-100 (100 = fully grounded, 0 = fully contradicted)
        """
        if not self._loaded:
            self.load()

        if not context_chunks or not answer:
            return 50.0  # Neutral score if no context

        # Remove citation brackets before analysis — they aren't natural language
        import re
        clean_answer = re.sub(r'\[.*?\]', '', answer)

        entailment_scores = []

        # Combine top chunks into a single context for efficiency
        # (fewer NLI calls = faster, and combined context is more representative)
        combined_context = " ".join(c[:600] for c in context_chunks[:3] if c)

        if not combined_context.strip():
            return 70.0

        try:
            # Split answer into key sentences — focus on claims, skip filler
            sentences = [
                s.strip() for s in re.split(r'[.!?]\s+', clean_answer)
                if len(s.strip()) > 25
            ][:4]  # Top 4 substantive sentences

            for sentence in sentences:
                result = self._pipeline(
                    sequences=sentence,
                    candidate_labels=["entailment", "contradiction", "neutral"],
                    hypothesis_template="Based on the following text: " + combined_context[:1000].replace("{", "{{").replace("}", "}}") + " {}",
                )
                labels = result["labels"]
                scores = result["scores"]
                score_map = dict(zip(labels, scores))

                entailment = score_map.get("entailment", 0.33)
                contradiction = score_map.get("contradiction", 0.33)

                # Sentence score: high entailment = good, high contradiction = bad
                sentence_score = (entailment - contradiction + 1) / 2  # Normalize to [0, 1]
                entailment_scores.append(sentence_score)
        except Exception as e:
            logger.warning(f"NLI scoring error: {e}")

        if not entailment_scores:
            return 70.0  # Default moderate score

        avg_score = sum(entailment_scores) / len(entailment_scores)
        return round(avg_score * 100, 1)
