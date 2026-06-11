"""
FinSight RAG — Self-Consistency Checker
Generates 3 responses at temperature=0.7 and checks semantic agreement.
Method 2 of 3 in the composite hallucination detection system.
"""
from sentence_transformers import SentenceTransformer
import numpy as np
from loguru import logger
from llm.llm_client import get_llm
from langchain_core.messages import HumanMessage, SystemMessage

CONSISTENCY_THRESHOLD = 0.85  # cosine similarity threshold for consistency


class ConsistencyChecker:
    """
    Self-consistency checker: generates N responses and measures their similarity.
    High cosine similarity (>0.85) indicates the LLM is confident = low hallucination risk.
    """

    def __init__(self, n_samples: int = 3, threshold: float = CONSISTENCY_THRESHOLD):
        self.n_samples = n_samples
        self.threshold = threshold
        self._encoder: SentenceTransformer = None

    def _get_encoder(self) -> SentenceTransformer:
        if self._encoder is None:
            self._encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        return self._encoder

    def check(self, query: str, context: str, max_tokens: int = 500) -> float:
        """
        Generate N responses and compute their pairwise cosine similarity.
        
        Returns:
            Score 0-100 (100 = fully consistent across samples)
        """
        responses = self._generate_responses(query, context, max_tokens)

        if len(responses) < 2:
            return 70.0  # Default moderate score

        encoder = self._get_encoder()
        embeddings = encoder.encode(responses, normalize_embeddings=True)
        
        # Pairwise cosine similarities
        similarities = []
        n = len(embeddings)
        for i in range(n):
            for j in range(i + 1, n):
                sim = float(np.dot(embeddings[i], embeddings[j]))
                similarities.append(sim)

        avg_similarity = sum(similarities) / len(similarities)
        
        # Scale to 0-100: threshold = 65 score, 1.0 = 100 score
        score = min(100, max(0, (avg_similarity - 0.5) * 200))
        logger.debug(f"Self-consistency: avg_sim={avg_similarity:.3f} score={score:.1f}")
        return round(score, 1)

    def _generate_responses(self, query: str, context: str, max_tokens: int) -> list[str]:
        """Generate N responses with temperature=0.7 for consistency checking."""
        # Use a lightweight model for consistency check samples
        llm = get_llm()
        responses = []
        
        prompt_content = f"""Context: {context[:2000]}

Question: {query}

Answer briefly in 2-3 sentences."""

        for i in range(self.n_samples):
            try:
                response = llm.invoke([
                    HumanMessage(content=prompt_content)
                ])
                responses.append(response.content[:1000])
            except Exception as e:
                logger.warning(f"Consistency sample {i+1} failed: {e}")
        
        return responses
