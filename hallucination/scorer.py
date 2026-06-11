"""
FinSight RAG — Source Attribution Verifier
Verifies that all numeric claims in the answer appear in cited source chunks.
Method 3 of 3 in the composite hallucination detection system.
"""
import re
from loguru import logger


class AttributionVerifier:
    """
    Verifies source attribution: numeric facts in answer must exist in cited chunks.
    Uses fuzzy number matching to handle format variations ($383,285 vs 383.3 billion).
    """

    # Pattern for financial figures — more comprehensive
    NUMBER_PATTERN = re.compile(
        r'\$?\s*\d[\d,]*(?:\.\d+)?\s*(?:[BMTKbmtk](?:illion|rillion)?|percent|%|million|billion|trillion)?',
        re.IGNORECASE
    )

    def verify(self, answer: str, source_chunks: list[dict]) -> float:
        """
        Verify that numeric claims in the answer are traceable to source chunks.

        Returns:
            Score 0-100 (100 = all facts cited and found in sources)
        """
        # Remove citation brackets like [AAPL_2023_...] to prevent extracting chunk IDs as numbers
        clean_answer = re.sub(r'\[.*?\]', '', answer)

        # Extract all numeric claims from answer
        answer_numbers = self._extract_numbers(clean_answer)

        if not answer_numbers:
            return 90.0  # No numeric claims = low hallucination risk

        # Combine all source text
        source_text = " ".join(c.get("text", "") for c in source_chunks)

        # Pre-extract all numbers from source text for fuzzy matching
        source_numbers = self._extract_numbers(source_text)
        source_values = set()
        for sn in source_numbers:
            val = self._to_numeric_value(sn)
            if val is not None:
                source_values.add(val)

        # Check how many numbers from answer appear in sources
        found = 0
        for number in answer_numbers:
            answer_val = self._to_numeric_value(number)
            if answer_val is None:
                found += 1  # Non-parseable numbers get benefit of doubt
                continue

            # Exact string match (normalized)
            normalized = self._normalize_number(number)
            if normalized and normalized in source_text.lower():
                found += 1
                continue

            # Fuzzy numeric match — within 1% tolerance
            # (handles rounding differences: 383,285 vs 383.3 billion)
            for src_val in source_values:
                if src_val == 0:
                    continue
                if abs(answer_val - src_val) / max(abs(src_val), 1) < 0.01:
                    found += 1
                    break

        attribution_rate = found / len(answer_numbers)
        score = attribution_rate * 100
        logger.debug(
            f"Attribution: {found}/{len(answer_numbers)} numbers found in sources → {score:.1f}"
        )
        return round(score, 1)

    def _extract_numbers(self, text: str) -> list[str]:
        """Extract financial figures from text."""
        return self.NUMBER_PATTERN.findall(text)

    def _normalize_number(self, number_str: str) -> str:
        """Normalize a number string for exact string matching."""
        cleaned = re.sub(r'[$\s]', '', number_str.lower())
        return cleaned

    def _to_numeric_value(self, number_str: str) -> float | None:
        """Convert a financial number string to a float value for fuzzy comparison."""
        try:
            cleaned = re.sub(r'[$,\s]', '', number_str.lower())
            # Handle suffixes
            multiplier = 1
            if 'trillion' in cleaned or cleaned.endswith('t'):
                multiplier = 1e12
                cleaned = re.sub(r'(trillion|t)$', '', cleaned)
            elif 'billion' in cleaned or cleaned.endswith('b'):
                multiplier = 1e9
                cleaned = re.sub(r'(billion|b)$', '', cleaned)
            elif 'million' in cleaned or cleaned.endswith('m'):
                multiplier = 1e6
                cleaned = re.sub(r'(million|m)$', '', cleaned)
            elif cleaned.endswith('k'):
                multiplier = 1e3
                cleaned = cleaned[:-1]
            elif 'percent' in cleaned or cleaned.endswith('%'):
                cleaned = re.sub(r'(percent|%)$', '', cleaned)
                # Percentages stay as-is (e.g. 12.5)

            cleaned = cleaned.strip()
            if not cleaned:
                return None
            return float(cleaned) * multiplier
        except (ValueError, TypeError):
            return None


class CompositeHallucinationScorer:
    """
    Composite hallucination scorer combining all 3 methods.
    Score 0-100: >= 80 GREEN, 60-79 YELLOW, < 60 RED
    Weights: NLI 40%, Attribution 40%, Consistency 20%
    """

    def __init__(
        self,
        nli_weight: float = 0.40,
        attribution_weight: float = 0.40,
        consistency_weight: float = 0.20,
        enable_consistency: bool = False,  # Disabled by default (slow)
    ):
        self.nli_weight = nli_weight
        self.attribution_weight = attribution_weight
        self.consistency_weight = consistency_weight
        self.enable_consistency = enable_consistency

        self._nli = None
        self._attribution = AttributionVerifier()
        self._consistency = None

    def _get_nli(self):
        if self._nli is None:
            from .nli_scorer import NLIScorer
            self._nli = NLIScorer()
        return self._nli

    def _get_consistency(self):
        if self._consistency is None:
            from .consistency_checker import ConsistencyChecker
            self._consistency = ConsistencyChecker()
        return self._consistency

    def score(
        self,
        answer: str,
        source_chunks: list[dict],
        query: str = "",
        skip_nli: bool = False,
    ) -> dict:
        """
        Compute composite hallucination score.
        
        Returns dict with composite_score, method_scores, confidence_level.
        """
        method_scores = {}
        total_weight = 0.0
        weighted_sum = 0.0

        # Method 1: NLI Scorer
        if not skip_nli:
            try:
                chunk_texts = [c.get("text", "") for c in source_chunks[:5]]
                nli_score = self._get_nli().score(answer, chunk_texts)
                method_scores["nli"] = nli_score
                weighted_sum += nli_score * self.nli_weight
                total_weight += self.nli_weight
            except Exception as e:
                logger.warning(f"NLI scoring failed: {e}")
        
        # Method 3: Attribution Verification (always run, fast)
        attribution_score = self._attribution.verify(answer, source_chunks)
        method_scores["attribution"] = attribution_score
        weighted_sum += attribution_score * self.attribution_weight
        total_weight += self.attribution_weight

        # Method 2: Self-Consistency (optional, slow)
        if self.enable_consistency and query:
            try:
                context = " ".join(c.get("text", "")[:500] for c in source_chunks[:3])
                consistency_score = self._get_consistency().check(query, context)
                method_scores["consistency"] = consistency_score
                weighted_sum += consistency_score * self.consistency_weight
                total_weight += self.consistency_weight
            except Exception as e:
                logger.warning(f"Consistency check failed: {e}")

        # Composite score
        composite = (weighted_sum / total_weight) if total_weight > 0 else 70.0
        composite = round(min(100, max(0, composite)), 1)

        # Confidence level
        if composite >= 80:
            confidence_level = "HIGH"
            color = "GREEN"
        elif composite >= 60:
            confidence_level = "MEDIUM"
            color = "YELLOW"
        else:
            confidence_level = "LOW"
            color = "RED"

        return {
            "composite_score": composite,
            "confidence_level": confidence_level,
            "color": color,
            "method_scores": method_scores,
            "is_flagged": composite < 60,
        }
