"""
FinSight RAG — LangChain LCEL Chains
Composes retrieval → prompt → LLM → output parser pipelines.
Supports both streaming and non-streaming modes.
"""
import os
import time
from typing import AsyncIterator, Optional

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from loguru import logger

from .llm_client import get_llm
from .prompts import get_prompt, format_context


class FinSightChain:
    """
    LangChain LCEL chain for FinSight RAG.
    Supports: factual, comparative, trend, risk query types.
    Streaming via SSE.
    """

    def __init__(self, provider: Optional[str] = None):
        self.provider = provider

    def _build_chain(self, query_type: str, streaming: bool = False):
        """Build the LCEL chain for a given query type."""
        llm = get_llm(provider=self.provider, streaming=streaming)
        prompt = get_prompt(query_type)
        parser = StrOutputParser()
        return prompt | llm | parser

    def invoke(
        self,
        query: str,
        chunks: list[dict],
        query_type: str = "FACTUAL",
        entities: Optional[list[str]] = None,
        time_period: Optional[str] = None,
    ) -> dict:
        """
        Execute the RAG chain (non-streaming).
        Returns answer string + metadata.
        """
        context = format_context(chunks)
        chain = self._build_chain(query_type, streaming=False)

        input_data = {
            "context": context,
            "question": query,
        }
        # Add template-specific fields
        if query_type == "COMPARATIVE":
            input_data["entities"] = ", ".join(entities or [])
        if query_type == "TREND":
            input_data["time_period"] = time_period or ""

        start = time.monotonic()
        try:
            answer = chain.invoke(input_data)
        except Exception as e:
            logger.error(f"LLM invocation failed: {e}")
            raise

        latency_ms = int((time.monotonic() - start) * 1000)
        logger.info(f"LLM answered in {latency_ms}ms (type={query_type})")

        return {
            "answer": answer,
            "latency_ms": latency_ms,
            "query_type": query_type,
            "model": os.getenv("ANTHROPIC_MODEL") if (os.getenv("LLM_PROVIDER", "anthropic") == "anthropic")
                     else os.getenv("OPENAI_MODEL"),
        }

    async def stream(
        self,
        query: str,
        chunks: list[dict],
        query_type: str = "FACTUAL",
        entities: Optional[list[str]] = None,
        time_period: Optional[str] = None,
    ) -> AsyncIterator[str]:
        """
        Execute the RAG chain with streaming (SSE compatible).
        Yields tokens as they are generated.
        """
        context = format_context(chunks)
        chain = self._build_chain(query_type, streaming=True)

        input_data = {
            "context": context,
            "question": query,
        }
        if query_type == "COMPARATIVE":
            input_data["entities"] = ", ".join(entities or [])
        if query_type == "TREND":
            input_data["time_period"] = time_period or ""

        async for token in chain.astream(input_data):
            yield token
