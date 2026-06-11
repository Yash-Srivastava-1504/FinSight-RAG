"""
FinSight RAG — LLM Client
Wraps HuggingFace Open-Source models (Qwen, DeepSeek) as primary.
Supports Claude 3.5 Sonnet and GPT-4o as fallbacks.
Switchable via LLM_PROVIDER environment variable.
"""
import os
from typing import Optional

from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from loguru import logger


def get_llm(provider: Optional[str] = None, streaming: bool = False):
    """
    Factory: return configured LangChain LLM client.
    Defaults to HUGGINGFACE; can be switched via LLM_PROVIDER env var.
    """
    provider = provider or os.getenv("LLM_PROVIDER", "huggingface")

    if provider.lower() == "anthropic":
        model = os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022")
        logger.debug(f"Using Anthropic model: {model}")
        return ChatAnthropic(
            model=model,
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY"),
            max_tokens=4096,
            streaming=streaming,
        )
    elif provider.lower() == "openai":
        model = os.getenv("OPENAI_MODEL", "gpt-4o-2024-11-20")
        logger.debug(f"Using OpenAI model: {model}")
        return ChatOpenAI(
            model=model,
            api_key=os.getenv("OPENAI_API_KEY"),
            max_tokens=4096,
            streaming=streaming,
        )
    else:
        model_id = os.getenv("HF_MODEL_ID", "Qwen/Qwen2.5-72B-Instruct")
        logger.debug(f"Using HuggingFace model: {model_id}")
        
        # HuggingFaceEndpoint uses the Inference API (free for many models)
        llm = HuggingFaceEndpoint(
            repo_id=model_id,
            task="text-generation",
            max_new_tokens=2048,
            do_sample=False,
            timeout=300,
            huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN"),
        )
        return ChatHuggingFace(llm=llm)

