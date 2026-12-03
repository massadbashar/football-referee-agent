from __future__ import annotations

from langchain_openai import ChatOpenAI

from src.config import Settings


class OpenRouterError(RuntimeError):
    pass


class OpenRouterClient:
    """LangChain ChatOpenAI configured for OpenRouter's compatible endpoint."""

    def __init__(self, settings: Settings) -> None:
        if not settings.openrouter_api_key:
            raise OpenRouterError("OPENROUTER_API_KEY is missing from .env")
        if not settings.openrouter_model:
            raise OpenRouterError("OPENROUTER_MODEL is missing from .env")
        self.model = ChatOpenAI(
            model=settings.openrouter_model,
            api_key=settings.openrouter_api_key,
            base_url=settings.openrouter_base_url,
            timeout=settings.request_timeout_seconds,
            max_retries=2,
            temperature=0.3,
            top_p=0.95,
            extra_body={"reasoning": {"max_tokens": 1024}},
            default_headers={"X-Title": "Football Referee Laws Assistant"},
        )
