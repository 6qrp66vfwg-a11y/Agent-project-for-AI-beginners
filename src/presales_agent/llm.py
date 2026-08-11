from __future__ import annotations

from typing import Protocol

from openai import AsyncOpenAI

from .config import Settings


class LLMService(Protocol):
    provider: str

    async def generate(self, system: str, prompt: str) -> str: ...


class MockLLMService:
    provider = "mock"

    async def generate(self, system: str, prompt: str) -> str:
        del system, prompt
        raise RuntimeError("Mock mode uses the deterministic proposal composer")


class OpenAIResponsesService:
    provider = "openai"

    def __init__(self, settings: Settings) -> None:
        if settings.openai_api_key is None:
            raise ValueError("LLM_PROVIDER=openai requires OPENAI_API_KEY")
        self.model = settings.model_name
        self.client = AsyncOpenAI(
            api_key=settings.openai_api_key.get_secret_value(),
            timeout=settings.llm_timeout_seconds,
        )

    async def generate(self, system: str, prompt: str) -> str:
        response = await self.client.responses.create(
            model=self.model,
            instructions=system,
            input=prompt,
        )
        return response.output_text


class LiteLLMService:
    provider = "litellm"

    def __init__(self, settings: Settings) -> None:
        self.model = settings.model_name
        self.timeout = settings.llm_timeout_seconds

    async def generate(self, system: str, prompt: str) -> str:
        try:
            from litellm import acompletion
        except ImportError as exc:  # pragma: no cover - exercised only with optional extra
            raise RuntimeError(
                "Install the multi-provider extra: uv sync --extra multi-provider"
            ) from exc
        response = await acompletion(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            timeout=self.timeout,
        )
        content = response.choices[0].message.content
        if not isinstance(content, str):
            raise RuntimeError("LiteLLM returned a non-text response")
        return content


def build_llm(settings: Settings) -> LLMService:
    if settings.llm_provider == "openai":
        return OpenAIResponsesService(settings)
    if settings.llm_provider == "litellm":
        return LiteLLMService(settings)
    return MockLLMService()
