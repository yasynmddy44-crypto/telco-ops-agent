from dataclasses import dataclass
from typing import Protocol

from openai import APIConnectionError, APITimeoutError, AsyncOpenAI, RateLimitError
from openai.types.chat import ChatCompletionMessageParam
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from telco_ops.config import Settings

RETRYABLE_ERRORS = (RateLimitError, APITimeoutError, APIConnectionError)


@dataclass(frozen=True)
class LLMResponse:
    content: str
    model: str
    provider: str
    used_fallback: bool = False


class ChatCompleter(Protocol):
    async def complete(
        self,
        messages: list[ChatCompletionMessageParam],
        temperature: float = 0.2,
    ) -> str: ...


class OpenAICompatibleCompleter:
    """Thin async wrapper over any OpenAI-compatible LLM endpoint."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        timeout: float = 30.0,
    ) -> None:
        if not api_key:
            raise ValueError("LLM_API_KEY must be set before calling the live API.")
        self.model = model
        self._client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_retries=0,
        )

    async def complete(
        self,
        messages: list[ChatCompletionMessageParam],
        temperature: float = 0.2,
    ) -> str:
        response = await self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
        )
        content = response.choices[0].message.content
        return content or ""


class LLMRouter:
    """Routes chat requests with automatic exponential retry and provider fallback."""

    def __init__(
        self,
        settings: Settings,
        primary: ChatCompleter | None = None,
        fallback: ChatCompleter | None = None,
        wait_min_seconds: float = 0.5,
        wait_max_seconds: float = 4.0,
    ) -> None:
        self.settings = settings
        self._wait_min = wait_min_seconds
        self._wait_max = wait_max_seconds
        self._primary = primary or OpenAICompatibleCompleter(
            api_key=settings.llm_api_key,
            base_url=settings.resolved_base_url(),
            model=settings.resolved_model(),
            timeout=settings.llm_timeout_seconds,
        )
        self._fallback = fallback or self._build_fallback(settings)

    def _build_fallback(self, settings: Settings) -> ChatCompleter | None:
        fallback_url = settings.resolved_fallback_base_url()
        fallback_model = settings.resolved_fallback_model()
        if not (fallback_url and fallback_model and settings.fallback_api_key):
            return None
        return OpenAICompatibleCompleter(
            api_key=settings.fallback_api_key,
            base_url=fallback_url,
            model=fallback_model,
            timeout=settings.llm_timeout_seconds,
        )

    async def _call_with_retry(
        self,
        completer: ChatCompleter,
        messages: list[ChatCompletionMessageParam],
        temperature: float,
    ) -> str:
        @retry(
            retry=retry_if_exception_type(RETRYABLE_ERRORS),
            stop=stop_after_attempt(self.settings.llm_max_retries),
            wait=wait_exponential(min=self._wait_min, max=self._wait_max),
            reraise=True,
        )
        async def _attempt() -> str:
            return await completer.complete(messages=messages, temperature=temperature)

        return await _attempt()

    async def chat(
        self,
        messages: list[ChatCompletionMessageParam],
        temperature: float = 0.2,
    ) -> LLMResponse:
        try:
            content = await self._call_with_retry(self._primary, messages, temperature)
            return LLMResponse(
                content=content,
                model=self.settings.resolved_model(),
                provider=self.settings.llm_provider,
                used_fallback=False,
            )
        except RETRYABLE_ERRORS:
            if self._fallback is None:
                raise
            content = await self._call_with_retry(self._fallback, messages, temperature)
            return LLMResponse(
                content=content,
                model=self.settings.resolved_fallback_model() or "unknown",
                provider=self.settings.fallback_provider or "fallback",
                used_fallback=True,
            )
