from typing import Any, cast

import httpx
import pytest
from openai import RateLimitError
from openai.types.chat import ChatCompletionMessageParam

from telco_ops.config import Settings
from telco_ops.llm_router import LLMRouter


def _make_rate_limit_error() -> RateLimitError:
    request = httpx.Request("POST", "https://example.com/v1/chat/completions")
    response = httpx.Response(status_code=429, request=request)
    return RateLimitError("Rate limit exceeded", response=cast(Any, response), body=None)


class FakeCompleter:
    def __init__(self, outcomes: list[str | Exception]) -> None:
        self._outcomes = list(outcomes)
        self.calls = 0

    async def complete(
        self,
        messages: list[ChatCompletionMessageParam],
        temperature: float = 0.2,
    ) -> str:
        self.calls += 1
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def test_settings_resolves_provider_presets() -> None:
    avalai = Settings(
        llm_provider="avalai",
        llm_api_key="test-key",
        llm_base_url=None,
        llm_model=None,
    )
    assert avalai.resolved_base_url() == "https://api.avalai.ir/v1"
    assert avalai.resolved_model() == "gpt-4o-mini"

    groq = Settings(
        llm_provider="groq",
        llm_api_key="test-key",
        llm_base_url=None,
        llm_model=None,
    )
    assert groq.resolved_base_url() == "https://api.groq.com/openai/v1"
    assert groq.resolved_model() == "openai/gpt-oss-120b"


async def test_router_retries_on_rate_limit_and_succeeds() -> None:
    settings = Settings(
        llm_provider="groq",
        llm_api_key="test-key",
        llm_base_url=None,
        llm_model=None,
        fallback_provider=None,
        fallback_api_key="",
        llm_max_retries=3,
    )
    primary = FakeCompleter([_make_rate_limit_error(), "ok after retry"])
    router = LLMRouter(
        settings=settings,
        primary=primary,
        wait_min_seconds=0.0,
        wait_max_seconds=0.0,
    )

    result = await router.chat([{"role": "user", "content": "ping"}])

    assert result.content == "ok after retry"
    assert result.used_fallback is False
    assert primary.calls == 2


async def test_router_falls_back_when_primary_exhausts_retries() -> None:
    settings = Settings(
        llm_provider="groq",
        llm_api_key="test-key",
        llm_base_url=None,
        llm_model=None,
        fallback_provider="avalai",
        fallback_api_key="fallback-key",
        fallback_base_url=None,
        fallback_model=None,
        llm_max_retries=2,
    )
    primary = FakeCompleter([_make_rate_limit_error(), _make_rate_limit_error()])
    fallback = FakeCompleter(["fallback answer"])
    router = LLMRouter(
        settings=settings,
        primary=primary,
        fallback=fallback,
        wait_min_seconds=0.0,
        wait_max_seconds=0.0,
    )

    result = await router.chat([{"role": "user", "content": "ping"}])

    assert result.content == "fallback answer"
    assert result.used_fallback is True
    assert result.provider == "avalai"
    assert primary.calls == 2
    assert fallback.calls == 1


async def test_router_raises_without_fallback() -> None:
    settings = Settings(
        llm_provider="groq",
        llm_api_key="test-key",
        llm_base_url=None,
        llm_model=None,
        fallback_provider=None,
        fallback_api_key="",
        llm_max_retries=2,
    )
    primary = FakeCompleter([_make_rate_limit_error(), _make_rate_limit_error()])
    router = LLMRouter(
        settings=settings,
        primary=primary,
        wait_min_seconds=0.0,
        wait_max_seconds=0.0,
    )

    with pytest.raises(RateLimitError):
        await router.chat([{"role": "user", "content": "ping"}])
