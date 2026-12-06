"""OpenAI (GPT) provider implementation."""

from openai import OpenAI

from llm_client.base import LLMProvider, LLMRequest, LLMResponse, LLMConfig
from llm_client.errors import (
    AuthenticationError,
    RateLimitError,
    TimeoutError,
    LLMProviderError,
)


class OpenAIProvider(LLMProvider):
    """LLM provider for OpenAI GPT models."""

    def __init__(self, config: LLMConfig) -> None:
        super().__init__(config)
        self._client = OpenAI(
            api_key=config.api_key,
            base_url=config.base_url if config.base_url else None,
            max_retries=0,
        )

    def send(self, request: LLMRequest) -> LLMResponse:
        import time

        start = time.monotonic()
        model = request.model or self._config.default_model or "gpt-4o"
        max_tokens = request.max_tokens or self._config.default_max_tokens
        timeout = (
            request.timeout
            if request.timeout is not None
            else self._config.default_timeout
        )
        request_options = {}
        if timeout is not None:
            request_options["timeout"] = timeout

        try:
            response = self._client.chat.completions.create(
                model=model,
                messages=request.normalized_messages(),
                temperature=request.temperature,
                max_tokens=max_tokens,
                **request_options,
            )
        except Exception as exc:
            self._raise_from_sdk_error(exc)

        elapsed = time.monotonic() - start
        choice = response.choices[0]
        reasoning = (
            getattr(choice.message, "reasoning_content", "")
            or getattr(choice.message, "reasoning", "")
            or ""
        )
        return LLMResponse(
            content=choice.message.content or "",
            model=response.model,
            provider="gpt",
            usage={
                "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
                "completion_tokens": response.usage.completion_tokens if response.usage else 0,
            }
            if response.usage
            else None,
            response_time=elapsed,
            reasoning_chars=len(str(reasoning)),
            finish_reason=choice.finish_reason,
        )

    @staticmethod
    def _raise_from_sdk_error(exc: Exception) -> None:
        """Map SDK exceptions to custom error hierarchy."""
        import openai

        if isinstance(exc, openai.AuthenticationError):
            raise AuthenticationError(str(exc)) from exc
        if isinstance(exc, openai.RateLimitError):
            raise RateLimitError(str(exc)) from exc
        if isinstance(exc, openai.APITimeoutError):
            raise TimeoutError(str(exc)) from exc
        if isinstance(exc, openai.APIStatusError):
            raise LLMProviderError(str(exc)) from exc
        raise LLMProviderError(str(exc)) from exc
