"""Anthropic (Claude) provider implementation."""

from anthropic import Anthropic
from anthropic import (
    AuthenticationError as _AnthropicAuthError,
    RateLimitError as _AnthropicRateLimitError,
)

from llm_client.base import LLMProvider, LLMRequest, LLMResponse, LLMConfig
from llm_client.errors import (
    AuthenticationError,
    RateLimitError,
    TimeoutError,
    LLMProviderError,
)


class ClaudeProvider(LLMProvider):
    """LLM provider for Anthropic Claude models."""

    def __init__(self, config: LLMConfig) -> None:
        super().__init__(config)
        client_options: dict[str, object] = {
            "api_key": config.api_key,
            "max_retries": 0,
        }
        if config.base_url:
            client_options["base_url"] = config.base_url
        self._client = Anthropic(
            **client_options,
        )

    def send(self, request: LLMRequest) -> LLMResponse:
        import time

        start = time.monotonic()
        model = request.model or self._config.default_model or "claude-sonnet-4-20250514"
        max_tokens = request.max_tokens or self._config.default_max_tokens
        timeout = (
            request.timeout
            if request.timeout is not None
            else self._config.default_timeout
        )
        request_options = {}
        if timeout is not None:
            request_options["timeout"] = timeout

        normalized = request.normalized_messages()
        system = "\n\n".join(
            str(message.get("content", ""))
            for message in normalized
            if message.get("role") == "system"
        )
        messages = [
            message for message in normalized if message.get("role") != "system"
        ]
        if not messages:
            messages = [{"role": "user", "content": ""}]

        try:
            response = self._client.messages.create(
                model=model,
                max_tokens=max_tokens,
                messages=messages,
                temperature=request.temperature,
                **request_options,
                **({"system": system} if system else {}),
            )
        except Exception as exc:
            self._raise_from_sdk_error(exc)

        elapsed = time.monotonic() - start
        content = "".join(
            block.text for block in response.content if hasattr(block, "text")
        )
        reasoning_chars = sum(
            len(str(getattr(block, "thinking", "") or ""))
            for block in response.content
            if getattr(block, "type", "") == "thinking"
        )
        usage = None
        if response.usage:
            usage = {
                "prompt_tokens": response.usage.input_tokens,
                "completion_tokens": response.usage.output_tokens,
            }
        return LLMResponse(
            content=content,
            model=response.model,
            provider="claude",
            usage=usage,
            response_time=elapsed,
            reasoning_chars=reasoning_chars,
            finish_reason=response.stop_reason,
        )

    @staticmethod
    def _raise_from_sdk_error(exc: Exception) -> None:
        """Map Anthropic SDK exceptions to custom error hierarchy."""
        if isinstance(exc, _AnthropicAuthError):
            raise AuthenticationError(str(exc)) from exc
        if isinstance(exc, _AnthropicRateLimitError):
            raise RateLimitError(str(exc)) from exc
        import anthropic

        if isinstance(exc, anthropic.APITimeoutError):
            raise TimeoutError(str(exc)) from exc
        if isinstance(exc, anthropic.APIStatusError):
            raise LLMProviderError(str(exc)) from exc
        raise LLMProviderError(str(exc)) from exc
