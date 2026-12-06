"""Tests for DeepSeekProvider."""

from unittest.mock import patch

import pytest

from llm_client.base import LLMRequest
from llm_client.errors import AuthenticationError, RateLimitError, TimeoutError
from llm_client.factory import ProviderFactory
from tests.conftest import (
    mock_openai_response,
    make_openai_auth_error,
    make_openai_rate_limit_error,
    make_openai_timeout_error,
)


class TestDeepSeekProviderHappyPath:
    """Happy-path tests for DeepSeekProvider."""

    @patch("llm_client.deepseek_provider.OpenAI")
    def test_send_returns_response(self, MockOpenAI, llm_request, deepseek_config):
        mock_client = MockOpenAI.return_value
        mock_client.chat.completions.create.return_value = mock_openai_response(
            content="This is a DeepSeek response.", model="deepseek-chat"
        )

        provider = ProviderFactory.create(deepseek_config)
        response = provider.send(llm_request)

        assert response.content == "This is a DeepSeek response."
        assert response.provider == "deepseek"
        assert response.model == "deepseek-chat"
        assert response.usage is not None
        MockOpenAI.assert_called_once_with(
            api_key=deepseek_config.api_key,
            base_url="https://api.deepseek.com",
            max_retries=0,
        )
        request_options = (
            mock_client.chat.completions.create.call_args.kwargs
        )
        assert "timeout" not in request_options

    @patch("llm_client.deepseek_provider.OpenAI")
    def test_send_custom_model(self, MockOpenAI, deepseek_config):
        mock_client = MockOpenAI.return_value
        mock_client.chat.completions.create.return_value = mock_openai_response(
            model="deepseek-reasoner"
        )

        provider = ProviderFactory.create(deepseek_config)
        req = LLMRequest(prompt="Hello", model="deepseek-reasoner", max_tokens=128)
        response = provider.send(req)

        assert response.content == "Mock GPT response"
        assert response.model == "deepseek-reasoner"

    @patch("llm_client.deepseek_provider.OpenAI")
    def test_send_can_disable_thinking(
        self,
        MockOpenAI,
        deepseek_config,
    ):
        mock_client = MockOpenAI.return_value
        mock_client.chat.completions.create.return_value = mock_openai_response(
            model="deepseek-reasoner"
        )

        provider = ProviderFactory.create(deepseek_config)
        provider.send(LLMRequest(
            prompt="Validate the candidate.",
            model="deepseek-reasoner",
            thinking=False,
        ))

        request_options = (
            mock_client.chat.completions.create.call_args.kwargs
        )
        assert request_options["extra_body"] == {
            "thinking": {"type": "disabled"},
        }

    @patch("llm_client.deepseek_provider.OpenAI")
    def test_send_forwards_reasoning_effort(
        self,
        MockOpenAI,
        deepseek_config,
    ):
        mock_client = MockOpenAI.return_value
        mock_client.chat.completions.create.return_value = mock_openai_response(
            model="deepseek-reasoner"
        )

        provider = ProviderFactory.create(deepseek_config)
        provider.send(LLMRequest(
            prompt="Validate the candidate.",
            model="deepseek-reasoner",
            reasoning_effort="low",
        ))

        request_options = (
            mock_client.chat.completions.create.call_args.kwargs
        )
        assert request_options["reasoning_effort"] == "low"
        assert "extra_body" not in request_options


class TestDeepSeekProviderErrors:
    """Error-handling tests for DeepSeekProvider."""

    @patch("llm_client.deepseek_provider.OpenAI")
    def test_authentication_error(self, MockOpenAI, llm_request, deepseek_config):
        mock_client = MockOpenAI.return_value
        mock_client.chat.completions.create.side_effect = make_openai_auth_error()

        provider = ProviderFactory.create(deepseek_config)
        with pytest.raises(AuthenticationError):
            provider.send(llm_request)

    @patch("llm_client.deepseek_provider.OpenAI")
    def test_rate_limit_error(self, MockOpenAI, llm_request, deepseek_config):
        mock_client = MockOpenAI.return_value
        mock_client.chat.completions.create.side_effect = make_openai_rate_limit_error()

        provider = ProviderFactory.create(deepseek_config)
        with pytest.raises(RateLimitError):
            provider.send(llm_request)

    @patch("llm_client.deepseek_provider.OpenAI")
    def test_timeout_error(self, MockOpenAI, llm_request, deepseek_config):
        mock_client = MockOpenAI.return_value
        mock_client.chat.completions.create.side_effect = make_openai_timeout_error()

        provider = ProviderFactory.create(deepseek_config)
        with pytest.raises(TimeoutError):
            provider.send(llm_request)
