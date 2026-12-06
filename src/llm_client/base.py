"""Base abstractions for the LLM client."""

from abc import ABC, abstractmethod
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Iterator
from typing import Optional


_THINKING_MODE: ContextVar[bool | None] = ContextVar(
    "llm_thinking_mode",
    default=None,
)
_FORCE_NO_THINKING: ContextVar[bool] = ContextVar(
    "llm_force_no_thinking",
    default=False,
)


@contextmanager
def llm_thinking_mode(enabled: bool | None) -> Iterator[None]:
    """Apply one optional thinking-mode override to nested LLM calls."""
    token = _THINKING_MODE.set(enabled)
    try:
        yield
    finally:
        _THINKING_MODE.reset(token)


def current_llm_thinking_mode() -> bool | None:
    """Return the active LLM thinking-mode override, if any."""
    return _THINKING_MODE.get()


@contextmanager
def force_no_thinking() -> Iterator[None]:
    """Force one nested call to disable thinking when the provider supports it."""
    token = _FORCE_NO_THINKING.set(True)
    try:
        yield
    finally:
        _FORCE_NO_THINKING.reset(token)


def current_force_no_thinking() -> bool:
    """Return whether the active call must disable provider thinking."""
    return _FORCE_NO_THINKING.get()


@dataclass
class LLMRequest:
    """A prompt to send to an LLM provider.

    Use *prompt* for simple single-user-message calls.  For conversations
    that need system instructions, few-shot examples, or multi-turn
    dialogue, pass a list of role/dict entries via *messages* instead::

        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello!"},
        ]
        req = LLMRequest(messages=messages, model="gpt-4o")

    When *messages* is provided it takes precedence over *prompt*.
    """

    prompt: str = ""
    messages: Optional[list[dict[str, str]]] = None
    model: str = ""
    temperature: float = 0.0
    max_tokens: int = 1024
    timeout: float | None = None
    thinking: bool | None = None
    reasoning_effort: str | None = None

    def normalized_messages(self) -> list[dict[str, str]]:
        """Return the request as provider-neutral chat messages.

        ``messages`` is the canonical representation when supplied.  The
        legacy single ``prompt`` remains supported as a convenience input.
        Providers call this method instead of reading either field directly so
        their request behavior cannot diverge.
        """
        if self.messages:
            return [dict(message) for message in self.messages]
        return [{"role": "user", "content": self.prompt}]


@dataclass
class LLMResponse:
    """The result of an LLM API call."""

    content: str
    model: str
    provider: str
    usage: Optional[dict[str, int]] = None
    response_time: float = 0.0
    reasoning_chars: int = 0
    # Provider stop reason: ``"stop"`` for a complete answer, ``"length"`` (OpenAI /
    # DeepSeek) or ``"max_tokens"`` (Anthropic) when the completion was CUT OFF at
    # the requested budget.  A truncated reply is not malformed JSON produced by
    # the model — it is an incomplete document, so callers must be able to see
    # this before blaming their parser.
    finish_reason: Optional[str] = None


@dataclass
class LLMConfig:
    """Per-provider configuration."""

    provider_name: str
    api_key: str
    base_url: str = ""
    default_model: str = ""
    default_max_tokens: int = 1024
    default_timeout: float | None = None


class LLMProvider(ABC):
    """Abstract base class for all LLM providers.

    Each concrete provider implements :meth:`send` to communicate with a
    specific LLM API.  Providers MUST raise the custom exceptions defined
    in :mod:`llm_client.errors` rather than raw SDK errors.
    """

    def __init__(self, config: LLMConfig) -> None:
        self._config = config

    @property
    def config(self) -> LLMConfig:
        return self._config

    @abstractmethod
    def send(self, request: LLMRequest) -> LLMResponse:
        """Send a prompt and return the response."""
        ...
