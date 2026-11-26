"""API credential loading from the repository's JSON configuration."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llm_client.config import provider_spec

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_API_KEY_FILE = REPO_ROOT / "config" / "api_key.json"


class CredentialConfigError(ValueError):
    """The credential file is missing, invalid, or lacks the requested key."""


@dataclass(frozen=True)
class ProviderConfig:
    """API key and optional endpoint overrides for one LLM provider."""

    api_key: str
    model: str = ""
    base_url: str = ""


def load_api_key(
    provider_name: str,
    api_key_file: str | Path | None = None,
) -> str:
    """Load one provider API key without exposing its value in errors."""
    return load_provider_config(provider_name, api_key_file).api_key


def load_provider_config(
    provider_name: str,
    api_key_file: str | Path | None = None,
) -> ProviderConfig:
    """Load API key, model, and base URL for one provider.

    Supported layouts include a provider-specific nested object and flat
    provider-prefixed values::

        {
          "deepseek": {
            "api_key": "...",
            "model": "deepseek-chat",
            "base_url": "https://api.deepseek.com"
          }
        }

        {
          "DEEPSEEK_API_KEY": "...",
          "DEEPSEEK_MODEL": "deepseek-chat",
          "DEEPSEEK_BASE_URL": "https://api.deepseek.com"
        }

    Generic top-level ``api_key``, ``model``, and ``base_url`` fields are also
    accepted for single-provider deployments.
    """
    path = Path(api_key_file).expanduser() if api_key_file else DEFAULT_API_KEY_FILE
    if not path.is_file():
        raise CredentialConfigError(f"API key file not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CredentialConfigError(f"cannot read API key file {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise CredentialConfigError(f"API key file must contain a JSON object: {path}")

    spec = provider_spec(provider_name)
    sections = _provider_sections(data, provider_name, spec.api_key_env)
    api_key, key_names = _first_value(
        sections,
        (
            "api_key",
            "key",
            "token",
            "model_api_key",
        ),
        data,
        (
            spec.api_key_env,
            provider_name,
            provider_name.lower(),
            f"{provider_name.lower()}_api_key",
            f"{provider_name.upper()}_API_KEY",
            "api_key",
            "key",
            "token",
        ),
    )
    if api_key:
        model, _ = _first_value(
            sections,
            ("model", "model_name", "default_model"),
            data,
            (
                f"{provider_name.upper()}_MODEL",
                f"{provider_name.upper()}_MODEL_NAME",
                "model",
                "model_name",
                "default_model",
            ),
        )
        base_url, _ = _first_value(
            sections,
            ("base_url", "api_base", "endpoint", "url"),
            data,
            (
                f"{provider_name.upper()}_BASE_URL",
                f"{provider_name.upper()}_API_BASE",
                "base_url",
                "api_base",
                "endpoint",
                "url",
            ),
        )
        return ProviderConfig(
            api_key=api_key,
            model=model,
            base_url=base_url,
        )

    expected_keys: tuple[str, ...] = (
        spec.api_key_env,
        provider_name,
        provider_name.lower(),
        f"{provider_name.lower()}_api_key",
        f"{provider_name.upper()}_API_KEY",
    )
    raise CredentialConfigError(
        f"API key file {path} has no non-empty key for provider "
        f"{provider_name!r}; expected one of "
        f"{', '.join(dict.fromkeys((*expected_keys, *key_names)))}"
    )


def _provider_sections(
    data: dict[str, Any],
    provider_name: str,
    api_key_env: str,
) -> tuple[dict[str, Any], ...]:
    sections: list[dict[str, Any]] = []
    provider_aliases = (
        provider_name,
        provider_name.lower(),
        api_key_env,
        api_key_env.lower(),
    )
    for container_name in ("providers", "llm"):
        container = data.get(container_name)
        if isinstance(container, dict):
            for alias in provider_aliases:
                nested = container.get(alias)
                if isinstance(nested, dict):
                    sections.append(nested)
    for alias in provider_aliases:
        nested = data.get(alias)
        if isinstance(nested, dict):
            sections.append(nested)
    # A generic llm object is the final single-provider fallback.
    generic = data.get("llm")
    if isinstance(generic, dict):
        sections.append(generic)
    unique: list[dict[str, Any]] = []
    seen: set[int] = set()
    for section in sections:
        identity = id(section)
        if identity in seen:
            continue
        seen.add(identity)
        unique.append(section)
    return tuple(unique)


def _first_value(
    sections: tuple[dict[str, Any], ...],
    nested_keys: tuple[str, ...],
    data: dict[str, Any],
    flat_keys: tuple[str, ...],
) -> tuple[str, tuple[str, ...]]:
    for section in sections:
        for key in nested_keys:
            value = _scalar_value(section.get(key))
            if value:
                return value, nested_keys
    for key in flat_keys:
        value = _key_value(data.get(key))
        if value:
            return value, flat_keys
    return "", flat_keys


def _scalar_value(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    return ""


def _key_value(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        for key in ("api_key", "key", "token"):
            nested = value.get(key)
            if isinstance(nested, str) and nested.strip():
                return nested.strip()
    return ""
