"""Semantic-context construction and LLM adjudication boundary."""

from __future__ import annotations

from semantic.closure import (
    build_semantic_context,
    render_semantic_context,
)
from semantic.llm_solver import SemanticLLMSolver


class SemanticAnalysisService:
    """Keep semantic construction and adjudication out of FPAnalyzer."""

    @staticmethod
    def build(parsed, **kwargs):
        return build_semantic_context(parsed, **kwargs)

    @staticmethod
    def render(context) -> str:
        return render_semantic_context(context)

    @staticmethod
    def adjudicate(
        provider,
        context,
        *,
        model: str = "",
        temperature: float = 0.0,
        max_tokens: int = 4096,
        timeout: float | None = None,
        obligations=None,
    ) -> dict:
        return SemanticLLMSolver(
            provider,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
        ).solve(
            context,
            obligations=obligations,
        ).to_dict()
