"""Pure helpers shared by path-selection orchestration and tests."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

DEFAULT_SELECTED_CANDIDATE = 1


def selected_candidate_index(
    value: object,
    count: int,
    context: str,
) -> int:
    """Coerce an LLM selected-candidate value to a usable 1-based index."""

    if isinstance(value, bool) or value is None:
        index = None
    elif isinstance(value, int):
        index = value
    elif isinstance(value, float) and value.is_integer():
        index = int(value)
    else:
        index = None
    if index is None or not 1 <= index <= count:
        logger.warning(
            "%s: unusable selected_candidate %r (expected 1..%d) — "
            "falling back to candidate %d",
            context,
            value,
            count,
            DEFAULT_SELECTED_CANDIDATE,
        )
        return DEFAULT_SELECTED_CANDIDATE
    return index
