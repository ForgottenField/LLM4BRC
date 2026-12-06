"""Reusable object invariants shared by semantic extraction and validation."""

from __future__ import annotations

from typing import Any


OBJECT_INVARIANTS: dict[str, dict[str, Any]] = {
    "mbedtls_mpi": {
        "kind": "pointer_size",
        "size_field": "n",
        "pointer_field": "p",
        "relation": "size_positive_implies_pointer_non_null",
    },
    "BitfieldMan": {
        "kind": "member_implication",
        "antecedent_field": "filterEnabled_",
        "consequent_field": "filterBitfield_",
        "relation": "filter_enabled_implies_filter_bitfield_non_null",
    },
    "TessBaseAPI": {
        "kind": "member_implication",
        "antecedent_field": "recognition_done_",
        "consequent_field": "page_res_",
        "relation": "recognition_done_implies_page_result_non_null",
    },
}


def member_invariants_for_function(
    function_name: str,
) -> tuple[tuple[str, dict[str, Any]], ...]:
    """Return class-member invariants whose owner appears in a function name."""
    return tuple(
        (type_name, dict(invariant))
        for type_name, invariant in OBJECT_INVARIANTS.items()
        if (
            invariant.get("kind") == "member_implication"
            and type_name in (function_name or "")
        )
    )


__all__ = [
    "OBJECT_INVARIANTS",
    "member_invariants_for_function",
]
