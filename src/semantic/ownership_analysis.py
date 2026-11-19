"""Callsite ownership effects for C/C++ resources.

Ownership is a logical responsibility, not pointer equality.  The extractor
combines explicit API models with calls visible in PDG nodes and emits
success/failure-conditioned transitions.  Name-only guesses are deliberately
limited to a small, auditable set of consuming runtime APIs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping

from graph.pdg.models import FunctionPDG, SDG
from common.symbols import short_name
from semantic.ir import OwnershipEffect, SourceRef


@dataclass(frozen=True)
class OwnershipApiModel:
    """Explicit ownership contract for a callee argument position."""

    callee: str
    argument_effects: Mapping[int, tuple[str, str]] = field(default_factory=dict)
    before: str = "owned_by_caller"
    confidence: str = "api_model"


_CONSUMING_APIS = {
    "free": "freed",
    "cfree": "freed",
    "delete": "freed",
    "fclose": "consumed",
    "close": "consumed",
    "closedir": "consumed",
    "pclose": "consumed",
}


def _source(pdg: FunctionPDG, node) -> SourceRef:
    return SourceRef(
        file=pdg.source_file,
        line=node.source_line,
        column=node.source_col,
        function=pdg.function_name,
    )


def extract_ownership_effects(
    sdg: SDG,
    *,
    models: Iterable[OwnershipApiModel] | None = None,
    function_names: Iterable[str] | None = None,
    max_functions: int = 64,
) -> list[OwnershipEffect]:
    """Extract argument ownership transitions for visible call sites."""

    model_index = {short_name(model.callee): model for model in (models or ())}
    effects: list[OwnershipEffect] = []
    seen: set[tuple[str, str, int, str]] = set()

    selected = (
        [
            pdg
            for name in function_names
            if (pdg := sdg.get_pdg(name)) is not None
        ][:max_functions]
        if function_names is not None
        else list(sdg.pdgs.values())[:max_functions]
    )
    for pdg in selected:
        for node in sorted(
            pdg.nodes.values(),
            key=lambda item: (item.source_line, item.source_col, item.id),
        ):
            if not node.is_call or not node.callee:
                continue
            callee = short_name(node.callee)
            model = model_index.get(callee)
            argument_effects: Mapping[int, tuple[str, str]] = {}
            before = "owned_by_caller"
            confidence = "partial"
            if model is not None:
                argument_effects = model.argument_effects
                before = model.before
                confidence = model.confidence
            elif callee in _CONSUMING_APIS:
                terminal = _CONSUMING_APIS[callee]
                argument_effects = {0: (terminal, terminal)}
                confidence = "api_model"
            if not argument_effects:
                continue
            for index, (after_success, after_failure) in argument_effects.items():
                if index >= len(node.actual_params):
                    continue
                argument = node.actual_params[index]
                key = (pdg.function_name, callee, node.source_line, argument)
                if key in seen:
                    continue
                seen.add(key)
                effects.append(OwnershipEffect(
                    effect_id=(
                        f"OWN:{pdg.function_name}:{callee}:"
                        f"{node.source_line}:{index}"
                    ),
                    caller=pdg.function_name,
                    callee=node.callee,
                    argument=argument,
                    source=_source(pdg, node),
                    before=before,
                    after_success=after_success,
                    after_failure=after_failure,
                    confidence=confidence,
                ))
    return effects


def apply_ownership_effect(effect: OwnershipEffect, *, success: bool) -> str:
    """Return the post-call ownership state for one concrete outcome."""

    return effect.after_success if success else effect.after_failure


def find_ownership_conflicts(
    effects: Iterable[OwnershipEffect],
) -> list[str]:
    """Return conservative self-conflicts in explicit ownership contracts.

    A conflict is reported only when a single argument is both explicitly
    consumed and explicitly retained on the same outcome.  The function does
    not guess ownership from pointer types or symbol names.
    """

    conflicts: list[str] = []
    for effect in effects:
        for outcome, state in (
            ("success", effect.after_success),
            ("failure", effect.after_failure),
        ):
            if state in {"freed", "consumed"} and "owned_by_caller" in state:
                conflicts.append(
                    f"{effect.callee}({effect.argument}) is both consumed and "
                    f"retained on {outcome}"
                )
    return conflicts
