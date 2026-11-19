"""Explicit external API contracts used by semantic closure."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

from semantic.format_domain import (
    FormatDomainResult,
    FormatPolicy,
    SQLITE_PUBLIC_FORMAT,
    check_format_domain,
)
from semantic.ownership_analysis import OwnershipApiModel


def _is_string_literal(text: str) -> bool:
    value = (text or "").strip()
    return (
        len(value) >= 2
        and value[0] in {'"', "'"}
        and value[-1] == value[0]
    )


@dataclass(frozen=True)
class ApiContract:
    callee: str
    preconditions: tuple[str, ...] = ()
    success_returns: tuple[str, ...] = ()
    failure_returns: tuple[str, ...] = ()
    format_argument: int | None = None
    format_policy: FormatPolicy | None = None
    ownership: OwnershipApiModel | None = None
    source: str = "registry"

    def check_format(self, actual_args: list[str]) -> FormatDomainResult | None:
        if self.format_argument is None or self.format_policy is None:
            return None
        if self.format_argument >= len(actual_args):
            return FormatDomainResult(
                status="unknown",
                missing_information=["format argument is absent at this callsite"],
            )
        if not _is_string_literal(actual_args[self.format_argument]):
            return FormatDomainResult(
                status="unknown",
                missing_information=[
                    "format argument is not a resolved string literal"
                ],
            )
        return check_format_domain(
            actual_args[self.format_argument],
            self.format_policy,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "callee": self.callee,
            "preconditions": list(self.preconditions),
            "success_returns": list(self.success_returns),
            "failure_returns": list(self.failure_returns),
            "format_argument": self.format_argument,
            "format_policy": (
                {
                    "name": self.format_policy.name,
                    "allowed": sorted(self.format_policy.allowed),
                    "internal": sorted(self.format_policy.internal),
                }
                if self.format_policy
                else None
            ),
            "ownership": (
                {
                    "before": self.ownership.before,
                    "argument_effects": {
                        str(key): list(value)
                        for key, value in self.ownership.argument_effects.items()
                    },
                }
                if self.ownership
                else None
            ),
            "source": self.source,
        }


@dataclass
class ApiContractRegistry:
    contracts: dict[str, ApiContract] = field(default_factory=dict)

    def register(self, contract: ApiContract) -> None:
        self.contracts[contract.callee] = contract

    def get(self, callee: str) -> ApiContract | None:
        short = (callee or "").split("::")[-1]
        if callee in self.contracts:
            return self.contracts[callee]
        return self.contracts.get(short)

    def ownership_models(self) -> list[OwnershipApiModel]:
        return [
            contract.ownership
            for contract in self.contracts.values()
            if contract.ownership is not None
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "contracts": [
                contract.to_dict()
                for _, contract in sorted(self.contracts.items())
            ]
        }

    @classmethod
    def load(cls, path: str | Path) -> "ApiContractRegistry":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        registry = cls()
        for item in payload.get("contracts", []):
            ownership = item.get("ownership")
            policy_payload = item.get("format_policy")
            if isinstance(policy_payload, dict):
                format_policy = FormatPolicy(
                    name=str(policy_payload.get("name") or "custom"),
                    allowed=frozenset(policy_payload.get("allowed", [])),
                    internal=frozenset(policy_payload.get("internal", [])),
                )
            elif policy_payload == SQLITE_PUBLIC_FORMAT.name:
                format_policy = SQLITE_PUBLIC_FORMAT
            else:
                format_policy = None
            registry.register(ApiContract(
                callee=item["callee"],
                preconditions=tuple(item.get("preconditions", [])),
                success_returns=tuple(item.get("success_returns", [])),
                failure_returns=tuple(item.get("failure_returns", [])),
                format_argument=item.get("format_argument"),
                format_policy=format_policy,
                ownership=(
                    OwnershipApiModel(
                        callee=item["callee"],
                        before=ownership.get("before", "owned_by_caller"),
                        argument_effects={
                            int(index): tuple(effect)
                            for index, effect in ownership.get(
                                "argument_effects", {},
                            ).items()
                        },
                    )
                    if ownership
                    else None
                ),
                source=str(path),
            ))
        return registry


def default_registry() -> ApiContractRegistry:
    """Return a small audited default registry."""

    registry = ApiContractRegistry()
    registry.register(ApiContract(
        callee="malloc",
        success_returns=("non-null fresh object",),
        failure_returns=("null",),
        source="builtin:libc",
    ))
    registry.register(ApiContract(
        callee="calloc",
        success_returns=("non-null zero-initialized object",),
        failure_returns=("null",),
        source="builtin:libc",
    ))
    registry.register(ApiContract(
        callee="realloc",
        success_returns=("non-null resized object",),
        failure_returns=("null; original object remains owned",),
        source="builtin:libc",
    ))
    registry.register(ApiContract(
        callee="free",
        ownership=OwnershipApiModel(
            callee="free",
            argument_effects={0: ("freed", "freed")},
            confidence="api_model",
        ),
        source="builtin:libc",
    ))
    for callee in ("mprintf", "vmprintf", "snprintf"):
        registry.register(ApiContract(
            callee=callee,
            format_argument=0 if callee != "snprintf" else 2,
            format_policy=SQLITE_PUBLIC_FORMAT,
            source="builtin:sqlite",
        ))
    return registry
