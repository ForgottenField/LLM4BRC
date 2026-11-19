"""Small ownership-state machine and composition helpers."""

from __future__ import annotations

from dataclasses import dataclass, field

from semantic.ir import OwnershipEffect


TERMINAL_STATES = frozenset({"freed", "consumed", "transferred"})
USABLE_STATES = frozenset({"owned_by_caller", "borrowed", "shared"})


@dataclass
class OwnershipState:
    object_id: str
    state: str = "owned_by_caller"
    owner: str = "caller"

    def to_dict(self) -> dict[str, str]:
        return {
            "object_id": self.object_id,
            "state": self.state,
            "owner": self.owner,
        }


@dataclass
class OwnershipStateMachine:
    states: dict[str, OwnershipState] = field(default_factory=dict)
    transitions: list[dict[str, str]] = field(default_factory=list)

    def state_of(self, object_id: str) -> OwnershipState:
        return self.states.setdefault(
            object_id,
            OwnershipState(object_id=object_id),
        )

    def apply(self, effect: OwnershipEffect, *, success: bool) -> OwnershipState:
        state = self.state_of(effect.argument)
        post = effect.after_success if success else effect.after_failure
        state.state = post
        if "owned_by" in post:
            state.owner = post.removeprefix("owned_by_")
        elif post in TERMINAL_STATES:
            state.owner = ""
        self.transitions.append({
            "object": effect.argument,
            "callee": effect.callee,
            "outcome": "success" if success else "failure",
            "from": effect.before,
            "to": post,
        })
        return state

    def check_access(self, object_id: str, access: str) -> bool:
        """Return True when a dereference/use/free is allowed in current state."""

        state = self.state_of(object_id)
        if state.state in {"consumed", "freed"}:
            return False
        if access == "free" and state.state != "owned_by_caller":
            return False
        if access in {"read", "write", "dereference"}:
            return state.state in USABLE_STATES
        return True


def compose_ownership_effects(
    first: OwnershipEffect,
    second: OwnershipEffect,
) -> OwnershipEffect:
    """Compose two sequential effects on the same argument conservatively."""

    if first.argument != second.argument:
        raise ValueError("ownership effects must refer to the same argument")
    success_ok = first.after_success == second.before
    failure_ok = first.after_failure == second.before
    return OwnershipEffect(
        effect_id=f"{first.effect_id}+{second.effect_id}",
        caller=first.caller,
        callee=f"{first.callee}->{second.callee}",
        argument=first.argument,
        source=first.source,
        before=first.before,
        after_success=second.after_success if success_ok else "unknown",
        after_failure=second.after_failure if failure_ok else "unknown",
        confidence="partial",
        evidence_ids=(*first.evidence_ids, *second.evidence_ids),
    )
