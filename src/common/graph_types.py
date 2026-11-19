"""Shared graph value types used by the PDG and call-graph layers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CallSite:
    """Canonical identity of one call site.

    The PDG call node and the call graph edge both reference this object. The
    object deliberately contains only call-site facts; argument expressions
    remain on the PDG node when a PDG exists.
    """

    caller: str
    callee: str
    file: str = ""
    line: int = 0
    is_indirect: bool = False
    caller_node_id: str = ""
    call_site_id: str = ""

    def __post_init__(self) -> None:
        if not self.call_site_id:
            object.__setattr__(
                self,
                "call_site_id",
                (
                    f"{self.caller}:{self.file}:{self.line}:"
                    f"{self.callee}:{self.caller_node_id}"
                ),
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_site_id": self.call_site_id,
            "caller": self.caller,
            "callee": self.callee,
            "file": self.file,
            "line": self.line,
            "is_indirect": self.is_indirect,
            "caller_node_id": self.caller_node_id,
        }
