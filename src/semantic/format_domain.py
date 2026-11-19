"""Parse printf-style format domains and check API input contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
import re


@dataclass(frozen=True)
class FormatDirective:
    raw: str
    conversion: str
    positional: int | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "raw": self.raw,
            "conversion": self.conversion,
            "positional": self.positional,
        }


@dataclass(frozen=True)
class FormatPolicy:
    name: str
    allowed: frozenset[str]
    internal: frozenset[str] = frozenset()


@dataclass
class FormatDomainResult:
    status: str
    directives: tuple[FormatDirective, ...] = ()
    violations: tuple[str, ...] = ()
    missing_information: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "directives": [item.to_dict() for item in self.directives],
            "violations": list(self.violations),
            "missing_information": list(self.missing_information),
        }


_FORMAT_RE = re.compile(r"%(?P<arg>\d+\$)?(?P<body>[^%A-Za-z]*)(?P<type>[A-Za-z%])")

SQLITE_PUBLIC_FORMAT = FormatPolicy(
    name="sqlite_public_printf",
    allowed=frozenset(
        "diuoxXfFeEgGaAcspnqQwz"
    ),
    internal=frozenset("ST"),
)


def extract_format_directives(text: str) -> tuple[FormatDirective, ...]:
    """Extract conversion directives from a printf-style format string."""

    if not (
        len(text) >= 2
        and text[0] in {'"', "'"}
        and text[-1] == text[0]
    ):
        literal = text
    else:
        literal = text[1:-1]
    directives: list[FormatDirective] = []
    for match in _FORMAT_RE.finditer(literal):
        conversion = match.group("type")
        if conversion == "%":
            continue
        positional_text = match.group("arg")
        positional = (
            int(positional_text[:-1])
            if positional_text
            else None
        )
        directives.append(FormatDirective(
            raw=match.group(0),
            conversion=conversion,
            positional=positional,
        ))
    return tuple(directives)


def check_format_domain(
    format_text: str,
    policy: FormatPolicy,
) -> FormatDomainResult:
    """Check one concrete format string against an explicit API policy."""

    directives = extract_format_directives(format_text)
    violations = tuple(
        f"{item.raw}: conversion %{item.conversion} is not public"
        for item in directives
        if item.conversion not in policy.allowed
    )
    if violations:
        return FormatDomainResult(
            status="violated",
            directives=directives,
            violations=violations,
        )
    return FormatDomainResult(status="holds", directives=directives)


def is_format_subset(
    observed_formats: list[str],
    policy: FormatPolicy,
) -> FormatDomainResult:
    """Check whether every observed format string belongs to the policy."""

    directives: list[FormatDirective] = []
    violations: list[str] = []
    for text in observed_formats:
        result = check_format_domain(text, policy)
        directives.extend(result.directives)
        violations.extend(result.violations)
    if violations:
        return FormatDomainResult(
            status="violated",
            directives=tuple(directives),
            violations=tuple(violations),
        )
    return FormatDomainResult(
        status="holds",
        directives=tuple(directives),
    )
