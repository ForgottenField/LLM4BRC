"""Persistent project cache for LLM-inferred external-callee contracts."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shlex
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pipeline.io import write_json_atomic

SCHEMA_VERSION = 1
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SAFE_PROJECT_RE = re.compile(r"[^A-Za-z0-9._-]+")
_SAFE_COMPILE_FLAGS_WITH_ARGUMENT = frozenset({
    "-o",
    "-MF",
    "-MT",
    "-MQ",
    "--output",
    "--output-file",
})


@dataclass
class ExternalContractCacheStats:
    """Lookup and write counters for one Stage 4 cache instance."""

    cache_hits: int = 0
    cache_misses: int = 0
    cache_writes: int = 0
    invalidations: int = 0
    llm_calls: int = 0
    llm_cases: int = 0

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


class ExternalCalleeContractCache:
    """Content-addressed cache scoped by repository and inference context."""

    def __init__(
        self,
        source_root: str | Path,
        *,
        cache_dir: str | Path | None = None,
        model: str = "",
    ) -> None:
        self.source_root = Path(source_root).expanduser().resolve()
        self.model = str(model or "")
        base = (
            Path(cache_dir).expanduser().resolve()
            if cache_dir is not None
            else Path(
                os.environ.get(
                    "LLM4BRC_CACHE_DIR",
                    str(_REPO_ROOT / "cache"),
                )
            ).expanduser().resolve()
        )
        self.root = (
            base
            / "external-contracts"
            / f"v{SCHEMA_VERSION}"
            / "projects"
            / _project_directory(self.source_root)
        )
        self.stats = ExternalContractCacheStats()

    @property
    def cache_dir(self) -> Path:
        return self.root

    def key(self, case: dict[str, Any]) -> str:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "project_root": str(self.source_root),
            "model": self.model,
            "callee": canonical_callee(
                str(case.get("callee") or "")
            ),
            "actual_params": [
                _normalize_expression(str(value))
                for value in case.get("actual_params") or ()
            ],
            "platform": {
                "system": platform.system(),
                "machine": platform.machine(),
                "byte_order": sys.byteorder,
            },
            "compile_context": _compile_context(
                str(case.get("compile_command") or ""),
                str(case.get("file") or ""),
            ),
        }
        return hashlib.sha256(
            json.dumps(
                payload,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()

    def get(
        self,
        case: dict[str, Any],
    ) -> tuple[str, dict[str, Any]] | None:
        """Return a validated contract template or record a safe miss."""
        key = self.key(case)
        path = self._entry_path(key)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            self.stats.cache_misses += 1
            return None
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            self.stats.invalidations += 1
            self.stats.cache_misses += 1
            path.unlink(missing_ok=True)
            return None
        contract = _validated_entry(
            payload,
            key=key,
            project_root=self.source_root,
            case=case,
        )
        if contract is None:
            self.stats.invalidations += 1
            self.stats.cache_misses += 1
            path.unlink(missing_ok=True)
            return None
        self.stats.cache_hits += 1
        return key, contract

    def put(
        self,
        case: dict[str, Any],
        contract: dict[str, Any],
    ) -> str:
        """Validate and atomically store one reusable contract template."""
        key = self.key(case)
        normalized = normalize_contract(
            contract,
            expected_callee=str(case.get("callee") or ""),
        )
        if normalized is None:
            raise ValueError("invalid external-callee contract")
        payload = {
            "schema_version": SCHEMA_VERSION,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "cache_key": key,
            "project_root": str(self.source_root),
            "model": self.model,
            "callee": canonical_callee(
                str(case.get("callee") or "")
            ),
            "actual_params": [
                _normalize_expression(str(value))
                for value in case.get("actual_params") or ()
            ],
            "platform": {
                "system": platform.system(),
                "machine": platform.machine(),
                "byte_order": sys.byteorder,
            },
            "compile_context": _compile_context(
                str(case.get("compile_command") or ""),
                str(case.get("file") or ""),
            ),
            "contract": normalized,
            "provenance": "llm_candidate",
        }
        write_json_atomic(self._entry_path(key), payload)
        self.stats.cache_writes += 1
        return key

    def _entry_path(self, key: str) -> Path:
        return self.root / f"{key}.json"


def normalize_contract(
    item: Any,
    *,
    expected_callee: str,
) -> dict[str, Any] | None:
    """Validate and canonicalize the contract portion of an LLM response."""
    if not isinstance(item, dict):
        return None
    callee = str(item.get("callee") or "").strip()
    if not _same_callee(callee, expected_callee):
        return None
    contract_kind = str(item.get("contract_kind") or "unknown")
    certainty = str(item.get("certainty") or "unknown")
    if (
        contract_kind not in {
            "pure_function",
            "read_only",
            "side_effecting",
            "unknown",
        }
        or certainty not in {"definite", "possible", "unknown"}
        or contract_kind == "unknown"
        or certainty == "unknown"
    ):
        return None
    return_expression = str(
        item.get("return_expression") or ""
    ).strip()
    memory_reads = _strings(item.get("memory_reads"))
    memory_writes = _strings(item.get("memory_writes"))
    side_effects = _strings(item.get("side_effects"))
    purity = str(item.get("purity") or "unknown")
    if purity not in {"pure", "read_only", "impure", "unknown"}:
        return None
    if contract_kind in {"pure_function", "read_only"} and (
        memory_writes or side_effects or not return_expression
    ):
        return None
    return {
        "callee": callee,
        "contract_kind": contract_kind,
        "return_expression": return_expression,
        "return_domain": str(item.get("return_domain") or "").strip(),
        "return_on_success": str(
            item.get("return_on_success") or ""
        ).strip(),
        "return_on_failure": str(
            item.get("return_on_failure") or ""
        ).strip(),
        "preconditions": list(_strings(item.get("preconditions"))),
        "memory_reads": list(memory_reads),
        "memory_writes": list(memory_writes),
        "writes_on_success": list(_strings(
            item.get("writes_on_success")
        )),
        "writes_on_failure": list(_strings(
            item.get("writes_on_failure")
        )),
        "initializes_on_success": list(_strings(
            item.get("initializes_on_success")
        )),
        "initializes_on_failure": list(_strings(
            item.get("initializes_on_failure")
        )),
        "noreturn": bool(item.get("noreturn")),
        "ownership_transfer": str(
            item.get("ownership_transfer") or "none"
        ).strip(),
        "side_effects": list(side_effects),
        "purity": purity,
        "platform_assumptions": list(
            _strings(item.get("platform_assumptions"))
        ),
        "certainty": certainty,
        "reason": str(item.get("reason") or "").strip(),
    }


def canonical_callee(value: str) -> str:
    """Return the stable final component of a C/C++ callee expression."""
    return re.split(r"::|->|\.", value.strip())[-1].split("<", 1)[0]


def _validated_entry(
    payload: Any,
    *,
    key: str,
    project_root: Path,
    case: dict[str, Any],
) -> dict[str, Any] | None:
    if not isinstance(payload, dict):
        return None
    if (
        payload.get("schema_version") != SCHEMA_VERSION
        or payload.get("cache_key") != key
        or payload.get("project_root") != str(project_root)
        or payload.get("provenance") != "llm_candidate"
    ):
        return None
    stored_callee = str(payload.get("callee") or "")
    current_callee = canonical_callee(str(case.get("callee") or ""))
    if stored_callee != current_callee:
        return None
    return normalize_contract(
        payload.get("contract"),
        expected_callee=current_callee,
    )


def _project_directory(root: Path) -> Path:
    slug = _SAFE_PROJECT_RE.sub("-", root.name).strip("-._") or "project"
    fingerprint = hashlib.sha256(
        str(root).encode("utf-8")
    ).hexdigest()[:12]
    return Path(slug) / fingerprint


def _compile_context(command: str, source_file: str) -> str:
    """Drop per-source outputs so reports in one project share contracts."""
    if not command:
        return ""
    try:
        tokens = shlex.split(command)
    except ValueError:
        tokens = command.split()
    source = Path(source_file).expanduser()
    source_forms = {
        str(source),
        str(source.resolve()) if source_file else "",
        source.name if source_file else "",
    }
    normalized: list[str] = []
    skip_next = False
    for token in tokens:
        if skip_next:
            skip_next = False
            continue
        if token in _SAFE_COMPILE_FLAGS_WITH_ARGUMENT:
            skip_next = True
            continue
        if token == "-c" or token in source_forms:
            continue
        if token.startswith("-o") and token != "-o":
            continue
        normalized.append(token)
    return " ".join(normalized)


def _normalize_expression(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def _strings(value: Any) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        return ()
    return tuple(
        str(item).strip()
        for item in value
        if str(item).strip()
    )


def _same_callee(left: str, right: str) -> bool:
    return bool(
        left
        and right
        and canonical_callee(left) == canonical_callee(right)
    )


__all__ = [
    "ExternalCalleeContractCache",
    "ExternalContractCacheStats",
    "canonical_callee",
    "normalize_contract",
]
