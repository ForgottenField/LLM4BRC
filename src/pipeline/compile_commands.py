"""Project-local compile-database discovery, generation, and validation.

Tree-sitter does not expand C/C++ macros.  The syntax backend therefore asks
the compiler to preprocess each report-relevant translation unit before parsing
it.  A user-supplied ``compile_commands.json`` remains authoritative.  When it
is absent, this module reconstructs a conservative database from the compiler
invocation embedded in the reports, maps the analysis host's paths into the
selected project tree, and validates every generated entry with the local
compiler and Tree-sitter.

The LLM is a fallback, not the primary extractor: it is used only after
deterministic reconstruction fails validation.  Its response is schema-checked
and path-confined, and it is never trusted until the same compiler and parser
validation succeeds.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import sysconfig
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Sequence

from llm_client.base import LLMConfig, LLMRequest
from llm_client.factory import ProviderFactory
from report_frontend import ReportFrontend, ReportRef
from report_frontend.adapters.csa_html import CsaHtmlAdapter
from tree_sitter_backend import (
    COMPILE_COMMANDS_NAME,
    CompileDatabase,
    CompileDatabaseError,
    TreeSitterBackend,
)

from pipeline.io import write_json_atomic

logger = logging.getLogger(__name__)

_SOURCE_SUFFIXES = frozenset({
    ".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".ic",
    ".inl", ".ipp", ".tcc",
})
_HEADER_SUFFIXES = frozenset({
    ".h", ".hh", ".hpp", ".hxx", ".ic", ".inl", ".ipp", ".tcc",
})
_COMPILER_RE = re.compile(
    r"^(?:clang|gcc|g\+\+|clang\+\+)(?:[-/][\w.]+)?$",
    re.IGNORECASE,
)
_PATH_FLAGS = frozenset({
    "-I", "-isystem", "-iquote", "-idirafter", "-include", "-imacros",
})
_VALUE_FLAGS = frozenset({"-D", "-U", "-std", "-x"})
_PLAIN_PREPROCESS_FLAGS = frozenset({
    "-ansi", "-nostdinc", "-nostdinc++", "-undef", "-pthread",
    "-fexceptions", "-fcxx-exceptions", "-fno-exceptions", "-fno-rtti",
    "-fms-extensions", "-fno-ms-extensions", "-fopenmp", "-fopenmp-simd",
})
_SAFE_DEFINE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:=.*)?$")
_MAX_FUNCTION_WARNINGS = 12
_SYSTEM_INCLUDE_PREFIXES = frozenset({
    "arpa", "asm", "bits", "EGL", "GL", "linux", "mach", "netinet",
    "openssl", "sys", "unicode", "X11",
})


class CompileCommandsError(RuntimeError):
    """A compile database cannot be discovered, generated, or validated."""


@dataclass(frozen=True)
class CompileCommandsResult:
    """How a project's compile database was obtained."""

    path: Path
    generated: bool
    source: str
    report_count: int = 0
    entry_count: int = 0
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "generated": self.generated,
            "source": self.source,
            "report_count": self.report_count,
            "entry_count": self.entry_count,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class ReportCommand:
    """Preprocessing-relevant state extracted from one report invocation."""

    source_file: Path | None
    directory: Path
    flags: tuple[str, ...]
    language: str


@dataclass
class ReportEvidence:
    """Local source files and locations supported by one report."""

    report: ReportRef
    command: ReportCommand | None
    source_files: list[Path] = field(default_factory=list)
    targets: list[tuple[Path, int, str]] = field(default_factory=list)


@dataclass(frozen=True)
class _LLMProposal:
    compiler: str
    std: str
    defines: tuple[str, ...]
    undefines: tuple[str, ...]
    include_paths: tuple[Path, ...]
    force_includes: tuple[Path, ...]

    def flags(self, source_root: Path, language: str = "cpp") -> tuple[str, ...]:
        flags: list[str] = []
        if self.std and language != "c":
            flags.append(f"-std={self.std}")
        for value in self.defines:
            flags.append(f"-D{value}")
        for value in self.undefines:
            flags.append(f"-U{value}")
        for path in self.include_paths:
            flags.extend(("-isystem", str(path)))
        for path in self.force_includes:
            flags.extend(("-include", str(path)))
        return tuple(flags)


def discover_compile_commands(
    source_root: str | Path,
    *,
    explicit_path: str | Path | None = None,
) -> tuple[Path | None, str, tuple[str, ...]]:
    """Find the database used for *source_root*.

    An explicit path always wins.  Otherwise the project-root file is preferred,
    followed by the shallowest database discovered below the project.  A
    recursive search keeps the contract "the input project directory is the
    source boundary" while still accepting conventional ``build/`` databases.
    """
    root = Path(source_root).expanduser().resolve()
    if explicit_path is not None:
        path = Path(explicit_path).expanduser().resolve()
        return path, "explicit", ()

    root_file = root / COMPILE_COMMANDS_NAME
    if root_file.is_file():
        return root_file, "project-root", ()

    found: list[Path] = []
    for directory, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            name for name in dirnames
            if name not in {".git", ".hg", ".svn", "__pycache__", ".venv"}
        )
        if COMPILE_COMMANDS_NAME in filenames:
            found.append(Path(directory) / COMPILE_COMMANDS_NAME)
    if not found:
        return None, "", ()

    found.sort(key=lambda path: (len(path.relative_to(root).parts), str(path)))
    warning = ""
    if len(found) > 1:
        warning = (
            f"found {len(found)} compile databases below {root}; using the "
            f"shallowest ({found[0]}). Pass --compile-commands to choose one."
        )
        logger.warning(warning)
    return found[0].resolve(), "discovered", (warning,) if warning else ()


def compile_commands_for_root(args: Any, source_root: str | Path) -> Path | None:
    """Return the per-project database selected during CLI preflight."""
    root = Path(source_root).expanduser().resolve()
    mapping = getattr(args, "compile_commands_by_root", None) or {}
    for key, value in mapping.items():
        try:
            mapped_root = Path(key).expanduser().resolve()
        except (OSError, TypeError):
            continue
        if mapped_root == root:
            return Path(value).expanduser().resolve()
    explicit = getattr(args, "compile_commands", None)
    return Path(explicit).expanduser().resolve() if explicit else None


def ensure_compile_commands(
    source_root: str | Path,
    reports: Sequence[ReportRef],
    *,
    explicit_path: str | Path | None = None,
    auto_generate: bool = True,
    report_format: str | None = None,
    args: Any | None = None,
    llm_provider: Any | None = None,
    allow_llm: bool = True,
    timeout: float = 30.0,
) -> CompileCommandsResult:
    """Return a validated database, generating it when the project has none.

    ``auto_generate=False`` makes a missing database a preflight error and keeps
    the manual-input workflow available.  Existing databases are never
    overwritten; they are validated against every source file the reports name.
    """
    root = Path(source_root).expanduser().resolve()
    found, discovery_source, warnings = discover_compile_commands(
        root, explicit_path=explicit_path,
    )
    missing_message = (
        f"compile database not found under {root}; a manual "
        f"{COMPILE_COMMANDS_NAME} can be supplied at the project root or with "
        "--compile-commands <path>."
    )
    if found is None and not auto_generate:
        raise CompileCommandsError(
            missing_message + " Automatic generation is disabled by "
            "--no-auto-compile-commands."
        )

    evidence = _collect_evidence(root, reports, report_format=report_format)
    target_files = _all_source_files(evidence)
    if found is not None:
        available_files, missing_files = _partition_database_files(
            found, target_files,
        )
        existing_warnings = list(warnings)
        if missing_files:
            existing_warnings.append(
                f"the existing compile database has no entry for {len(missing_files)} "
                "report source file(s): "
                + ", ".join(str(path) for path in missing_files[:8])
            )
        if not available_files:
            raise CompileCommandsError(
                f"compile database {found} has no entry for any report source "
                f"file under {root}"
            )
        available_set = set(available_files)
        validation = validate_compile_commands(
            found,
            root,
            target_files=available_files,
            targets=[
                target for target in _all_targets(evidence)
                if target[0] in available_set
            ],
            timeout=timeout,
            strict=False,
        )
        return CompileCommandsResult(
            path=found,
            generated=False,
            source=discovery_source,
            report_count=len(reports),
            entry_count=validation["entry_count"],
            warnings=tuple(existing_warnings) + tuple(validation["warnings"]),
        )

    print(
        f"⚠️  {missing_message}\n"
        "   Reconstruction from report commands is enabled by default; the "
        "result will be validated before use.",
    )
    source, entries, validation = _install_generated_database(
        root,
        evidence,
        destination=root / COMPILE_COMMANDS_NAME,
        overwrite=False,
        args=args,
        llm_provider=llm_provider,
        allow_llm=allow_llm,
        allow_partial=False,
        timeout=timeout,
    )
    return CompileCommandsResult(
        path=root / COMPILE_COMMANDS_NAME,
        generated=True,
        source=source,
        report_count=len(reports),
        entry_count=len(entries),
        warnings=warnings + tuple(validation["warnings"]),
    )


def generate_compile_commands(
    source_root: str | Path,
    reports: Sequence[ReportRef],
    *,
    output_path: str | Path | None = None,
    overwrite: bool = False,
    report_format: str | None = None,
    args: Any | None = None,
    llm_provider: Any | None = None,
    allow_llm: bool = True,
    allow_partial: bool = False,
    timeout: float = 30.0,
) -> CompileCommandsResult:
    """Generate a fresh, validated database for offline experiment setup.

    Unlike :func:`ensure_compile_commands`, this entry point always reconstructs
    from reports.  Replacement is atomic and optional; an existing database is
    preserved unless ``overwrite=True`` and the candidate passes validation.
    """
    root = Path(source_root).expanduser().resolve()
    destination = (
        Path(output_path).expanduser().resolve()
        if output_path is not None
        else root / COMPILE_COMMANDS_NAME
    )
    if destination.exists() and not overwrite:
        raise CompileCommandsError(
            f"compile database already exists: {destination}; pass overwrite=True "
            "to replace it after validation"
        )
    evidence = _collect_evidence(root, reports, report_format=report_format)
    source, entries, validation = _install_generated_database(
        root,
        evidence,
        destination=destination,
        overwrite=overwrite,
        args=args,
        llm_provider=llm_provider,
        allow_llm=allow_llm,
        allow_partial=allow_partial,
        timeout=timeout,
    )
    return CompileCommandsResult(
        path=destination,
        generated=True,
        source=source,
        report_count=len(reports),
        entry_count=len(entries),
        warnings=tuple(validation["warnings"]),
    )


def build_compile_database(
    source_root: str | Path,
    evidence: Sequence[ReportEvidence],
) -> list[dict[str, Any]]:
    """Build conservative entries from report invocations and local references."""
    root = Path(source_root).resolve()
    fallback_flags = _fallback_flags(root, evidence)
    by_file: dict[Path, tuple[tuple[str, ...], str]] = {}
    for item in evidence:
        flags = (
            _with_local_external_includes(root, item.command.flags)
            if item.command is not None
            else fallback_flags
        )
        for source_file in item.source_files:
            if not _is_source_file(source_file):
                continue
            language_hint = item.command.language if item.command is not None else ""
            by_file.setdefault(source_file, (flags, language_hint))

    entries: list[dict[str, Any]] = []
    for source_file in sorted(by_file, key=str):
        flags, language_hint = by_file[source_file]
        flags = _with_standalone_header_define(source_file, flags)
        flags = _with_standalone_header_include(source_file, flags)
        flags = _with_openmp_header_dir(flags)
        flags = _with_project_include_roots(root, source_file, flags)
        language = _source_language(source_file, language_hint)
        compiler = _available_compiler(language, flags)
        arguments = [
            compiler,
            *flags,
            "-x",
            _language_mode(source_file, language_hint),
            str(source_file),
            "-c",
        ]
        entries.append({
            "directory": str(root),
            "file": str(source_file),
            "arguments": arguments,
        })
    if not entries:
        raise CompileCommandsError(
            f"no project source files resolved from the reports for {root}"
        )
    return entries


def validate_compile_commands(
    database_path: str | Path,
    source_root: str | Path,
    *,
    target_files: Iterable[Path],
    targets: Iterable[tuple[Path, int, str]] = (),
    timeout: float = 30.0,
    strict: bool = True,
) -> dict[str, Any]:
    """Preprocess and Tree-sitter parse every database entry.

    Strict validation fails on a missing entry or compiler/preprocessor
    failure.  Parse diagnostics and locations that cannot be attributed to a
    parsed function are retained as warnings because syntactic recovery or a
    macro-heavy header does not by itself make the database unsafe.
    """
    root = Path(source_root).resolve()
    database = CompileDatabase.load(database_path)
    files = sorted({Path(path).resolve() for path in target_files}, key=str)
    if not files:
        raise CompileCommandsError(
            f"reports for {root} did not resolve any local source files"
        )
    for source_file in files:
        try:
            database.command_for(source_file)
        except CompileDatabaseError as exc:
            raise CompileCommandsError(str(exc)) from exc

    index = TreeSitterBackend().build_index(
        files,
        root,
        compile_commands=database_path,
        preprocess_timeout=timeout,
    )
    warnings: list[str] = []
    preprocess_errors = [
        error for error in index.errors if error.get("kind") == "preprocess"
    ]
    if preprocess_errors:
        detail = "; ".join(
            f"{Path(error.get('file', '')).name}: {error.get('error', '')}"
            for error in preprocess_errors[:6]
        )
        message = (
            f"preprocessing failed for {len(preprocess_errors)} file(s): {detail}"
        )
        if strict:
            raise CompileCommandsError(message)
        warnings.append(message)
    if len(index.files) != len(files):
        missing = sorted(str(path) for path in files if str(path) not in index.files)
        message = (
            "Tree-sitter did not parse every compile-database entry: "
            + ", ".join(missing[:6])
        )
        if strict:
            raise CompileCommandsError(message)
        warnings.append(message)
    if not index.files:
        raise CompileCommandsError(
            "no compile-database entry could be preprocessed and parsed"
        )

    missing_function_count = 0
    for source_file, line, function in targets:
        if str(source_file) not in index.files:
            continue
        resolution = index.resolve_function(
            str(source_file), line, function,
        )
        parsed_function = resolution.function
        if parsed_function is None:
            missing_function_count += 1
            if missing_function_count <= _MAX_FUNCTION_WARNINGS:
                warnings.append(
                    f"report location {source_file}:{line} was not attributed "
                    "to a parsed function after preprocessing"
                )
        elif resolution.status in {"outer_only", "name_only"}:
            warnings.append(
                f"reported function {function!r} resolves only to "
                f"{parsed_function.qualified_name!r} ({resolution.status}) at "
                f"{source_file}:{line}"
            )
        elif resolution.status == "ambiguous":
            warnings.append(
                f"reported function {function!r} has multiple function "
                f"candidates at {source_file}:{line}"
            )
    if missing_function_count > _MAX_FUNCTION_WARNINGS:
        warnings.append(
            f"{missing_function_count - _MAX_FUNCTION_WARNINGS} additional "
            "report locations were not attributed to parsed functions"
        )

    parse_error_files = [
        path for path, info in index.files.items() if info.get("has_error")
    ]
    if parse_error_files:
        warnings.append(
            f"Tree-sitter reported parse diagnostics in {len(parse_error_files)} "
            "file(s); inspect them before relying on macro-sensitive functions"
        )
    return {
        "entry_count": len(database.commands),
        "parsed_files": len(index.files),
        "parsed_functions": len(index.functions),
        "warnings": warnings,
    }


def _collect_evidence(
    source_root: Path,
    reports: Sequence[ReportRef],
    *,
    report_format: str | None,
) -> list[ReportEvidence]:
    frontend = ReportFrontend(
        source_root=str(source_root), report_format=report_format,
    )
    evidence: list[ReportEvidence] = []
    for ref in reports:
        try:
            loaded = frontend.load(ref)
        except Exception as exc:  # noqa: BLE001 - make preflight actionable
            raise CompileCommandsError(
                f"cannot derive compile evidence from {ref.path}: {exc}"
            ) from exc

        command = None
        if ref.path.suffix.lower() in {".html", ".htm"}:
            try:
                html = ref.path.read_text(encoding="utf-8", errors="replace")
            except OSError as exc:
                raise CompileCommandsError(
                    f"cannot read report command from {ref.path}: {exc}"
                ) from exc
            raw_command = CsaHtmlAdapter.extract_compile_command(html)
            if raw_command:
                command = _parse_report_command(raw_command, source_root)

        source_files: list[Path] = []
        targets: list[tuple[Path, int, str]] = []
        for reference in loaded.code.references(loaded.finding):
            resolution = reference.resolution
            if not getattr(resolution, "is_usable", False) or resolution.local is None:
                continue
            local = Path(resolution.local).resolve()
            if not local.is_file():
                continue
            source_files.append(local)
            targets.append((
                local,
                int(reference.line),
                str(loaded.finding.function or "")
                if reference.role == "bug_file" else "",
            ))
        if command is not None and command.source_file is not None:
            source_files.append(command.source_file)
        evidence.append(ReportEvidence(
            report=ref,
            command=command,
            source_files=list(dict.fromkeys(source_files)),
            targets=targets,
        ))
    return evidence


def _parse_report_command(command: str, source_root: Path) -> ReportCommand | None:
    try:
        arguments = shlex.split(command)
    except ValueError:
        return None
    while arguments and Path(arguments[0]).name in {"ccache", "sccache", "distcc"}:
        arguments.pop(0)
    if not arguments or not _COMPILER_RE.match(Path(arguments[0]).name):
        return None
    arguments = arguments[1:]

    debug_directory = next(
        (
            item.split("=", 1)[1]
            for item in arguments
            if item.startswith("-fdebug-compilation-dir=")
        ),
        "",
    )
    command_directory = _map_project_path(
        source_root, debug_directory, source_root, allow_system=True,
    )
    if command_directory is None or not command_directory.is_dir():
        command_directory = source_root

    language = "c"
    for index, item in enumerate(arguments[:-1]):
        if item == "-x":
            language = arguments[index + 1].lower()
            break

    raw_source = next(
        (
            item for item in reversed(arguments)
            if Path(item).suffix.lower() in _SOURCE_SUFFIXES
        ),
        "",
    )
    source_file = _map_project_path(
        source_root, raw_source, command_directory, allow_system=False,
    )
    if source_file is not None and not source_file.is_file():
        source_file = None

    flags = _preprocessing_flags(
        arguments,
        source_root=source_root,
        command_directory=command_directory,
        raw_source=raw_source,
    )
    return ReportCommand(
        source_file=source_file,
        directory=command_directory,
        flags=flags,
        language=language,
    )


def _preprocessing_flags(
    arguments: Sequence[str],
    *,
    source_root: Path,
    command_directory: Path,
    raw_source: str,
) -> tuple[str, ...]:
    flags: list[str] = []
    index = 0
    while index < len(arguments):
        item = arguments[index]
        if item in {"-internal-isystem", "-internal-externc-isystem", "-resource-dir"}:
            index += 2
            continue
        if item == "-fdebug-compilation-dir" or item.startswith(
            "-fdebug-compilation-dir="
        ):
            index += 1 if "=" in item else 2
            continue
        if item in _PATH_FLAGS:
            value = arguments[index + 1] if index + 1 < len(arguments) else ""
            mapped = _map_project_path(
                source_root,
                value,
                command_directory,
                allow_system=True,
            )
            if mapped is not None and mapped.exists():
                flags.extend((item, str(mapped)))
            index += 2
            continue
        if item.startswith("-I") and len(item) > 2:
            mapped = _map_project_path(
                source_root,
                item[2:],
                command_directory,
                allow_system=True,
            )
            if mapped is not None and mapped.exists():
                flags.extend(("-I", str(mapped)))
            index += 1
            continue
        if item in _VALUE_FLAGS:
            if item == "-x":
                index += 2
                continue
            value = arguments[index + 1] if index + 1 < len(arguments) else ""
            if value:
                flags.extend((item, value))
            index += 2
            continue
        if item.startswith(("-D", "-U", "-std=")):
            flags.append(item)
            index += 1
            continue
        if item in _PLAIN_PREPROCESS_FLAGS or item.startswith("-fgnuc-version="):
            flags.append(item)
            index += 1
            continue
        if raw_source and (
            item == raw_source
            or (not item.startswith("-") and Path(item).suffix.lower() in _SOURCE_SUFFIXES)
        ):
            index += 1
            continue
        index += 1
    return tuple(flags)


def _map_project_path(
    source_root: Path,
    value: str,
    base: Path,
    *,
    allow_system: bool,
) -> Path | None:
    """Map an analysis-host path into the selected project tree."""
    if not value or value.startswith("<") and value.endswith(">"):
        return None
    raw = Path(os.path.normpath(value)).expanduser()
    if raw.is_absolute():
        resolved = _resolve_existing(raw)
        if resolved is not None and _within(resolved, source_root):
            return resolved
        if allow_system and resolved is not None and _is_system_path(resolved):
            return resolved
        tail = tuple(
            part for part in Path(str(raw).replace("\\", "/")).parts
            if part not in {"", "/", ".", ".."}
        )
        candidates: list[Path] = []
    else:
        candidate = _resolve_existing(base / raw)
        if candidate is not None and _within(candidate, source_root):
            return candidate
        tail = tuple(
            part for part in Path(str(raw).replace("\\", "/")).parts
            if part not in {"", ".", ".."}
        )
        candidates = []

    project_name = source_root.name.lower()
    for index, part in enumerate(tail):
        normalized = part.lower()
        if normalized == project_name or normalized.startswith(project_name + "-"):
            candidates.append(source_root.joinpath(*tail[index + 1:]))
    for index in range(len(tail)):
        candidates.append(source_root.joinpath(*tail[index:]))

    for candidate in dict.fromkeys(candidates):
        resolved = _resolve_existing(candidate)
        if resolved is not None and _within(resolved, source_root):
            return resolved
    return None


def _resolve_existing(path: Path) -> Path | None:
    try:
        resolved = path.resolve()
    except OSError:
        return None
    return resolved if resolved.exists() else None


def _within(path: Path, root: Path) -> bool:
    try:
        return path.resolve().is_relative_to(root.resolve())
    except (OSError, ValueError):
        return False


def _is_system_path(path: Path) -> bool:
    parts = path.parts
    return parts[:2] == ("/", "usr") or len(parts) > 2 and parts[1] == "usr"


def _with_local_external_includes(root: Path, flags: Sequence[str]) -> tuple[str, ...]:
    """Add project-local dependency headers, replacing host-only dependency roots."""
    augmented = list(flags)
    existing = set(augmented)
    external = root / "_external" / "include"
    candidates = [
        external,
        external / "c++",
        external / "x86_64-linux-gnu" / "c++",
    ]
    for path in reversed(candidates):
        if path.is_dir() and str(path) not in existing:
            augmented.extend(("-isystem", str(path)))
            existing.add(str(path))
    return tuple(augmented)


def _fallback_flags(root: Path, evidence: Sequence[ReportEvidence]) -> tuple[str, ...]:
    flags: list[str] = []
    seen: set[str] = set()
    for item in evidence:
        if item.command is None:
            continue
        for token in item.command.flags:
            if token not in seen:
                flags.append(token)
                seen.add(token)
    common = [
        root,
        root / "include",
        root / "src",
        root / "src" / "include",
    ]
    for path in common:
        if path.is_dir() and f"-I\0{path}" not in seen:
            flags.extend(("-I", str(path)))
            seen.add(f"-I\0{path}")
    return _with_local_external_includes(root, flags)


def _all_source_files(evidence: Sequence[ReportEvidence]) -> list[Path]:
    return list(dict.fromkeys(
        source
        for item in evidence
        for source in item.source_files
        if _is_source_file(source)
    ))


def _is_source_file(path: Path) -> bool:
    """Accept extensionless standard-library headers named by reports."""
    return path.suffix.lower() in _SOURCE_SUFFIXES or (
        not path.suffix and path.is_file()
    )


def _partition_database_files(
    database_path: Path,
    source_files: Sequence[Path],
) -> tuple[list[Path], list[Path]]:
    """Split report files by whether an existing database has an entry."""
    database = CompileDatabase.load(database_path)
    available: list[Path] = []
    missing: list[Path] = []
    for path in source_files:
        try:
            database.command_for(path)
        except CompileDatabaseError:
            missing.append(path)
        else:
            available.append(path)
    return available, missing


def _all_targets(
    evidence: Sequence[ReportEvidence],
) -> list[tuple[Path, int, str]]:
    targets = [
        (path, line, function)
        for item in evidence
        for path, line, function in item.targets
        if line > 0 and function
    ]
    return list(dict.fromkeys(targets))


def _language_mode(source_file: Path, hint: str = "") -> str:
    language = _source_language(source_file, hint)
    if source_file.suffix.lower() in _HEADER_SUFFIXES or not source_file.suffix:
        return "c-header" if language == "c" else "c++-header"
    return "c" if language == "c" else "c++"


def _source_language(source_file: Path, hint: str = "") -> str:
    normalized = (hint or "").strip().lower()
    if source_file.suffix.lower() == ".c":
        return "c"
    if normalized.startswith(("c++", "cpp")):
        return "cpp"
    if normalized in {"c", "c-header"}:
        return "c"
    return "cpp"


def _available_compiler(language: str, flags: Sequence[str] = ()) -> str:
    preferred = ("clang", "gcc") if language == "c" else (
        "clang++", "g++", "c++",
    )
    for name in preferred:
        found = shutil.which(name)
        if found:
            return found
    raise CompileCommandsError(
        f"no local {'C' if language == 'c' else 'C++'} compiler found"
    )


@lru_cache(maxsize=1)
def _gcc_header_dir() -> str:
    for compiler in ("g++", "gcc"):
        executable = shutil.which(compiler)
        if not executable:
            continue
        try:
            result = subprocess.run(
                [executable, "-print-file-name=include"],
                check=False,
                capture_output=True,
                text=True,
                timeout=5,
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        path = Path(result.stdout.strip())
        if result.returncode == 0 and path.is_dir():
            return str(path.resolve())
    return ""


def _with_openmp_header_dir(flags: Sequence[str]) -> tuple[str, ...]:
    if "-fopenmp" not in flags:
        return tuple(flags)
    include_dir = _gcc_header_dir()
    if not include_dir or include_dir in flags:
        return tuple(flags)
    if not (Path(include_dir) / "omp.h").is_file():
        return tuple(flags)
    return (*flags, "-isystem", include_dir)


@lru_cache(maxsize=8)
def _project_file_index(source_root: Path) -> dict[str, tuple[Path, ...]]:
    by_name: dict[str, list[Path]] = {}
    for path in source_root.rglob("*"):
        if not path.is_file():
            continue
        try:
            relative = path.relative_to(source_root)
        except ValueError:
            continue
        if ".git" in relative.parts:
            continue
        by_name.setdefault(path.name, []).append(path.resolve())
    return {
        name: tuple(sorted(paths, key=str))
        for name, paths in by_name.items()
    }


def _with_project_include_roots(
    source_root: Path,
    source_file: Path,
    flags: Sequence[str],
) -> tuple[str, ...]:
    """Resolve project-local includes that report commands omitted."""
    try:
        text = source_file.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return tuple(flags)
    include_pairs = {
        (match.group(1), match.group(2).replace("\\", "/"))
        for match in re.finditer(
            r'^\s*#\s*include\s*([<"])([^>"]+)[>"]', text, re.MULTILINE,
        )
    }
    all_include_names = {name for _, name in include_pairs}
    include_names = set()
    for delimiter, name in include_pairs:
        first = name.split("/", 1)[0]
        if delimiter == '"' or (
            "/" in name and first not in _SYSTEM_INCLUDE_PREFIXES
        ):
            include_names.add(name)
    if not all_include_names:
        return tuple(flags)

    index = _project_file_index(source_root)
    added = list(flags)
    existing = set(added)
    additions: list[Path] = []
    if "Python.h" in all_include_names:
        python_include = Path(sysconfig.get_path("include"))
        if (python_include / "Python.h").is_file():
            additions.append(python_include.resolve())
    for include_name in sorted(include_names):
        parts = tuple(
            part for part in include_name.split("/") if part not in {"", "."}
        )
        if not parts:
            continue
        candidates = list(index.get(parts[-1], ()))
        if "/" in include_name:
            candidates = [
                path
                for path in candidates
                if tuple(path.parts[-len(parts):]) == parts
            ]
        if len(candidates) != 1:
            continue
        include_root = candidates[0]
        for _ in parts:
            include_root = include_root.parent
        if include_root.is_dir() and str(include_root) not in existing:
            additions.append(include_root)
            existing.add(str(include_root))
    for include_root in additions[:64]:
        added.extend(("-I", str(include_root)))
    return tuple(added)


def _with_standalone_header_define(
    source_file: Path,
    flags: Sequence[str],
) -> tuple[str, ...]:
    """Satisfy an intentional ``#ifndef X / #error`` include-only guard."""
    if source_file.suffix.lower() not in _HEADER_SUFFIXES:
        return tuple(flags)
    try:
        lines = source_file.read_text(
            encoding="utf-8", errors="replace",
        ).splitlines()[:200]
    except OSError:
        return tuple(flags)
    guard = ""
    for index, line in enumerate(lines):
        match = re.match(r"\s*#\s*ifndef\s+([A-Za-z_]\w*)\s*$", line)
        if not match:
            continue
        for following in lines[index + 1:index + 8]:
            if re.match(r"\s*#\s*(?:define|endif)\b", following):
                break
            if re.match(r"\s*#\s*error\b", following):
                guard = match.group(1)
                break
        if guard:
            break
    if not guard:
        return tuple(flags)
    define = f"-D{guard}"
    return tuple(flags) if define in flags else (*flags, define)


def _with_standalone_header_include(
    source_file: Path,
    flags: Sequence[str],
) -> tuple[str, ...]:
    """Add a nearby generated config used by headers outside their normal TU."""
    if source_file.suffix.lower() not in _HEADER_SUFFIXES:
        return tuple(flags)
    added = list(flags)
    for parent in source_file.parents[:8]:
        config = parent / "jemalloc_internal_defs.h"
        secp_header = parent / "include" / "secp256k1.h"
        for candidate, include_root in (
            (config, None),
            (secp_header, secp_header.parent),
        ):
            if not candidate.is_file():
                continue
            include = str(candidate.resolve())
            if include_root is not None and str(include_root) not in added:
                added.extend(("-I", str(include_root.resolve())))
            if include not in added:
                added.extend(("-include", include))
        if len(added) != len(flags):
            break
    return tuple(added)


def _install_generated_database(
    source_root: Path,
    evidence: Sequence[ReportEvidence],
    *,
    destination: Path,
    overwrite: bool,
    args: Any | None,
    llm_provider: Any | None,
    allow_llm: bool,
    allow_partial: bool,
    timeout: float,
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """Generate, validate, and atomically install one compile database."""
    if destination.exists() and not overwrite:
        raise CompileCommandsError(
            f"compile database already exists: {destination}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.parent / f".{destination.name}.generated.json"
    temporary.unlink(missing_ok=True)
    target_files = _all_source_files(evidence)
    targets = _all_targets(evidence)

    deterministic_error = ""
    entries: list[dict[str, Any]] = []
    try:
        entries = build_compile_database(source_root, evidence)
        validation = _write_and_validate(
            temporary,
            source_root,
            entries,
            target_files=target_files,
            targets=targets,
            timeout=timeout,
        )
    except (CompileCommandsError, CompileDatabaseError, OSError) as exc:
        deterministic_error = str(exc)
        logger.warning(
            "deterministic compile-database generation failed for %s: %s",
            source_root, exc,
        )
        temporary.unlink(missing_ok=True)
        if allow_partial:
            try:
                entries, dropped = _filter_valid_entries(
                    entries, temporary, source_root, timeout=timeout,
                )
                if entries:
                    filtered_files = {Path(entry["file"]) for entry in entries}
                    validation = _write_and_validate(
                        temporary,
                        source_root,
                        entries,
                        target_files=[
                            path for path in target_files
                            if path in filtered_files
                        ],
                        targets=[
                            target for target in targets
                            if target[0] in filtered_files
                        ],
                        timeout=timeout,
                    )
                    validation["warnings"].append(
                        _partial_warning(dropped),
                    )
                    os.replace(temporary, destination)
                    return "report-command-partial", entries, validation
            except (CompileCommandsError, CompileDatabaseError, OSError):
                temporary.unlink(missing_ok=True)
    else:
        os.replace(temporary, destination)
        return "report-command", entries, validation

    if not allow_llm:
        raise CompileCommandsError(
            "automatic compile-database generation failed and the LLM fallback "
            f"is disabled: {deterministic_error}"
        )
    provider = llm_provider or _provider_from_args(args)
    if provider is None:
        raise CompileCommandsError(
            "automatic compile-database generation failed and no LLM provider "
            f"is available: {deterministic_error}. Supply a project-local "
            f"{COMPILE_COMMANDS_NAME} with --compile-commands."
        )
    try:
        proposal = _ask_llm(
            provider,
            source_root,
            evidence,
            deterministic_error,
            args=args,
        )
        entries = _entries_from_proposal(source_root, evidence, proposal)
        try:
            validation = _write_and_validate(
                temporary,
                source_root,
                entries,
                target_files=target_files,
                targets=targets,
                timeout=timeout,
            )
        except (CompileCommandsError, CompileDatabaseError, OSError):
            temporary.unlink(missing_ok=True)
            if not allow_partial:
                raise
            entries, dropped = _filter_valid_entries(
                entries, temporary, source_root, timeout=timeout,
            )
            if not entries:
                raise
            filtered_files = {Path(entry["file"]) for entry in entries}
            validation = _write_and_validate(
                temporary,
                source_root,
                entries,
                target_files=[
                    path for path in target_files if path in filtered_files
                ],
                targets=[
                    target for target in targets if target[0] in filtered_files
                ],
                timeout=timeout,
            )
            validation["warnings"].append(_partial_warning(dropped))
        os.replace(temporary, destination)
    except Exception as exc:  # noqa: BLE001 - convert every fallback failure
        temporary.unlink(missing_ok=True)
        raise CompileCommandsError(
            "automatic compile-database generation failed. "
            f"Deterministic error: {deterministic_error}. "
            f"LLM fallback error: {type(exc).__name__}: {exc}"
        ) from exc
    return "report-command+llm", entries, validation


def _filter_valid_entries(
    entries: Sequence[dict[str, Any]],
    temporary: Path,
    source_root: Path,
    *,
    timeout: float,
) -> tuple[list[dict[str, Any]], list[tuple[Path, str]]]:
    """Keep only entries the local compiler can preprocess."""
    write_json_atomic(temporary, list(entries))
    database = CompileDatabase.load(temporary)
    valid: list[dict[str, Any]] = []
    dropped: list[tuple[Path, str]] = []
    for entry in entries:
        source_file = Path(str(entry.get("file", ""))).resolve()
        try:
            database.preprocess(source_file, timeout=timeout)
        except (CompileDatabaseError, OSError) as exc:
            dropped.append((source_file, str(exc)))
        else:
            valid.append(entry)
    temporary.unlink(missing_ok=True)
    return valid, dropped


def _partial_warning(dropped: Sequence[tuple[Path, str]]) -> str:
    names = ", ".join(str(path) for path, _ in dropped[:10])
    suffix = f"; {len(dropped) - 10} more" if len(dropped) > 10 else ""
    return (
        f"partial compile database: excluded {len(dropped)} source file(s) "
        f"that failed preprocessing: {names}{suffix}"
    )


def _write_and_validate(
    database_path: Path,
    source_root: Path,
    entries: Sequence[dict[str, Any]],
    *,
    target_files: Iterable[Path],
    targets: Iterable[tuple[Path, int, str]],
    timeout: float,
) -> dict[str, Any]:
    write_json_atomic(database_path, list(entries))
    try:
        return validate_compile_commands(
            database_path,
            source_root,
            target_files=target_files,
            targets=targets,
            timeout=timeout,
        )
    except Exception:
        database_path.unlink(missing_ok=True)
        raise


def _provider_from_args(args: Any | None):
    if args is None or not getattr(args, "api_key", ""):
        return None
    try:
        from llm_client.config import provider_spec

        spec = provider_spec(getattr(args, "provider", "deepseek"))
        return ProviderFactory.create(LLMConfig(
            provider_name=spec.name,
            api_key=args.api_key,
            base_url=getattr(args, "base_url", "") or "",
            default_model=(
                getattr(args, "model", None) or spec.default_model
            ),
            default_max_tokens=2048,
            default_timeout=getattr(args, "llm_timeout", 120.0),
        ))
    except Exception:  # noqa: BLE001 - absent provider is an actionable fallback
        logger.exception("cannot construct LLM provider for compile-database fallback")
        return None


def _ask_llm(
    provider: Any,
    source_root: Path,
    evidence: Sequence[ReportEvidence],
    deterministic_error: str,
    *,
    args: Any | None,
) -> _LLMProposal:
    report_summaries = [
        {
            "report": str(item.report.path),
            "command_directory": (
                str(item.command.directory) if item.command is not None else ""
            ),
            "language": item.command.language if item.command is not None else "",
            "flags": list(item.command.flags) if item.command is not None else [],
            "sources": [str(path) for path in item.source_files[:20]],
        }
        for item in evidence[:12]
    ]
    include_roots = sorted(
        {
            str(path)
            for path in source_root.rglob("include")
            if path.is_dir() and len(path.relative_to(source_root).parts) <= 4
        }
    )[:80]
    response = provider.send(LLMRequest(
        messages=[
            {
                "role": "system",
                "content": (
                    "Generate only preprocessing settings for a C/C++ compile "
                    "database. Return one JSON object and no prose. Use paths "
                    "relative to the project root. Do not emit commands, output "
                    "flags, shell syntax, or paths outside the project."
                ),
            },
            {
                "role": "user",
                "content": json.dumps({
                    "project_root": str(source_root),
                    "project_name": source_root.name,
                    "reports": report_summaries,
                    "preprocessing_error": deterministic_error,
                    "candidate_include_roots": include_roots,
                    "required_schema": {
                        "compiler": "clang++ or clang",
                        "std": "c++17, gnu++14, c11, or empty",
                        "defines": ["NAME", "NAME=value"],
                        "undefines": ["NAME"],
                        "include_paths": ["relative/directory"],
                        "force_includes": ["relative/header.h"],
                    },
                }, indent=2),
            },
        ],
        model=getattr(args, "model", "") if args is not None else "",
        temperature=0.0,
        max_tokens=1600,
        timeout=float(getattr(args, "llm_timeout", 120.0)),
    ))
    return _parse_llm_proposal(response.content, source_root)


def _parse_llm_proposal(content: str, source_root: Path) -> _LLMProposal:
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise CompileCommandsError(f"LLM response is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise CompileCommandsError("LLM response must be a JSON object")

    compiler = str(payload.get("compiler") or "").strip()
    if not _COMPILER_RE.match(Path(compiler).name):
        raise CompileCommandsError(
            f"LLM proposed unsupported compiler {compiler!r}"
        )
    std = str(payload.get("std") or "").strip()
    if std and not re.fullmatch(r"(?:c|gnu|iso9899:)\+*[A-Za-z0-9:]+", std):
        raise CompileCommandsError(f"LLM proposed invalid language standard {std!r}")

    defines = _validated_define_list(payload.get("defines"), "defines")
    undefines = _validated_define_list(payload.get("undefines"), "undefines")
    for value in undefines:
        if "=" in value:
            raise CompileCommandsError(
                f"LLM proposed invalid undefine value {value!r}"
            )
    include_paths = _validated_path_list(
        payload.get("include_paths"), source_root, "include_paths", require_file=False,
    )
    force_includes = _validated_path_list(
        payload.get("force_includes"), source_root, "force_includes", require_file=True,
    )
    return _LLMProposal(
        compiler=Path(compiler).name,
        std=std,
        defines=tuple(defines),
        undefines=tuple(undefines),
        include_paths=tuple(include_paths),
        force_includes=tuple(force_includes),
    )


def _validated_define_list(value: Any, field_name: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise CompileCommandsError(f"LLM field {field_name} must be a string array")
    for item in value:
        if (
            "\n" in item
            or "\r" in item
            or not _SAFE_DEFINE_RE.fullmatch(item)
        ):
            raise CompileCommandsError(
                f"LLM proposed invalid value {item!r} in {field_name}"
            )
    return value


def _validated_path_list(
    value: Any,
    source_root: Path,
    field_name: str,
    *,
    require_file: bool,
) -> list[Path]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise CompileCommandsError(f"LLM field {field_name} must be a string array")
    out: list[Path] = []
    for item in value:
        raw = Path(item)
        if raw.is_absolute():
            raise CompileCommandsError(
                f"LLM proposed an absolute {field_name} path: {item}"
            )
        candidate = (source_root / raw).resolve()
        if not _within(candidate, source_root):
            raise CompileCommandsError(
                f"LLM {field_name} path escapes the project: {item}"
            )
        if require_file and not candidate.is_file():
            raise CompileCommandsError(
                f"LLM {field_name} path is not a file: {item}"
            )
        if not require_file and not candidate.is_dir():
            raise CompileCommandsError(
                f"LLM {field_name} path is not a directory: {item}"
            )
        out.append(candidate)
    return out


def _entries_from_proposal(
    source_root: Path,
    evidence: Sequence[ReportEvidence],
    proposal: _LLMProposal,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for source_file in _all_source_files(evidence):
        hint = ""
        for item in evidence:
            if source_file in item.source_files and item.command is not None:
                hint = item.command.language
                break
        language = _source_language(source_file, hint)
        flags = _with_project_include_roots(
            source_root,
            source_file,
            _with_standalone_header_include(
                source_file,
                _with_standalone_header_define(
                    source_file, proposal.flags(source_root, language),
                ),
            ),
        )
        entries.append({
            "directory": str(source_root),
            "file": str(source_file),
            "arguments": [
                proposal.compiler,
                *flags,
                "-x",
                _language_mode(source_file, hint),
                str(source_file),
                "-c",
            ],
        })
    if not entries:
        raise CompileCommandsError("LLM fallback has no resolved source files")
    return entries


__all__ = [
    "CompileCommandsError",
    "CompileCommandsResult",
    "build_compile_database",
    "compile_commands_for_root",
    "discover_compile_commands",
    "ensure_compile_commands",
    "generate_compile_commands",
    "validate_compile_commands",
]
