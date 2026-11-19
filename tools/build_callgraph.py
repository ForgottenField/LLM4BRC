#!/usr/bin/env python3
"""Build a repository call-graph artifact for entry-closure analysis."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BUILDER = REPO_ROOT / "src/csa_analysis/callgraph/build/call_graph_builder"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True)
    parser.add_argument("--projects-dir", default=str(Path.home() / "csa_reports/project"))
    parser.add_argument("--compile-db")
    parser.add_argument("--output")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    source_root = Path(args.projects_dir) / args.project
    compile_db = (
        Path(args.compile_db)
        if args.compile_db
        else source_root / "compile_commands.json"
    )
    output = (
        Path(args.output)
        if args.output
        else REPO_ROOT / f"callgraph_{args.project}.json"
    )
    if not BUILDER.is_file():
        parser.error(
            f"call-graph builder not found: {BUILDER}; "
            "run src/csa_analysis/callgraph/build.sh first"
        )
    if not compile_db.is_file():
        parser.error(f"compile database not found: {compile_db}")

    command = [
        str(BUILDER),
        "-compile-db",
        str(compile_db),
        "-output",
        str(output),
    ]
    if args.verbose:
        command.append("-verbose")
    result = subprocess.run(command, check=False)
    if result.returncode == 0:
        print(f"Call graph written to {output}")
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
