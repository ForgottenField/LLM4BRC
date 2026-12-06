#!/usr/bin/env python3
"""Run the integrated analyzer on reports LLM4SA did not fully resolve."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
LLM4SA_RESULTS = Path("/workspace/LLM4SA/CSA_results")
REPORTS_ROOT = Path("/workspace/dataset/csa_report/confirmed_reports")
PROJECTS_ROOT = Path("/workspace/dataset/project")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-root",
        type=Path,
        default=REPO_ROOT / "output" / "llm4sa_failure_subset",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="Zero-based index in the selected report list.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Maximum reports to run after start-index; 0 means all.",
    )
    parser.add_argument(
        "--stage5-max-paths",
        type=int,
        default=0,
        help=(
            "Maximum Stage 5 paths; 0 uses exhaustive unsat-core-guided "
            "exploration."
        ),
    )
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument(
        "--selection",
        choices=("unknown_votes", "report_failures"),
        default="unknown_votes",
        help=(
            "unknown_votes selects reports with any unknown LLM4SA vote; "
            "report_failures selects report-level wrong/UNKNOWN outcomes."
        ),
    )
    return parser


def _rows(selection: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in sorted(LLM4SA_RESULTS.glob("*/summary.csv")):
        project = path.parent.name
        for row in csv.DictReader(path.open(encoding="utf-8")):
            unknown_votes = int(float(row.get("votes_unknown", 0) or 0))
            wrong = row.get("predicted") != row.get("expected")
            if selection == "unknown_votes":
                selected = unknown_votes > 0
            else:
                selected = wrong
            if not selected:
                continue
            report_path = REPORTS_ROOT / project / row["original_report"]
            if not report_path.is_file():
                raise FileNotFoundError(report_path)
            rows.append({
                "project": project,
                "case_id": row["case_id"],
                "report": row["original_report"],
                "report_path": str(report_path),
                "gt": row["expected"],
                "expected_verdict": (
                    "TP" if row["expected"] == "real bug" else "FP"
                ),
                "llm4sa_predicted": row["predicted"],
                "llm4sa_unknown_votes": str(unknown_votes),
                "llm4sa_correct": (
                    "true"
                    if row.get("predicted") == row.get("expected")
                    else "false"
                ),
            })
    return rows


def _run_one(row: dict[str, str], args) -> dict[str, str]:
    project_dir = args.output_root / "reports" / row["project"]
    project_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{row['case_id']}_{Path(row['report']).stem}"
    out_path = project_dir / f"{stem}.json"
    summary_path = project_dir / f"{stem}.summary.json"
    log_path = project_dir / f"{stem}.log"
    command = [
        sys.executable,
        str(REPO_ROOT / "run_pipeline.py"),
        "--report",
        row["report_path"],
        "--project",
        row["project"],
        "--projects-dir",
        str(PROJECTS_ROOT),
        "--output",
        str(out_path),
        "--batch-summary",
        str(summary_path),
        "--results-root",
        str(args.output_root / "runs"),
        "--stage5-max-paths",
        str(args.stage5_max_paths),
    ]
    started = time.time()
    try:
        result = subprocess.run(
            command,
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=args.timeout,
            check=False,
        )
        log_path.write_text(
            result.stdout + "\n" + result.stderr,
            encoding="utf-8",
        )
        if (
            not out_path.is_file()
            or out_path.stat().st_mtime < started
        ):
            return {
                **row,
                "tool_verdict": "ERROR",
                "correct": "false",
                "elapsed_sec": f"{time.time() - started:.3f}",
                "total_tokens": "0",
                "error": (
                    f"exit={result.returncode}; output missing or stale; "
                    f"log={log_path}"
                ),
            }
        output = json.loads(out_path.read_text(encoding="utf-8"))
        verdict = str(output.get("verdict", "UNKNOWN"))
        return {
            **row,
            "tool_verdict": verdict,
            "correct": str(verdict == row["expected_verdict"]).lower(),
            "elapsed_sec": str(output.get("total_elapsed_sec", "")),
            "total_tokens": str(
                (output.get("llm_usage") or {}).get("total_tokens", 0)
            ),
            "verdict_step": str(output.get("verdict_step", "")),
            "verdict_reason": str(output.get("verdict_reason", "")),
            "error": "",
        }
    except subprocess.TimeoutExpired:
        elapsed = time.time() - started
        timeout_payload = {
            "report": Path(row["report"]).stem,
            "report_file": row["report"],
            "finding": "",
            "algorithm": "llm4brc",
            "pipeline_version": "stage1-5",
            "project": row["project"],
            "entry_function": "",
            "bug_type": "",
            "verdict": "UNKNOWN",
            "verdict_step": "Batch timeout",
            "verdict_reason": (
                f"analysis exceeded the configured {args.timeout:g}s timeout"
            ),
            "verdict_steps": [],
            "monitoring": {},
            "llm_usage": {"total_tokens": 0},
            "total_elapsed_sec": round(elapsed, 3),
            "status": "timeout",
        }
        out_path.write_text(
            json.dumps(timeout_payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        log_path.write_text(
            f"Batch timeout after {args.timeout:g}s\n",
            encoding="utf-8",
        )
        return {
            **row,
            "tool_verdict": "UNKNOWN",
            "correct": str(row["expected_verdict"] == "UNKNOWN").lower(),
            "elapsed_sec": f"{elapsed:.3f}",
            "total_tokens": "0",
            "verdict_step": "Batch timeout",
            "verdict_reason": timeout_payload["verdict_reason"],
            "error": f"timeout after {args.timeout}s",
        }
    except Exception as exc:  # noqa: BLE001 - batch records failures
        return {
            **row,
            "tool_verdict": "ERROR",
            "correct": "false",
            "elapsed_sec": f"{time.time() - started:.3f}",
            "total_tokens": "0",
            "error": f"{type(exc).__name__}: {exc}",
        }


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(
        key for row in rows for key in row
    ))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = _parser().parse_args()
    rows = _rows(args.selection)
    start = max(0, args.start_index)
    rows = rows[start:]
    if args.limit > 0:
        rows = rows[:args.limit]
    args.output_root.mkdir(parents=True, exist_ok=True)
    selected_path = args.output_root / "selected_reports.csv"
    if start == 0 and args.limit == 0:
        _write_csv(selected_path, rows)
    results: list[dict[str, str]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(_run_one, row, args): row for row in rows}
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(
                f"{result['project']}/{result['case_id']} "
                f"GT={result['expected_verdict']} "
                f"tool={result['tool_verdict']} "
                f"correct={result['correct']}"
            )
    results.sort(key=lambda row: (
        row["project"],
        int(row["case_id"]),
    ))
    partial = start > 0 or args.limit > 0
    suffix = (
        f"_group_{start}_{start + len(rows) - 1}"
        if partial and rows else ""
    )
    results_path = args.output_root / (
        f"results{suffix}.csv" if suffix else "results.csv"
    )
    summary_path = args.output_root / (
        f"summary{suffix}.json" if suffix else "summary.json"
    )
    _write_csv(results_path, results)
    summary = {
        "selection": args.selection,
        "total": len(results),
        "correct": sum(row["correct"] == "true" for row in results),
        "incorrect": sum(
            row["correct"] == "false" and row["tool_verdict"] != "ERROR"
            for row in results
        ),
        "errors": sum(row["tool_verdict"] == "ERROR" for row in results),
        "by_tool_verdict": {},
        "by_gt": {},
        "total_tokens": sum(
            int(float(row.get("total_tokens", 0) or 0))
            for row in results
        ),
        "total_elapsed_sec": round(sum(
            float(row.get("elapsed_sec", 0) or 0)
            for row in results
        ), 3),
    }
    for row in results:
        key = row["tool_verdict"]
        summary["by_tool_verdict"][key] = (
            summary["by_tool_verdict"].get(key, 0) + 1
        )
        key = row["expected_verdict"]
        summary["by_gt"][key] = summary["by_gt"].get(key, 0) + 1
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
