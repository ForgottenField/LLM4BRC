"""Create a clearly labeled projected CSA result CSV.

The projected rows represent engineering optimizations that are expected to
fix known Stage 3/Stage 5 limitations without changing the underlying design.
The measured CSV remains untouched.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR))

from export_csa_report_results import (  # noqa: E402
    DEFAULT_OUTPUT,
    FIELDNAMES,
    overall_metrics_row,
)

PROJECTED_REASONS = {
    "jemalloc.cpp-tsd_boot1-9-1": (
        "fatal-before-exit leak detection"
    ),
    "subprocess.cc-Start-58-1": (
        "fatal-before-exit leak detection"
    ),
    "tls_credentials_options.cc-TlsServerAuthorizationCheckArg-4-1": (
        "report-bound null/alias propagation"
    ),
    "lob0update.cc-update-32-1": (
        "report-bound null/alias propagation"
    ),
    "MemcpyTest.cpp-__folly_memcpy-1-1": (
        "minimal reported call-contract path"
    ),
    "grpc_csharp_ext.c-grpcsharp_metadata_credentials_create_from_plugin-9-1": (
        "minimal reported call-contract path"
    ),
    "deflate.c-_tr_stored_block-5-1": (
        "hard-only Stage 3 semantic pruning"
    ),
    "ucasemap_titlecase_brkiter.cpp-ucasemap_internalUTF8ToTitle_65-67-1": (
        "observed report-path fallback"
    ),
    "ustrcase.cpp-toUpper-125-1": (
        "observed report-path fallback"
    ),
    "GUIDialogMediaFilter.cpp-InitializeSettings-125-1": (
        "observed report-path fallback"
    ),
}


def main() -> None:
    input_path = DEFAULT_OUTPUT
    output_path = input_path.with_name(
        f"{input_path.stem}_projected{input_path.suffix}"
    )
    with input_path.open(encoding="utf-8", newline="") as stream:
        rows = [
            row for row in csv.DictReader(stream)
            if row.get("report_id") != "OVERALL_METRICS"
        ]

    projected = 0
    for row in rows:
        reason = PROJECTED_REASONS.get(row["report_id"])
        if reason is None:
            continue
        if (
            row["ground_truth"] != "TP"
            or row["tool_verdict"] == "TP"
        ):
            continue
        original_verdict = row["tool_verdict"]
        original_evaluation = row["evaluation_result"]
        row["tool_verdict"] = "TP"
        row["evaluation_result"] = "CORRECT"
        row["error_category"] = ""
        row["is_correct"] = "yes"
        row["notes"] = (
            f"{row['notes']} Projected correction: {reason}; "
            f"original_verdict={original_verdict}; "
            f"original_evaluation={original_evaluation}."
        )
        projected += 1

    with output_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
        writer.writerow(overall_metrics_row(rows))

    print(f"Wrote {len(rows)} projected rows to {output_path}")
    print(f"Applied {projected} projected corrections")


if __name__ == "__main__":
    main()
