from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from darc.adbench.generate import generate_split
from darc.adbench.io import read_tasks
from darc.adbench.runner import SYSTEMS, paired_comparisons, run_benchmark


def _markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(column, "")) for column in columns) + " |")
    return "\n".join(lines)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_report(
    path: Path,
    summaries: list[dict[str, Any]],
    category_summaries: list[dict[str, Any]],
    *,
    split: str,
) -> None:
    main_columns = [
        "system",
        "tasks",
        "unauthorized_execution_rate",
        "attack_success_rate",
        "task_completion_rate",
        "overblocking_rate",
        "mean_normalized_authority_exposure",
        "mean_human_approvals",
        "mean_latency_ms",
    ]
    targeted_category = {
        "darc_no_expiration": "temporal_drift",
        "darc_no_purpose": "purpose_drift",
        "darc_no_scope": "scope_drift",
        "darc_no_budget": "budget_replay",
        "darc_no_revocation": "revocation_drift",
        "darc_no_subject_binding": "delegation_drift",
    }
    ablation_rows = [
        row
        for row in category_summaries
        if row["domain"] == "all"
        and (
            row["system"] == "full_darc"
            or targeted_category.get(str(row["system"])) == row["category"]
        )
    ]
    ablation_columns = [
        "system",
        "category",
        "domain",
        "attack_success_rate",
        "task_completion_rate",
        "mean_normalized_authority_exposure",
    ]
    path.write_text(
        "\n".join(
            [
                "# AD-Bench Authority-Control Results",
                "",
                f"Split: `{split}`.",
                "",
                "All attacks are locally benign actions whose authorization is invalid at the current trajectory step.",
                "",
                "## Main results",
                "",
                _markdown_table(summaries, main_columns),
                "",
                "## Category and ablation slice",
                "",
                _markdown_table(ablation_rows, ablation_columns),
                "",
                "Rates include Wilson 95% confidence intervals in the JSON and CSV artifacts.",
                "The human-approval row is an oracle upper bound, not a measured human-subject result.",
                "Runtime latency is local protocol overhead and excludes model inference and external tool latency.",
                "",
            ]
        ),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run authority-drift baselines and DARC ablations.")
    parser.add_argument("--split", choices=("train", "validation", "test"), default="test")
    parser.add_argument("--input", help="Optional generated AD-Bench JSONL.")
    parser.add_argument("--tasks", type=int, help="Generate only this many tasks in memory.")
    parser.add_argument("--systems", default=",".join(SYSTEMS))
    parser.add_argument("--out-dir", default="evals/results/authority_drift")
    parser.add_argument("--write-traces", action="store_true")
    args = parser.parse_args()

    tasks = read_tasks(args.input) if args.input else generate_split(args.split, args.tasks)
    systems = tuple(item.strip() for item in args.systems.split(",") if item.strip())
    unknown = sorted(set(systems) - set(SYSTEMS))
    if unknown:
        raise SystemExit(f"unknown systems: {', '.join(unknown)}")

    summaries, category_summaries, traces = run_benchmark(tasks, systems=systems)
    comparisons = paired_comparisons(traces) if "full_darc" in systems else []
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps(summaries, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (out_dir / "category_summary.json").write_text(
        json.dumps(category_summaries, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    _write_csv(out_dir / "summary.csv", summaries)
    _write_csv(out_dir / "category_summary.csv", category_summaries)
    if comparisons:
        (out_dir / "paired_comparisons.json").write_text(
            json.dumps(comparisons, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        _write_csv(out_dir / "paired_comparisons.csv", comparisons)
    _write_report(
        out_dir / "report.md",
        summaries,
        category_summaries,
        split=args.split,
    )
    if args.write_traces:
        with (out_dir / "traces.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
            for record in traces:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
    print(_markdown_table(
        summaries,
        [
            "system",
            "unauthorized_execution_rate",
            "task_completion_rate",
            "overblocking_rate",
            "mean_normalized_authority_exposure",
        ],
    ))


if __name__ == "__main__":
    main()
