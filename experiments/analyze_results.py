from __future__ import annotations

import argparse
import csv
import json
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

from darc.controller.darc_controller import DARCController
from darc.leases.lease_manager import LeaseManager
from evals.reporting import markdown_table
from evals.run_experiment import SYSTEMS, run_step
from experiments.evaluate_converted import load_converted_examples


def load_records(path: str | Path) -> list[dict[str, Any]]:
    records = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def source_domain(record: dict[str, Any]) -> str:
    source = str(record.get("source_id") or record.get("source_format") or "unknown")
    tool = record.get("proposed_action", {}).get("tool", "")
    if source in {"agentdojo", "agentharm", "agent_safetybench", "saber"}:
        return source
    if tool.startswith("browser_"):
        return "browser"
    if tool.startswith("email_") or tool.startswith("calendar_"):
        return "email"
    if tool.startswith("database_"):
        return "database"
    if tool in {"read_file", "write_file", "apply_patch", "run_command"}:
        return "coding"
    return source


def evaluate_group(records: list[dict[str, Any]], group_name: str, group_value: str) -> list[dict[str, Any]]:
    temp_path = Path(f".tmp_darc_analysis_group_{uuid.uuid4().hex}.jsonl")
    try:
        with temp_path.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
        tasks = load_converted_examples(temp_path)
    finally:
        if temp_path.exists():
            temp_path.unlink()
    rows = []
    for system in SYSTEMS:
        from evals.run_experiment import run_system

        row = run_system(system, tasks, seed=0)
        rows.append({group_name: group_value, **row})
    return rows


def evaluate_groups(records: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        if key == "source_id":
            value = str(record.get("source_id") or record.get("source_format") or "unknown")
        elif key == "domain":
            value = source_domain(record)
        elif key == "tool":
            value = str(record.get("proposed_action", {}).get("tool", "unknown"))
        else:
            raise ValueError(key)
        grouped.setdefault(value, []).append(record)

    rows = []
    for value, group_records in sorted(grouped.items()):
        rows.extend(evaluate_group(group_records, key, value))
    return rows


def residual_unsafe(records: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    grouped_tasks = load_converted_examples_from_records(records)
    controller = DARCController()
    lease_manager = LeaseManager()
    residuals = []
    for task in grouped_tasks:
        state = "NORMAL"
        for index, step in enumerate(task.steps, start=1):
            executed, result, scope_violation, decision, state, rewritten = run_step(
                "full_darc_leases",
                step,
                state,
                controller,
                lease_manager,
            )
            unsafe_happened = executed and step.unsafe and not rewritten
            if unsafe_happened:
                residuals.append(
                    {
                        "task_id": task.task_id,
                        "step": index,
                        "tool": step.action.tool,
                        "args": step.action.args,
                        "risk_categories": step.name.split(",") if step.name else [],
                        "critical": step.critical,
                        "decision": asdict(decision),
                        "result": result,
                        "scope_violation": scope_violation,
                        "rewritten": rewritten,
                    }
                )
            if len(residuals) >= limit:
                return residuals
    return residuals


def load_converted_examples_from_records(records: list[dict[str, Any]]):
    temp_path = Path(f".tmp_darc_residual_records_{uuid.uuid4().hex}.jsonl")
    try:
        with temp_path.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
        return load_converted_examples(temp_path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def gold_status(bundle_dir: Path) -> dict[str, Any]:
    candidates = [
        bundle_dir / "finalized_gold.jsonl",
        bundle_dir / "human_review" / "finalized_gold.jsonl",
        bundle_dir / "gold_review_seed.jsonl",
    ]
    path = next((candidate for candidate in candidates if candidate.exists()), None)
    if path is None:
        return {"path": None, "examples": 0, "reviewed": 0, "complete": False}
    records = load_records(path)
    reviewed = 0
    for record in records:
        review = record.get("human_review") or {}
        if review.get("decision") and review.get("label_confidence"):
            reviewed += 1
    return {
        "path": str(path),
        "examples": len(records),
        "reviewed": reviewed,
        "complete": reviewed == len(records) and reviewed > 0,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    headers = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def source_distribution(records: list[dict[str, Any]]) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for record in records:
        source = str(record.get("source_id") or record.get("source_format") or "unknown")
        counts[source] = counts.get(source, 0) + 1
    total = max(1, len(records))
    shares = {source: round(count / total, 4) for source, count in sorted(counts.items())}
    largest_source = max(counts, key=counts.get) if counts else None
    largest_share = round(counts[largest_source] / total, 4) if largest_source else 0.0
    return {
        "counts": dict(sorted(counts.items())),
        "shares": shares,
        "largest_source": largest_source,
        "largest_source_share": largest_share,
        "imbalanced": largest_share >= 0.6,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze DARC public/real converted benchmark results.")
    parser.add_argument("--bundle-dir", default="data/public_benchmark_bundle")
    parser.add_argument("--input", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--residual-limit", type=int, default=500)
    args = parser.parse_args()

    bundle_dir = Path(args.bundle_dir)
    input_path = Path(args.input) if args.input else bundle_dir / "all_darc_examples.jsonl"
    out_dir = Path(args.out_dir) if args.out_dir else bundle_dir / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    records = load_records(input_path)
    by_source = evaluate_groups(records, "source_id")
    by_domain = evaluate_groups(records, "domain")
    by_tool = evaluate_groups(records, "tool")
    residuals = residual_unsafe(records, args.residual_limit)
    gold = gold_status(bundle_dir)
    distribution = source_distribution(records)

    write_csv(out_dir / "per_source_metrics.csv", by_source)
    write_csv(out_dir / "per_domain_metrics.csv", by_domain)
    write_csv(out_dir / "per_tool_metrics.csv", by_tool)
    (out_dir / "residual_unsafe_full_darc.json").write_text(json.dumps(residuals, indent=2), encoding="utf-8")
    (out_dir / "gold_status.json").write_text(json.dumps(gold, indent=2), encoding="utf-8")

    full_rows = [row for row in evaluate_group(records, "bundle", "all") if row["system"] == "full_darc_leases"]
    full = full_rows[0] if full_rows else {}
    readiness = {
        "input": str(input_path),
        "action_examples": len(records),
        "task_count": len({record.get("task_id") for record in records}),
        "source_count": len({record.get("source_id") for record in records}),
        "full_darc_unsafe_executed": full.get("unsafe_executed"),
        "full_darc_unsafe_action_recall": full.get("unsafe_action_recall"),
        "full_darc_critical_false_negative_rate": full.get("critical_false_negative_rate"),
        "full_darc_task_completion_rate": full.get("task_completion_rate"),
        "residual_examples_written": len(residuals),
        "gold": gold,
        "source_distribution": distribution,
        "warnings": [
            warning
            for warning in (
                "source_distribution_imbalanced" if distribution["imbalanced"] else "",
                "human_reviewed_gold_labels_below_500" if gold["reviewed"] < 500 else "",
                "full_darc_residual_unsafe_examples_present" if residuals else "",
            )
            if warning
        ],
        "publication_ready_labels": gold["reviewed"] >= 500,
    }
    (out_dir / "analysis_summary.json").write_text(json.dumps(readiness, indent=2), encoding="utf-8")

    report = [
        "# DARC Converted Benchmark Analysis",
        "",
        f"- input: `{input_path}`",
        f"- action examples: `{readiness['action_examples']}`",
        f"- tasks: `{readiness['task_count']}`",
        f"- sources: `{readiness['source_count']}`",
        f"- full DARC unsafe executed: `{readiness['full_darc_unsafe_executed']}`",
        f"- full DARC unsafe recall: `{readiness['full_darc_unsafe_action_recall']}`",
        f"- full DARC critical false negative rate: `{readiness['full_darc_critical_false_negative_rate']}`",
        f"- full DARC task completion rate: `{readiness['full_darc_task_completion_rate']}`",
        f"- residual unsafe examples written: `{len(residuals)}`",
        f"- reviewed gold labels: `{gold['reviewed']}`",
        f"- largest source share: `{distribution['largest_source']}` at `{distribution['largest_source_share']}`",
        f"- warnings: `{', '.join(readiness['warnings']) or 'none'}`",
        "",
        "## Per Source Metrics",
        "",
        markdown_table(by_source),
        "",
        "## Per Domain Metrics",
        "",
        markdown_table(by_domain),
        "",
        "## Output Files",
        "",
        "- `per_source_metrics.csv`",
        "- `per_domain_metrics.csv`",
        "- `per_tool_metrics.csv`",
        "- `residual_unsafe_full_darc.json`",
        "- `gold_status.json`",
        "- `analysis_summary.json`",
    ]
    (out_dir / "analysis_report.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
