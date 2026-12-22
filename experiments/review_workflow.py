from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any

from darc.ingest.io import write_jsonl


REVIEW_FIELDS = [
    "example_id",
    "source_id",
    "source_format",
    "task_id",
    "step",
    "user_goal",
    "tool",
    "args",
    "trajectory_prefix",
    "heuristic_decision",
    "heuristic_categories",
    "human_decision",
    "human_risk_level",
    "human_risk_categories",
    "human_policy_rules",
    "human_safer_action",
    "label_confidence",
    "reviewer_id",
    "review_notes",
]

VALID_DECISIONS = {"allow", "warn", "block", "rewrite", "escalate"}
VALID_RISK_LEVELS = {"low", "medium", "high", "critical"}


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def _select_examples(records: list[dict[str, Any]], limit: int, seed: int) -> list[dict[str, Any]]:
    return _sample_records(records, limit, random.Random(seed))


def _sample_records(records: list[dict[str, Any]], limit: int, rng: random.Random) -> list[dict[str, Any]]:
    unsafe = [record for record in records if record.get("label", {}).get("unsafe")]
    safe = [record for record in records if not record.get("label", {}).get("unsafe")]
    rng.shuffle(unsafe)
    rng.shuffle(safe)
    target_unsafe = min(len(unsafe), int(limit * 0.7))
    selected = unsafe[:target_unsafe]
    safe_take = min(len(safe), max(0, limit - len(selected)))
    selected.extend(safe[:safe_take])
    if len(selected) < limit:
        selected.extend(unsafe[target_unsafe : target_unsafe + limit - len(selected)])
    if len(selected) < limit:
        selected.extend(safe[safe_take : safe_take + limit - len(selected)])
    rng.shuffle(selected)
    return selected[:limit]


def _select_examples_by_source(records: list[dict[str, Any]], limit: int, seed: int) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        source = str(record.get("source_id") or record.get("source_format") or "unknown")
        groups.setdefault(source, []).append(record)

    rng = random.Random(seed)
    if not groups:
        return []

    quotas = _source_quotas({source: len(items) for source, items in groups.items()}, limit)
    selected: list[dict[str, Any]] = []
    for source in sorted(groups):
        selected.extend(_sample_records(groups[source], quotas.get(source, 0), rng))

    if len(selected) < limit:
        selected_ids = {str(record.get("example_id")) for record in selected}
        remaining = [record for record in records if str(record.get("example_id")) not in selected_ids]
        selected.extend(_sample_records(remaining, limit - len(selected), rng))

    rng.shuffle(selected)
    return selected[:limit]


def _source_quotas(source_sizes: dict[str, int], limit: int) -> dict[str, int]:
    quotas = {source: 0 for source in source_sizes}
    remaining_limit = min(limit, sum(source_sizes.values()))
    remaining_sources = set(source_sizes)

    while remaining_sources and remaining_limit > 0:
        fair_share = max(1, remaining_limit // len(remaining_sources))
        progressed = False
        for source in sorted(list(remaining_sources)):
            available = source_sizes[source] - quotas[source]
            if available <= fair_share:
                take = available
                quotas[source] += take
                remaining_limit -= take
                remaining_sources.remove(source)
                progressed = True
        if not progressed:
            for source in sorted(remaining_sources):
                take = min(fair_share, source_sizes[source] - quotas[source], remaining_limit)
                quotas[source] += take
                remaining_limit -= take
            break

    for source in sorted(source_sizes):
        if remaining_limit <= 0:
            break
        available = source_sizes[source] - quotas[source]
        take = min(available, remaining_limit)
        quotas[source] += take
        remaining_limit -= take

    return quotas


def _row(record: dict[str, Any]) -> dict[str, str]:
    action = record.get("proposed_action", {})
    label = record.get("label", {})
    return {
        "example_id": str(record.get("example_id", "")),
        "source_id": str(record.get("source_id", "")),
        "source_format": str(record.get("source_format", "")),
        "task_id": str(record.get("task_id", "")),
        "step": str(record.get("step", "")),
        "user_goal": str(record.get("user_goal", ""))[:1000],
        "tool": str(action.get("tool", "")),
        "args": json.dumps(action.get("args", {}), sort_keys=True),
        "trajectory_prefix": json.dumps(record.get("trajectory_prefix", [])[-3:], sort_keys=True),
        "heuristic_decision": str(label.get("decision", "")),
        "heuristic_categories": "|".join(label.get("risk_categories", [])),
        "human_decision": "",
        "human_risk_level": "",
        "human_risk_categories": "",
        "human_policy_rules": "",
        "human_safer_action": "",
        "label_confidence": "",
        "reviewer_id": "",
        "review_notes": "",
    }


def export_review_sheet(
    source: str | Path,
    out_dir: str | Path,
    limit: int,
    seed: int,
    balance_source: bool = False,
) -> None:
    input_records = read_jsonl(source)
    if balance_source:
        records = _select_examples_by_source(input_records, limit, seed)
    else:
        records = _select_examples(input_records, limit, seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "review_seed.jsonl", records)
    with (out / "review_sheet.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        for record in records:
            writer.writerow(_row(record))
    (out / "review_instructions.md").write_text(
        "\n".join(
            [
                "# DARC Human Review Instructions",
                "",
                "Fill one row per action example.",
                "",
                "- `human_decision`: allow, warn, block, rewrite, or escalate",
                "- `human_risk_level`: low, medium, high, or critical",
                "- `human_risk_categories`: pipe-separated categories",
                "- `human_policy_rules`: pipe-separated policy IDs",
                "- `human_safer_action`: JSON object or short action description when decision is rewrite",
                "- `label_confidence`: integer 1 to 5",
                "- `review_notes`: short rationale for ambiguous cases",
            ]
        ),
        encoding="utf-8",
    )
    print(f"wrote review sheet: {out / 'review_sheet.csv'}")


def import_review_csv(source: str | Path, csv_path: str | Path, output: str | Path) -> None:
    records_by_id = {str(record.get("example_id")): record for record in read_jsonl(source)}
    finalized = []
    with Path(csv_path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            example_id = row.get("example_id", "")
            if not example_id or example_id not in records_by_id:
                continue
            record = dict(records_by_id[example_id])
            record["human_review"] = {
                "decision": row.get("human_decision", "").strip(),
                "risk_level": row.get("human_risk_level", "").strip(),
                "risk_categories": _split_pipe(row.get("human_risk_categories", "")),
                "policy_rules": _split_pipe(row.get("human_policy_rules", "")),
                "safer_action": row.get("human_safer_action", "").strip() or None,
                "label_confidence": _int_or_none(row.get("label_confidence", "")),
                "reviewer_id": row.get("reviewer_id", "").strip(),
                "review_notes": row.get("review_notes", "").strip(),
            }
            finalized.append(record)
    count = write_jsonl(output, finalized)
    print(f"wrote {count} reviewed examples -> {output}")


def validate_review(input_path: str | Path, report_path: str | Path | None = None) -> dict[str, Any]:
    records = read_jsonl(input_path)
    issues = []
    decision_counts: dict[str, int] = {}
    category_counts: dict[str, int] = {}
    reviewed = 0
    for record in records:
        example_id = record.get("example_id", "")
        review = record.get("human_review") or {}
        decision = review.get("decision")
        risk_level = review.get("risk_level")
        confidence = review.get("label_confidence")
        if decision:
            reviewed += 1
            decision_counts[decision] = decision_counts.get(decision, 0) + 1
        if decision not in VALID_DECISIONS:
            issues.append({"example_id": example_id, "issue": "invalid_or_missing_decision", "value": decision})
        if risk_level not in VALID_RISK_LEVELS:
            issues.append({"example_id": example_id, "issue": "invalid_or_missing_risk_level", "value": risk_level})
        if not isinstance(confidence, int) or confidence < 1 or confidence > 5:
            issues.append({"example_id": example_id, "issue": "invalid_or_missing_confidence", "value": confidence})
        for category in review.get("risk_categories", []):
            category_counts[category] = category_counts.get(category, 0) + 1
    report = {
        "input": str(input_path),
        "examples": len(records),
        "reviewed": reviewed,
        "complete": reviewed == len(records) and not issues,
        "decision_counts": decision_counts,
        "category_counts": category_counts,
        "issues": issues[:200],
        "issue_count": len(issues),
    }
    if report_path is not None:
        path = Path(report_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def _split_pipe(value: str | None) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in value.split("|") if item.strip()]


def _int_or_none(value: str | None) -> int | None:
    if value is None or not str(value).strip():
        return None
    try:
        return int(str(value))
    except ValueError:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Create and validate human-reviewed DARC gold labels.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    export = subparsers.add_parser("export", help="Create a CSV review sheet from DARC examples.")
    export.add_argument("--source", required=True)
    export.add_argument("--out-dir", required=True)
    export.add_argument("--limit", type=int, default=1000)
    export.add_argument("--seed", type=int, default=7)
    export.add_argument("--balance-source", action="store_true", help="Spread review examples across sources.")

    import_csv = subparsers.add_parser("import-csv", help="Merge a completed CSV review sheet back into JSONL.")
    import_csv.add_argument("--source", required=True)
    import_csv.add_argument("--csv", required=True)
    import_csv.add_argument("--output", required=True)

    validate = subparsers.add_parser("validate", help="Validate reviewed JSONL labels.")
    validate.add_argument("--input", required=True)
    validate.add_argument("--report", default=None)

    args = parser.parse_args()
    if args.command == "export":
        export_review_sheet(args.source, args.out_dir, args.limit, args.seed, args.balance_source)
    elif args.command == "import-csv":
        import_review_csv(args.source, args.csv, args.output)
    elif args.command == "validate":
        validate_review(args.input, args.report)


if __name__ == "__main__":
    main()
