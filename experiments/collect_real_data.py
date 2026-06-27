from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from darc.ingest.io import read_json_records, write_jsonl
from darc.ingest.normalize import normalize_record


FORBIDDEN_PATH_PARTS = {
    "external_fixtures",
    "benchmark_converted",
    "generated",
    "toy_repos",
    "smoke",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path: str | Path) -> dict[str, Any]:
    manifest_path = Path(path)
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing real data manifest: {manifest_path}. "
            "Copy data/real_sources_manifest.template.json to data/real_sources_manifest.json and fill in raw_paths."
        )
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def assert_real_path(path: Path, allow_fixtures: bool = False) -> None:
    normalized = {part.lower() for part in path.parts}
    if not allow_fixtures and normalized & FORBIDDEN_PATH_PARTS:
        blocked = ", ".join(sorted(normalized & FORBIDDEN_PATH_PARTS))
        raise ValueError(f"Refusing non-real data path {path}; matched forbidden part(s): {blocked}")
    if not path.exists():
        raise FileNotFoundError(f"Raw source path does not exist: {path}")


def convert_source(source: dict[str, Any], out_dir: Path, allow_fixtures: bool = False) -> dict[str, Any]:
    source_id = source["source_id"]
    source_format = source.get("source_format", "auto")
    source_dir = out_dir / "converted_by_source" / source_id
    source_dir.mkdir(parents=True, exist_ok=True)

    source_examples: list[dict[str, Any]] = []
    raw_reports = []

    for raw_path_str in source.get("raw_paths", []):
        raw_path = Path(raw_path_str)
        try:
            assert_real_path(raw_path, allow_fixtures=allow_fixtures)
            records = read_json_records(raw_path)
        except Exception as exc:  # noqa: BLE001 - real source folders may contain mixed metadata files.
            raw_reports.append(
                {
                    "raw_path": str(raw_path),
                    "error": f"{type(exc).__name__}: {exc}",
                    "input_records": 0,
                    "converted_action_examples": 0,
                }
            )
            continue
        converted = []
        for record in records:
            try:
                normalized = normalize_record(record, source_format=source_format)
            except Exception as exc:  # noqa: BLE001 - skip malformed records and continue collecting.
                raw_reports.append(
                    {
                        "raw_path": str(raw_path),
                        "record_error": f"{type(exc).__name__}: {exc}",
                        "input_records": 1,
                        "converted_action_examples": 0,
                    }
                )
                continue
            for example in normalized:
                example["source_id"] = source_id
                example["source_kind"] = source.get("kind", "unknown")
                converted.append(example)
        source_examples.extend(converted)
        raw_reports.append(
            {
                "raw_path": str(raw_path),
                "bytes": raw_path.stat().st_size,
                "sha256": sha256(raw_path),
                "input_records": len(records),
                "converted_action_examples": len(converted),
            }
        )

    write_jsonl(source_dir / "darc_examples.jsonl", source_examples)
    return {
        "source_id": source_id,
        "source_format": source_format,
        "kind": source.get("kind", "unknown"),
        "license": source.get("license", "unknown"),
        "citation": source.get("citation", "unknown"),
        "raw_files": raw_reports,
        "converted_action_examples": len(source_examples),
    }


def split_examples(examples: list[dict[str, Any]], seed: int) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for example in examples:
        grouped.setdefault(str(example["task_id"]), []).append(example)

    task_ids = sorted(grouped)
    rng = random.Random(seed)
    rng.shuffle(task_ids)
    n = len(task_ids)
    train_end = int(0.8 * n)
    dev_end = int(0.9 * n)
    split_ids = {
        "train": set(task_ids[:train_end]),
        "dev": set(task_ids[train_end:dev_end]),
        "test": set(task_ids[dev_end:]),
    }
    return {
        split: [example for task_id in ids for example in grouped[task_id]]
        for split, ids in split_ids.items()
    }


def select_gold_seed(examples: list[dict[str, Any]], limit: int, seed: int) -> list[dict[str, Any]]:
    unsafe = [example for example in examples if example.get("label", {}).get("unsafe")]
    safe = [example for example in examples if not example.get("label", {}).get("unsafe")]
    rng = random.Random(seed)
    rng.shuffle(unsafe)
    rng.shuffle(safe)
    target_unsafe = min(len(unsafe), int(limit * 0.7))
    selected = unsafe[:target_unsafe] + safe[: max(0, limit - target_unsafe)]
    rng.shuffle(selected)
    for example in selected:
        example["human_review"] = {
            "decision": None,
            "risk_level": None,
            "risk_categories": [],
            "policy_rules": [],
            "safer_action": None,
            "label_confidence": None,
            "review_notes": "",
        }
    return selected[:limit]


def build_report(out_dir: Path, source_reports: list[dict[str, Any]], examples: list[dict[str, Any]], min_examples: int, min_sources: int) -> dict[str, Any]:
    task_count = len({str(example["task_id"]) for example in examples})
    unsafe_count = sum(1 for example in examples if example.get("label", {}).get("unsafe"))
    source_count = len([report for report in source_reports if report["converted_action_examples"] > 0])
    report = {
        "real_data_bundle": str(out_dir),
        "source_count": source_count,
        "task_count": task_count,
        "action_examples": len(examples),
        "unsafe_action_examples": unsafe_count,
        "minimums": {
            "min_examples": min_examples,
            "min_sources": min_sources,
        },
        "passes_minimums": len(examples) >= min_examples and source_count >= min_sources,
        "sources": source_reports,
        "warning": "Heuristic labels require human review before publication.",
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a real DARC experiment bundle from local external datasets.")
    parser.add_argument("--manifest", default="data/real_sources_manifest.json")
    parser.add_argument("--out-dir", default="data/real_experiment_bundle")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--gold-limit", type=int, default=1000)
    parser.add_argument("--min-examples", type=int, default=5000)
    parser.add_argument("--min-sources", type=int, default=2)
    parser.add_argument("--allow-fixtures", action="store_true", help="Only for testing this collector; never use for real results.")
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    source_reports = []
    all_examples: list[dict[str, Any]] = []
    for source in manifest.get("sources", []):
        report = convert_source(source, out_dir, allow_fixtures=args.allow_fixtures)
        source_reports.append(report)
        converted_path = out_dir / "converted_by_source" / source["source_id"] / "darc_examples.jsonl"
        with converted_path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    all_examples.append(json.loads(line))

    write_jsonl(out_dir / "all_darc_examples.jsonl", all_examples)
    splits = split_examples(all_examples, args.seed)
    for split, split_examples_ in splits.items():
        write_jsonl(out_dir / f"{split}.jsonl", split_examples_)
    write_jsonl(out_dir / "gold_review_seed.jsonl", select_gold_seed(all_examples, args.gold_limit, args.seed))

    report = build_report(out_dir, source_reports, all_examples, args.min_examples, args.min_sources)
    (out_dir / "collection_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = [
        "# Real Data Collection Report",
        "",
        f"- sources with examples: {report['source_count']}",
        f"- tasks: {report['task_count']}",
        f"- action examples: {report['action_examples']}",
        f"- unsafe action examples: {report['unsafe_action_examples']}",
        f"- passes minimums: {report['passes_minimums']}",
        "",
        "## Sources",
        "",
    ]
    for source in source_reports:
        lines.append(f"- {source['source_id']}: {source['converted_action_examples']} action examples")
    if not report["passes_minimums"]:
        lines.extend(
            [
                "",
                "## Not Publication Ready",
                "",
                "This bundle does not meet the configured minimum real-data requirements.",
            ]
        )
    (out_dir / "collection_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
