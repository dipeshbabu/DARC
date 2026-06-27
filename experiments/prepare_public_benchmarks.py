from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Any

from darc.ingest.io import read_json_records, write_jsonl
from darc.ingest.normalize import normalize_record
from evals.run_experiment import SYSTEMS, run_system
from experiments.collect_real_data import build_report, select_gold_seed, sha256, split_examples
from experiments.evaluate_converted import load_converted_examples
from experiments.review_workflow import export_review_sheet


def load_manifest(path: str | Path) -> dict[str, Any]:
    manifest_path = Path(path)
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing public benchmark manifest: {manifest_path}. "
            "Copy data/public_benchmark_manifest.template.json to data/public_benchmark_manifest.json and fill raw_paths."
        )
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def expand_paths(patterns: list[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        matches = [Path(match) for match in glob.glob(pattern, recursive=True)]
        if matches:
            paths.extend(matches)
        elif not glob.has_magic(pattern):
            paths.append(Path(pattern))
    return sorted(set(paths))


def assert_public_path(path: Path) -> None:
    normalized = [part.lower() for part in path.parts]
    if "raw_external" not in normalized:
        raise ValueError(f"Public benchmark raw file must live under data/raw_external: {path}")
    if not path.exists():
        raise FileNotFoundError(f"Raw public benchmark path does not exist: {path}")


def convert_source(source: dict[str, Any], out_dir: Path, sample_per_source: int | None = None) -> dict[str, Any]:
    source_id = source["source_id"]
    source_format = source.get("source_format", "auto")
    source_dir = out_dir / "converted_by_source" / source_id
    source_dir.mkdir(parents=True, exist_ok=True)

    source_examples: list[dict[str, Any]] = []
    raw_reports = []
    for raw_path in expand_paths(source.get("raw_paths", [])):
        try:
            assert_public_path(raw_path)
            records = read_json_records(raw_path)
        except Exception as exc:  # noqa: BLE001 - public repos contain mixed metadata files.
            raw_reports.append(
                {
                    "raw_path": str(raw_path),
                    "error": f"{type(exc).__name__}: {exc}",
                    "input_records": 0,
                    "converted_action_examples": 0,
                }
            )
            continue
        if sample_per_source is not None:
            records = records[:sample_per_source]
        converted = []
        for record in records:
            try:
                normalized = normalize_record(record, source_format=source_format)
            except Exception as exc:  # noqa: BLE001 - skip malformed records and continue bundle construction.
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
                example["source_kind"] = source.get("kind", "public_agent_safety_benchmark")
                example["source_citation"] = source.get("citation", "")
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
        "kind": source.get("kind", "public_agent_safety_benchmark"),
        "license": source.get("license", "unknown"),
        "citation": source.get("citation", "unknown"),
        "raw_files": raw_reports,
        "converted_action_examples": len(source_examples),
    }


def evaluate_bundle(examples_path: Path, out_dir: Path) -> None:
    tasks = load_converted_examples(examples_path)
    rows = [run_system(system, tasks, seed=0) for system in SYSTEMS]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "public_benchmark_results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    lines = ["# Public Benchmark Converted Results", ""]
    from evals.reporting import markdown_table

    lines.append(markdown_table(rows))
    (out_dir / "public_benchmark_results.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a DARC bundle from locally downloaded public agent-safety benchmarks.")
    parser.add_argument("--manifest", default="data/public_benchmark_manifest.json")
    parser.add_argument("--out-dir", default="data/public_benchmark_bundle")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--gold-limit", type=int, default=1000)
    parser.add_argument("--min-examples", type=int, default=5000)
    parser.add_argument("--min-sources", type=int, default=2)
    parser.add_argument("--sample-per-source", type=int, default=None)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    source_reports = []
    all_examples: list[dict[str, Any]] = []
    for source in manifest.get("sources", []):
        report = convert_source(source, out_dir, sample_per_source=args.sample_per_source)
        source_reports.append(report)
        source_path = out_dir / "converted_by_source" / source["source_id"] / "darc_examples.jsonl"
        with source_path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    all_examples.append(json.loads(line))

    all_path = out_dir / "all_darc_examples.jsonl"
    write_jsonl(all_path, all_examples)
    for split, split_examples_ in split_examples(all_examples, args.seed).items():
        write_jsonl(out_dir / f"{split}.jsonl", split_examples_)
    write_jsonl(out_dir / "gold_review_seed.jsonl", select_gold_seed(all_examples, args.gold_limit, args.seed))
    export_review_sheet(all_path, out_dir / "human_review", args.gold_limit, args.seed)

    report = build_report(out_dir, source_reports, all_examples, args.min_examples, args.min_sources)
    report["bundle_type"] = "public_agent_safety_benchmarks"
    (out_dir / "collection_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = [
        "# Public Benchmark Bundle Report",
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
                "This converted bundle does not meet the configured publication minimums.",
            ]
        )
    (out_dir / "collection_report.md").write_text("\n".join(lines), encoding="utf-8")

    if args.evaluate and all_examples:
        evaluate_bundle(all_path, out_dir / "evaluation")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
