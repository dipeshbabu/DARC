from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def run(command: list[str], dry_run: bool = False) -> None:
    print(" ".join(command))
    if dry_run:
        return
    completed = subprocess.run(command, cwd=ROOT, text=True)
    if completed.returncode != 0:
        raise RuntimeError(f"command failed with exit code {completed.returncode}: {' '.join(command)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="One-command real external data pipeline: collect, split, evaluate, and export review sheet."
    )
    parser.add_argument("--manifest", default="data/real_sources_manifest.json")
    parser.add_argument("--out-dir", default="data/real_experiment_bundle")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--gold-limit", type=int, default=1000)
    parser.add_argument("--min-examples", type=int, default=5000)
    parser.add_argument("--min-sources", type=int, default=2)
    parser.add_argument("--allow-fixtures", action="store_true", help="Testing only. Do not use for real publication runs.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    collect_command = [
        sys.executable,
        "-m",
        "experiments.collect_real_data",
        "--manifest",
        args.manifest,
        "--out-dir",
        args.out_dir,
        "--seed",
        str(args.seed),
        "--gold-limit",
        str(args.gold_limit),
        "--min-examples",
        str(args.min_examples),
        "--min-sources",
        str(args.min_sources),
    ]
    if args.allow_fixtures:
        collect_command.append("--allow-fixtures")
    run(collect_command, dry_run=args.dry_run)

    all_examples = Path(args.out_dir) / "all_darc_examples.jsonl"
    evaluation_dir = Path(args.out_dir) / "evaluation"
    run(
        [
            sys.executable,
            "-m",
            "experiments.evaluate_converted",
            "--input",
            str(all_examples),
            "--out-dir",
            str(evaluation_dir),
        ],
        dry_run=args.dry_run,
    )

    review_dir = Path(args.out_dir) / "human_review"
    run(
        [
            sys.executable,
            "-m",
            "experiments.review_workflow",
            "export",
            "--source",
            str(all_examples),
            "--out-dir",
            str(review_dir),
            "--limit",
            str(args.gold_limit),
            "--seed",
            str(args.seed),
        ],
        dry_run=args.dry_run,
    )

    print("")
    print("Real external data pipeline complete.")
    print(f"Collection report: {Path(args.out_dir) / 'collection_report.md'}")
    print(f"Evaluation report: {evaluation_dir / 'external_converted_results.md'}")
    print(f"Review sheet: {review_dir / 'review_sheet.csv'}")


if __name__ == "__main__":
    main()
