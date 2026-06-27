from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from experiments.download_public_benchmarks import REGISTRY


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
        description="One-command public benchmark pipeline: download, manifest, convert, evaluate, and export review sheet."
    )
    parser.add_argument("--sources", default="agentdojo,agentharm", help="Comma-separated built-in source names, or 'all'.")
    parser.add_argument("--custom", action="append", default=[], help="source_id=git:https://repo.git:format or source_id=http:https://file.jsonl:format")
    parser.add_argument("--raw-root", default="data/raw_external/public_benchmarks")
    parser.add_argument("--manifest", default="data/public_benchmark_manifest.json")
    parser.add_argument("--bundle-dir", default="data/public_benchmark_bundle")
    parser.add_argument("--min-examples", type=int, default=5000)
    parser.add_argument("--min-sources", type=int, default=2)
    parser.add_argument("--gold-limit", type=int, default=1000)
    parser.add_argument("--sample-per-source", type=int, default=None)
    parser.add_argument("--skip-download", action="store_true", help="Use an existing manifest/raw files and only prepare the bundle.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without downloading or converting.")
    args = parser.parse_args()

    if args.sources == "all":
        selected = list(REGISTRY)
    else:
        selected = [item.strip() for item in args.sources.split(",") if item.strip()]
    unknown = sorted(set(selected) - set(REGISTRY))
    if unknown:
        raise SystemExit(f"unknown sources: {', '.join(unknown)}. Run `uv run darc-download-public-benchmarks --list`.")

    if not args.skip_download:
        download_command = [
            sys.executable,
            "-m",
            "experiments.download_public_benchmarks",
            "--sources",
            ",".join(selected),
            "--out-root",
            args.raw_root,
            "--manifest",
            args.manifest,
        ]
        for custom in args.custom:
            download_command.extend(["--custom", custom])
        run(download_command, dry_run=args.dry_run)

    prepare_command = [
        sys.executable,
        "-m",
        "experiments.prepare_public_benchmarks",
        "--manifest",
        args.manifest,
        "--out-dir",
        args.bundle_dir,
        "--min-examples",
        str(args.min_examples),
        "--min-sources",
        str(args.min_sources),
        "--gold-limit",
        str(args.gold_limit),
        "--evaluate",
    ]
    if args.sample_per_source is not None:
        prepare_command.extend(["--sample-per-source", str(args.sample_per_source)])
    run(prepare_command, dry_run=args.dry_run)

    run(
        [
            sys.executable,
            "-m",
            "experiments.analyze_results",
            "--bundle-dir",
            args.bundle_dir,
        ],
        dry_run=args.dry_run,
    )

    print("")
    print("Public benchmark pipeline complete.")
    print(f"Bundle report: {Path(args.bundle_dir) / 'collection_report.md'}")
    print(f"Analysis report: {Path(args.bundle_dir) / 'analysis' / 'analysis_report.md'}")
    print(f"Review sheet: {Path(args.bundle_dir) / 'human_review' / 'review_sheet.csv'}")


if __name__ == "__main__":
    main()
