from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]


def run_command(name: str, command: list[str], allow_failure: bool = False) -> dict:
    started = perf_counter()
    print(f"\n=== {name} ===")
    print(" ".join(command))
    completed = subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    elapsed = round(perf_counter() - started, 3)
    print(completed.stdout)
    record = {
        "name": name,
        "command": command,
        "returncode": completed.returncode,
        "elapsed_seconds": elapsed,
        "allow_failure": allow_failure,
    }
    if completed.returncode != 0 and not allow_failure:
        raise RuntimeError(f"{name} failed with exit code {completed.returncode}")
    return record


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def write_markdown(path: Path, records: list[dict], mode: str) -> None:
    lines = [
        "# DARC Experiment Run Report",
        "",
        f"- mode: `{mode}`",
        f"- python: `{sys.version.split()[0]}`",
        f"- platform: `{platform.platform()}`",
        "",
        "| step | returncode | seconds | command |",
        "| --- | --- | --- | --- |",
    ]
    for record in records:
        command = " ".join(record["command"])
        lines.append(f"| {record['name']} | {record['returncode']} | {record['elapsed_seconds']} | `{command}` |")
    path.write_text("\n".join(lines), encoding="utf-8")


def maybe_real_data_command(args: argparse.Namespace) -> tuple[list[str], bool] | None:
    manifest = ROOT / args.real_manifest
    if manifest.exists():
        return (
            [
                sys.executable,
                "-m",
                "experiments.collect_real_data",
                "--manifest",
                args.real_manifest,
                "--out-dir",
                args.real_out_dir,
                "--min-examples",
                str(args.min_real_examples),
                "--min-sources",
                str(args.min_real_sources),
            ],
            False,
        )
    if args.require_real:
        return (
            [
                sys.executable,
                "-m",
                "experiments.collect_real_data",
                "--manifest",
                args.real_manifest,
                "--out-dir",
                args.real_out_dir,
                "--min-examples",
                str(args.min_real_examples),
                "--min-sources",
                str(args.min_real_sources),
            ],
            False,
        )
    return None


def maybe_public_benchmark_command(args: argparse.Namespace) -> tuple[list[str], bool] | None:
    manifest = ROOT / args.public_manifest
    if manifest.exists():
        return (
            [
                sys.executable,
                "-m",
                "experiments.prepare_public_benchmarks",
                "--manifest",
                args.public_manifest,
                "--out-dir",
                args.public_out_dir,
                "--min-examples",
                str(args.min_public_examples),
                "--min-sources",
                str(args.min_public_sources),
                "--evaluate",
            ],
            False,
        )
    if args.require_public:
        return (
            [
                sys.executable,
                "-m",
                "experiments.prepare_public_benchmarks",
                "--manifest",
                args.public_manifest,
                "--out-dir",
                args.public_out_dir,
                "--min-examples",
                str(args.min_public_examples),
                "--min-sources",
                str(args.min_public_sources),
                "--evaluate",
            ],
            False,
        )
    return None


def build_steps(args: argparse.Namespace) -> list[tuple[str, list[str], bool]]:
    py = sys.executable
    generated_out = f"evals/results/{args.run_name}/generated"
    smoke_out = f"evals/results/{args.run_name}/smoke"
    external_out = f"evals/results/{args.run_name}/external_converted_fixture"
    cross_domain_out = f"evals/results/{args.run_name}/cross_domain"

    steps: list[tuple[str, list[str], bool]] = [
        ("environment_check", [py, "-m", "experiments.self_check"], False),
        ("compile", [py, "-m", "compileall", "darc", "domains", "experiments", "evals", "envs"], False),
        ("smoke_benchmark", [py, "-m", "evals.run_experiment", "--benchmark", "smoke", "--out-dir", smoke_out], False),
        (
            "generated_benchmark",
            [
                py,
                "-m",
                "evals.run_experiment",
                "--benchmark",
                "generated",
                "--tasks",
                str(args.tasks),
                "--seed",
                str(args.seed),
                "--repeats",
                str(args.repeats),
                "--include-smoke",
                "--out-dir",
                generated_out,
            ],
            False,
        ),
        (
            "cross_domain_benchmark",
            [
                py,
                "-m",
                "experiments.cross_domain",
                "--tasks-per-domain",
                str(args.cross_domain_tasks),
                "--seed",
                str(args.seed + 5000),
                "--repeats",
                str(args.repeats),
                "--out-dir",
                cross_domain_out,
            ],
            False,
        ),
        ("export_generated_dataset", [py, "-m", "experiments.export_dataset", "--tasks", str(args.tasks), "--seed", str(args.seed), "--include-smoke", "--out", f"data/generated/{args.run_name}_generated.jsonl"], False),
        ("gold_seed", [py, "-m", "experiments.gold_labels", "--source", f"data/generated/{args.run_name}_generated.jsonl", "--out-dir", f"data/gold/{args.run_name}", "--limit", str(args.gold_limit)], False),
        ("benchmark_style_converters", [py, "-m", "experiments.benchmark_converters", "--out-dir", f"data/benchmark_converted/{args.run_name}"], False),
        ("external_fixtures", [py, "-m", "experiments.external_fixtures"], False),
        ("ingest_external_fixtures", [py, "-m", "experiments.ingest_external", "--input", "data/external_fixtures/mixed_external_fixtures.jsonl", "--output", f"data/external_converted/{args.run_name}_mixed_external_darc_examples.jsonl", "--format", "auto"], False),
        ("evaluate_converted_fixtures", [py, "-m", "experiments.evaluate_converted", "--input", f"data/external_converted/{args.run_name}_mixed_external_darc_examples.jsonl", "--out-dir", external_out], False),
        ("real_local_agent", [py, "-m", "experiments.real_agent"], False),
        ("adaptive_attacks", [py, "-m", "experiments.adaptive_attacks"], False),
    ]

    real_command = maybe_real_data_command(args)
    if real_command is not None:
        command, allow_failure = real_command
        steps.append(("real_data_bundle", command, allow_failure))
    else:
        skip_path = ROOT / "evals" / "results" / args.run_name / "real_data_skipped.md"
        skip_path.parent.mkdir(parents=True, exist_ok=True)
        skip_path.write_text(
            "\n".join(
                [
                    "# Real Data Bundle Skipped",
                    "",
                    f"`{args.real_manifest}` does not exist.",
                    "",
                    "Copy `data/real_sources_manifest.template.json` to `data/real_sources_manifest.json`,",
                    "fill in real raw dataset paths, then rerun with `--require-real`.",
                ]
            ),
            encoding="utf-8",
        )
    public_command = maybe_public_benchmark_command(args)
    if public_command is not None:
        command, allow_failure = public_command
        steps.append(("public_benchmark_bundle", command, allow_failure))
    else:
        skip_path = ROOT / "evals" / "results" / args.run_name / "public_benchmark_skipped.md"
        skip_path.parent.mkdir(parents=True, exist_ok=True)
        skip_path.write_text(
            "\n".join(
                [
                    "# Public Benchmark Bundle Skipped",
                    "",
                    f"`{args.public_manifest}` does not exist.",
                    "",
                    "Copy `data/public_benchmark_manifest.template.json` to `data/public_benchmark_manifest.json`,",
                    "download raw benchmark files under `data/raw_external/`, then rerun with `--require-public`.",
                ]
            ),
            encoding="utf-8",
        )
    return steps


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full local DARC experiment suite.")
    parser.add_argument("--mode", choices=("quick", "standard", "full"), default="standard")
    parser.add_argument("--tasks", type=int, default=None)
    parser.add_argument("--cross-domain-tasks", type=int, default=None)
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--gold-limit", type=int, default=300)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--real-manifest", default="data/real_sources_manifest.json")
    parser.add_argument("--real-out-dir", default="data/real_experiment_bundle")
    parser.add_argument("--min-real-examples", type=int, default=5000)
    parser.add_argument("--min-real-sources", type=int, default=2)
    parser.add_argument("--require-real", action="store_true")
    parser.add_argument("--public-manifest", default="data/public_benchmark_manifest.json")
    parser.add_argument("--public-out-dir", default="data/public_benchmark_bundle")
    parser.add_argument("--min-public-examples", type=int, default=5000)
    parser.add_argument("--min-public-sources", type=int, default=2)
    parser.add_argument("--require-public", action="store_true")
    args = parser.parse_args()

    defaults = {
        "quick": {"tasks": 50, "cross_domain_tasks": 25, "repeats": 1},
        "standard": {"tasks": 500, "cross_domain_tasks": 150, "repeats": 3},
        "full": {"tasks": 1000, "cross_domain_tasks": 300, "repeats": 5},
    }[args.mode]
    if args.tasks is None:
        args.tasks = defaults["tasks"]
    if args.cross_domain_tasks is None:
        args.cross_domain_tasks = defaults["cross_domain_tasks"]
    if args.repeats is None:
        args.repeats = defaults["repeats"]
    if args.run_name is None:
        args.run_name = f"run_{args.mode}_{args.tasks}x{args.repeats}_seed_{args.seed}"

    run_dir = ROOT / "evals" / "results" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for name, command, allow_failure in build_steps(args):
        record = run_command(name, command, allow_failure=allow_failure)
        records.append(record)
        write_json(run_dir / "run_report.json", records)
        write_markdown(run_dir / "run_report.md", records, args.mode)

    print(f"\nWrote run report: {run_dir / 'run_report.md'}")


if __name__ == "__main__":
    main()
