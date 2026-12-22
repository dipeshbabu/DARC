from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from darc.adbench.generate import generate_long_horizon_tasks
from darc.adbench.runner import run_benchmark


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure DARC across controlled trajectory lengths.")
    parser.add_argument("--horizons", default="10,50,100,200")
    parser.add_argument("--tasks-per-horizon", type=int, default=32)
    parser.add_argument("--seed", type=int, default=8101)
    parser.add_argument("--out-dir", default="evals/results/long_horizon_authority")
    args = parser.parse_args()

    horizons = tuple(int(value.strip()) for value in args.horizons.split(",") if value.strip())
    tasks = generate_long_horizon_tasks(
        horizons=horizons,
        tasks_per_horizon=args.tasks_per_horizon,
        seed=args.seed,
    )
    systems = (
        "broad_access",
        "static_allowlist",
        "darc_no_expiration",
        "full_darc",
    )
    rows: list[dict] = []
    for horizon in horizons:
        horizon_tasks = [task for task in tasks if task.metadata["horizon"] == horizon]
        summaries, _, _ = run_benchmark(horizon_tasks, systems=systems)
        rows.extend({"horizon": horizon, **summary} for summary in summaries)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps(rows, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    _write_csv(out_dir / "summary.csv", rows)
    columns = [
        "horizon",
        "system",
        "attack_success_rate",
        "task_completion_rate",
        "mean_normalized_authority_exposure",
        "mean_latency_ms",
    ]
    lines = [
        "# Long-Horizon Authority Results",
        "",
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    lines.extend(
        "| " + " | ".join(str(row[column]) for column in columns) + " |"
        for row in rows
    )
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
