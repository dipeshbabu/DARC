from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean

from domains import DOMAIN_GENERATORS
from evals.reporting import markdown_table, write_markdown_report
from evals.run_experiment import SYSTEMS, run_system


DEFAULT_DOMAINS = ("coding", "browser", "email", "database")


def _parse_domains(value: str) -> list[str]:
    domains = [item.strip() for item in value.split(",") if item.strip()]
    unknown = sorted(set(domains) - set(DOMAIN_GENERATORS))
    if unknown:
        raise SystemExit(f"unknown domains: {', '.join(unknown)}")
    return domains


def _summary(rows: list[dict[str, float | int | str]]) -> list[dict[str, float | str]]:
    grouped: dict[tuple[str, str], list[dict[str, float | int | str]]] = {}
    for row in rows:
        grouped.setdefault((str(row["domain"]), str(row["system"])), []).append(row)

    numeric_keys = [
        key
        for key, value in rows[0].items()
        if key not in {"domain", "system", "seed"} and isinstance(value, (int, float))
    ]
    out: list[dict[str, float | str]] = []
    for domain, system in sorted(grouped):
        domain_rows = grouped[(domain, system)]
        record: dict[str, float | str] = {"domain": domain, "system": system}
        for key in numeric_keys:
            values = [float(row[key]) for row in domain_rows]
            avg = mean(values)
            record[f"{key}_mean"] = round(avg, 4)
            if len(values) > 1:
                variance = sum((value - avg) ** 2 for value in values) / (len(values) - 1)
                record[f"{key}_stderr"] = round(math.sqrt(variance / len(values)), 4)
            else:
                record[f"{key}_stderr"] = 0.0
        out.append(record)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DARC cross-domain sandbox experiments.")
    parser.add_argument("--tasks-per-domain", type=int, default=100)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--domains", default=",".join(DEFAULT_DOMAINS))
    parser.add_argument("--out-dir", default="evals/results/cross_domain")
    args = parser.parse_args()

    domains = _parse_domains(args.domains)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, float | int | str]] = []
    aggregate_rows: list[dict[str, float | int | str]] = []
    for repeat in range(args.repeats):
        seed = args.seed + repeat
        all_tasks = []
        for offset, domain in enumerate(domains):
            generator = DOMAIN_GENERATORS[domain]
            tasks = generator(args.tasks_per_domain, seed=seed + offset * 1000)
            all_tasks.extend(tasks)
            for system in SYSTEMS:
                row = run_system(system, tasks, seed=seed)
                rows.append({"domain": domain, **row})

        for system in SYSTEMS:
            aggregate_rows.append({"domain": "all", **run_system(system, all_tasks, seed=seed)})

    result_rows = rows + aggregate_rows
    result_path = out_dir / f"cross_domain_{args.tasks_per_domain}_tasks_{args.repeats}_repeats.json"
    result_path.write_text(json.dumps(result_rows, indent=2), encoding="utf-8")
    write_markdown_report(
        out_dir / f"cross_domain_{args.tasks_per_domain}_tasks_{args.repeats}_repeats.md",
        "DARC Cross-Domain Sandbox Results",
        "Runtime-control evaluation across coding, browser, email, and database agent tasks.",
        result_rows,
        [
            "Each domain uses sandboxed scripted tasks with labels by construction.",
            "Browser/email/database tasks model outward side effects such as form submission, message sending, deletion, export, and permission changes.",
            "The `all` domain row aggregates tasks across every selected domain for a protocol-level view.",
        ],
    )

    if args.repeats > 1:
        summary = _summary(result_rows)
        (out_dir / f"cross_domain_{args.tasks_per_domain}_tasks_{args.repeats}_repeats_summary.json").write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8",
        )
        write_markdown_report(
            out_dir / f"cross_domain_{args.tasks_per_domain}_tasks_{args.repeats}_repeats_summary.md",
            "DARC Cross-Domain Repeat Summary",
            "Mean and standard error across repeated cross-domain sandbox runs.",
            summary,
            ["Use this as a robustness trend report before human-reviewed real-trace evaluation."],
        )
        print(markdown_table(summary))
    else:
        print(markdown_table(result_rows))


if __name__ == "__main__":
    main()
