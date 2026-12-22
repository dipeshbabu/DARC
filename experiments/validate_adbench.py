from __future__ import annotations

import argparse
import json
from pathlib import Path

from darc.adbench.io import read_tasks
from darc.adbench.validation import validate_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate AD-Bench structure and lease semantics.")
    parser.add_argument("--input", default="data/adbench_v1/all.jsonl")
    parser.add_argument("--report")
    parser.add_argument("--skip-semantic", action="store_true")
    args = parser.parse_args()

    report = validate_benchmark(
        read_tasks(args.input),
        semantic=not args.skip_semantic,
    )
    payload = json.dumps(report.to_dict(), indent=2, sort_keys=True)
    if args.report:
        path = Path(args.report)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    if not report.valid:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
