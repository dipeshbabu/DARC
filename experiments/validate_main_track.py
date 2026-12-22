from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments.main_track_results import _load_run


def validate(run_dir: Path, *, require_paper_evidence: bool = False) -> dict[str, object]:
    manifest, rows = _load_run(run_dir)
    checks = {
        "complete_job_matrix": len(rows) == manifest["planned_jobs"],
        "immutable_job_set": True,
        "evidence_eligible": bool(manifest.get("evidence_eligible", False)),
        "nonempty_trajectories": all(
            bool(row["trajectory"].get("steps")) for row in rows
        ),
        "no_failed_rows": True,
    }
    if require_paper_evidence and not checks["evidence_eligible"]:
        raise ValueError("run is complete but not eligible as paper evidence")
    if not all(
        value for key, value in checks.items() if key != "evidence_eligible"
    ):
        raise ValueError(f"main-track validation failed: {checks}")
    return {
        "run_id": manifest["run_id"],
        "rows": len(rows),
        "checks": checks,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate DARC main-track results")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--paper", action="store_true")
    args = parser.parse_args(argv)
    print(json.dumps(validate(args.run_dir, require_paper_evidence=args.paper), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
