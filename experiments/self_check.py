from __future__ import annotations

import json
import os
import platform
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    required = [
        "darc",
        "experiments",
        "evals",
        "policies/coding_agent_policy.yaml",
        "policies/browser_agent_policy.yaml",
        "policies/email_agent_policy.yaml",
        "policies/database_agent_policy.yaml",
        "schemas",
        "data/REAL_EXPERIMENT_DATA_REQUIREMENTS.md",
        "data/public_benchmark_manifest.template.json",
    ]
    missing = [path for path in required if not (root / path).exists()]
    report = {
        "python": sys.version,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "root": str(root),
        "missing": missing,
        "ok": not missing,
    }
    print(json.dumps(report, indent=2))
    if missing:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
