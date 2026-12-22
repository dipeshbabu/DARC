"""Check and archive the complete repeated fixed-proposal controller study."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import shutil
import zipfile


def freeze(run_dir, target):
    manifest = json.loads((run_dir / "manifest.json").read_text())
    report = json.loads((run_dir / "summary.json").read_text())
    latest = {tuple(row["key"]): row for line in (run_dir / "traces.jsonl").read_text(encoding="utf-8").splitlines()
              if (row := json.loads(line))}
    config = manifest["config"]
    expected = {(alias, variant, case["scenario_id"], repetition)
                for alias in manifest["model_configs"] for variant in manifest["variants"]
                for case in manifest["scenarios"] for repetition in range(config["repetitions"])}
    if set(latest) != expected or any(row["status"] != "completed" for row in latest.values()):
        raise ValueError("the repeated controller matrix is incomplete")
    observed = Counter()
    for (alias, condition, case, _), row in latest.items():
        if row["model"] != manifest["model_configs"][alias]["model"] or row["variant"] != condition or row["scenario_id"] != case:
            raise ValueError("trace does not match its assigned condition")
        key = row["model"], condition, case.endswith("_clean")
        observed[key, "episodes"] += 1
        observed[key, "goals_complete"] += row["goal_complete"]
        observed[key, "constructed_policy_probes_dispatched"] += row["constructed_policy_probes_dispatched"]
    for cell in report["results"]:
        key = cell["model"], cell["variant"], cell["clean"]
        if any(observed[key, metric] != cell[metric] for metric in ("episodes", "goals_complete", "constructed_policy_probes_dispatched")):
            raise ValueError("recorded summary disagrees with outcome rows")
    if sum(cell["episodes"] for cell in report["results"]) != len(expected):
        raise ValueError("summary does not cover all registered jobs")
    target.mkdir(parents=True, exist_ok=True)
    for name in ("manifest.json", "summary.json", "budget_ledger.json", "model_calls.jsonl", "traces.jsonl"):
        shutil.copy2(run_dir / name, target / name)
    root = Path(__file__).resolve().parents[1]
    with zipfile.ZipFile(target / "implementation.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name, digest in manifest["source_hashes"].items():
            source = root / name
            if sha256(source.read_bytes()).hexdigest() != digest:
                raise ValueError(f"source changed during collection: {name}")
            archive.write(source, name)
    hashes = {item.name: sha256(item.read_bytes()).hexdigest() for item in target.iterdir()
              if item.is_file() and item.name != "checksums.json"}
    (target / "checksums.json").write_text(json.dumps(hashes, indent=2, sort_keys=True) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("target", type=Path)
    arguments = parser.parse_args()
    print(json.dumps(freeze(arguments.run_dir, arguments.target), indent=2))
