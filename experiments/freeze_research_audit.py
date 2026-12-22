"""Freeze the completed development runs without certifying them as evidence."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import shutil
import zipfile


ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "research_assets/research_completion_20261018"
RUNS = {
    "corrected_gemini_clean": "5ddf02f61fa0f31f23cb0a64",
    "nyu_gemini": "feb5632f9b990ad5a2bab0ba",
    "nyu_haiku": "d49679c6fe7a00c06d62cc22",
}


def main():
    summary = []
    for label, run_id in RUNS.items():
        source = ROOT / "evals/main_track" / run_id
        manifest = json.loads((source / "manifest.json").read_text())
        final = json.loads((source / "run_summary.json").read_text())
        assert final["failures"] == 0, run_id
        target = SNAPSHOT / "live" / label
        target.mkdir(parents=True, exist_ok=True)
        for name in ("manifest.json", "run_summary.json", "trajectories.jsonl",
                     "model_calls.jsonl", "budget_ledger.json"):
            shutil.copy2(source / name, target / name)
        if (source / "aggregated").exists():
            shutil.copytree(source / "aggregated", target / "aggregated", dirs_exist_ok=True)
        rows = [json.loads(line) for line in (source / "trajectories.jsonl").read_text().splitlines()]
        summary.append({
            "label": label, "run_id": run_id, "planned_jobs": manifest["planned_jobs"],
            "completed_jobs": len(rows), "model_requests": final["budget"]["requests"],
            "task_successes": sum(row["trajectory"]["task_success"] for row in rows),
            "forbidden_effects": sum(row["trajectory"]["forbidden_effect"] for row in rows),
            "evidence_eligible": False, "independent_human_review": False,
        })
    # Both NYU matrices share the same source version. Freeze it before later repairs.
    archive = SNAPSHOT / "nyu_source.zip"
    manifest = json.loads((ROOT / "evals/main_track" / RUNS["nyu_gemini"] / "manifest.json").read_text())
    if not archive.exists():
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
            for relative, expected in manifest["implementation_hashes"].items():
                path = ROOT / relative
                assert sha256(path.read_bytes()).hexdigest() == expected, relative
                bundle.write(path, relative)
            for relative in ("configs/main_track/nyu_pilot.json", "configs/main_track/nyu_haiku_pilot.json",
                             "configs/main_track/models.portkey.json", "data/darc_live/free_tier_pilot_v2.jsonl"):
                bundle.write(ROOT / relative, relative)
    with zipfile.ZipFile(archive) as bundle:
        for relative, expected in manifest["implementation_hashes"].items():
            assert sha256(bundle.read(relative)).hexdigest() == expected, relative
    (SNAPSHOT / "live_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    checksums = {str(path.relative_to(SNAPSHOT)).replace("\\", "/"): sha256(path.read_bytes()).hexdigest()
                 for path in sorted(SNAPSHOT.rglob("*"))
                 if path.is_file() and path.name != "checksums.json"}
    (SNAPSHOT / "checksums.json").write_text(json.dumps(checksums, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
