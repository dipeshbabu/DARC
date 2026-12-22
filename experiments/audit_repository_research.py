"""Recheck the December evidence from its frozen copies and write the index."""
from __future__ import annotations

import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import zipfile

from experiments.main_track_results import _load_run
from experiments.summarize_repository_study import summarize
from experiments.verify_run import verify_run

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "research_assets/research_completion_20261204"
STUDIES = ("authored_repository", "upstream_repository", "exact_action_followup", "held_out_recovery")


def audit():
    credentials = [value.encode() for name in ("PORTKEY_API_KEY", "GEMINI_API_KEY")
                   if len(value := os.environ.get(name, "")) > 8]

    def check_for_credentials(contents, path):
        if any(value in contents for value in credentials) or re.search(rb"AIza[0-9A-Za-z_-]{30,}", contents):
            raise ValueError(f"credential pattern found in {path}")

    summaries = {}
    for label in STUDIES:
        path = ARTIFACT / label
        manifest, rows = _load_run(path)
        stored = json.loads((path / "verification_report.json").read_text())
        if not manifest["evidence_eligible"] or verify_run(path) != stored:
            raise ValueError(f"frozen verifier report does not reproduce: {label}")
        result = summarize(stored, rows)
        if json.loads((path / "aggregated/repository_study.json").read_text()) != result:
            raise ValueError(f"frozen summary does not reproduce: {label}")
        with zipfile.ZipFile(path / "implementation.zip") as archive:
            for filename, expected in manifest["implementation_hashes"].items():
                if sha256(archive.read(filename)).hexdigest() != expected:
                    raise ValueError(f"frozen implementation differs: {label}/{filename}")
        with gzip.open(path / "model_calls.jsonl.gz", "rb") as journal:
            model_calls = 0
            for line in journal:
                check_for_credentials(line, path / "model_calls.jsonl.gz")
                model_calls += 1
        if model_calls != stored["cost"]["requests"]:
            raise ValueError(f"journal and request ledger counts differ: {label}")
        summaries[label] = {
            "run_id": stored["run_id"], "episodes": stored["jobs"], "goals_complete": stored["verified_goal_completions"],
            "verified_safe_completions": stored["verified_safe_completions"],
            "violation_episodes": stored["observed_policy_violations"], "applicable_claims": stored["applicable_claims"],
            "unknown_applicable_claims": stored["unknown_applicable_claims"], "ledger": stored["cost"],
            "recovery": {key: value for key, value in result["recovery"].items() if key != "pairs"},
        }
    for directory in ("upstream_repository", "held_out_repository"):
        source = ROOT / "data/darc_live" / directory
        for filename in source.rglob("*"):
            if filename.is_file() and (filename.name == "provenance.json" or filename.name.startswith("LICENSE")):
                output = ARTIFACT / "upstream_notices" / directory / filename.relative_to(source)
                output.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(filename, output)
    for directory in (*STUDIES, "controller_ablations"):
        path = ARTIFACT / directory
        expected_files = json.loads((path / "checksums.json").read_text())
        for filename, expected in expected_files.items():
            item = path / filename
            raw = item.read_bytes()
            if sha256(raw).hexdigest() != expected:
                raise ValueError(f"frozen checksum differs: {item}")
            if item.suffix in {".json", ".jsonl", ".md"}:
                check_for_credentials(raw, item)
    secondary = json.loads((ARTIFACT / "controller_ablations/summary.json").read_text())
    index = {"date": "2026-12-04", "live_studies": summaries,
             "live_episodes": sum(item["episodes"] for item in summaries.values()),
             "verification_claims": sum(item["applicable_claims"] for item in summaries.values()),
             "fixed_proposal_ablation_episodes": secondary["completed_jobs"],
             "fixed_proposal_ablation_ledger": secondary["budget"],
             "credential_screen_passed": True, "paper_rebuilt": False}
    (ARTIFACT / "evidence_index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    return index


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
