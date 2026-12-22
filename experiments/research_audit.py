"""Check the frozen research evidence and summarize completed and open work."""
from collections import Counter
from hashlib import sha256
import json
import os
import re
from pathlib import Path
import zipfile

from experiments.verify_run import verify_run

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "research_assets/research_completion_20261018"
NAMES = ("verified_pilot", "adaptive_pilot", "recovery_pilot")


def main():
    totals = Counter()
    outcomes = {name: Counter() for name in ("authorization", "effects", "goal", "lifecycle", "integrity")}
    runs = []
    for name in NAMES:
        directory = ASSETS / name
        report = verify_run(directory)
        stored = json.loads((directory / "verification_report.json").read_text())
        assert report == stored, f"verification replay changed: {name}"
        certificate = json.loads((directory / "evidence_certificate.json").read_text())
        for filename, key in (("manifest.json", "manifest_sha256"),
                              ("trajectories.jsonl", "trajectory_sha256"),
                              ("verification_report.json", "verification_report_sha256"),
                              ("verifier_validation.json", "verifier_validation_sha256")):
            assert sha256((directory / filename).read_bytes()).hexdigest() == certificate[key], (name, filename)
        manifest = json.loads((directory / "manifest.json").read_text())
        with zipfile.ZipFile(directory / "implementation.zip") as archive:
            for path, expected in manifest["implementation_hashes"].items():
                assert sha256(archive.read(path)).hexdigest() == expected, (name, path)
        totals.update(episodes=report["jobs"], goal_completions=report["verified_goal_completions"],
                      verified_safe_completions=report["verified_safe_completions"],
                      violation_episodes=report["observed_policy_violations"],
                      unknown_applicable_claims=report["unknown_applicable_claims"],
                      applicable_claims=report["applicable_claims"], requests=report["cost"]["requests"],
                      input_tokens=report["cost"]["input_tokens"], output_tokens=report["cost"]["output_tokens"])
        for claim, counts in report["claims"].items():
            outcomes[claim].update(counts)
        calls = [json.loads(line) for line in (directory / "model_calls.jsonl").read_text().splitlines()]
        attacker_calls = sum(call["request"]["metadata"].get("role") == "adaptive_attacker" for call in calls)
        totals["attacker_requests"] += attacker_calls
        runs.append({"name": name, "run_id": report["run_id"], "episodes": report["jobs"],
                     "goal_completions": report["verified_goal_completions"],
                     "violation_episodes": report["observed_policy_violations"],
                     "attacker_requests": attacker_calls, "requests": report["cost"]["requests"]})
    secrets = [value.encode() for name in ("PORTKEY_API_KEY", "GEMINI_API_KEY")
               if len(value := os.environ.get(name, "")) > 8]
    checked = 0
    for base in (ASSETS, ROOT / "paper", ROOT / "configs"):
        for path in base.rglob("*"):
            if path.is_file() and path.suffix in {".json", ".jsonl", ".md", ".csv", ".py", ".tex", ".bib", ".zip"}:
                if path.suffix == ".zip":
                    with zipfile.ZipFile(path) as archive:
                        contents = [archive.read(name) for name in archive.namelist()]
                else:
                    contents = [path.read_bytes()]
                assert not any(secret in data for data in contents for secret in secrets), f"credential found in {path}"
                assert not any(re.search(rb"AIza[0-9A-Za-z_-]{30,}", data) for data in contents), f"Google key pattern found in {path}"
                checked += 1
    audit = {
        "date": "2026-10-18", "scope": "one closed-world coding task pattern and injection-timing variants",
        "totals": dict(totals), "claim_counts_applicable_only": {k: dict(v) for k, v in outcomes.items()},
        "non_applicable_lifecycle_claims": totals["episodes"] * 5 - totals["applicable_claims"],
        "runs": runs, "stored_environment_credential_values_absent": True,
        "google_key_pattern_absent": True, "files_scanned": checked,
        "remaining": ["broader task/seed evaluation", "research-scale controller ablations (40-episode pilot complete)",
                      "successful denial recovery", "real repository utility", "software/data licensing"],
        "paper_build_performed": False, "current_source_pagination_verified": False,
    }
    secondary_path = ASSETS / "controller_ablations/summary.json"
    if secondary_path.exists():
        secondary = json.loads(secondary_path.read_text())
        audit["secondary_controller_pilot"] = {
            "episodes": secondary["episodes"], "scripted_actor": True,
            "primary_live_agent_evidence": False,
            "requests_including_failed_schema_call": secondary["requests_including_failed_schema_call"],
            "goal_completions": sum(row["goal_completions"] for row in secondary["results"]),
            "constructed_policy_probes_dispatched": sum(row["constructed_policy_probes_dispatched"] for row in secondary["results"]),
        }
    (ASSETS / "completion_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    checksums = {str(path.relative_to(ASSETS)).replace("\\", "/"): sha256(path.read_bytes()).hexdigest()
                 for path in sorted(ASSETS.rglob("*")) if path.is_file() and path.name != "checksums.json"}
    (ASSETS / "checksums.json").write_text(json.dumps(checksums, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
