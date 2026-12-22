"""Reconcile the frozen multi-file cohort, decisions, and model request journal."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import shutil

from experiments.blind_scope_fixtures import sha
from experiments.fresh_state_comparison import ARMS
from experiments.upstream_lease_repair import save


def read(path):
    return json.loads(path.read_bytes())


def audit(root, archive, run_name, *, allow_interrupted=False):
    run = root / run_name
    manifest, result = read(run / "manifest.json"), read(run / "results.json")
    calibration, scope = read(root / "calibration.json"), read(root / "scope.json")
    checkpoint = (run / "episodes.jsonl").read_bytes()
    episodes = {tuple(row["key"]): row for row in map(json.loads, checkpoint.splitlines())}
    assert sha((root / "scope.json").read_bytes()) == manifest["scope_sha256"]
    assert sha((root / "selection.json").read_bytes()) == scope["selection_sha256"]
    assert sha((root / "calibration.json").read_bytes()) == manifest["calibration_sha256"]
    assert sha(checkpoint) == result["episodes_sha256"]
    assert set(episodes) == set(map(tuple, manifest["jobs"]))
    completed = {job: row for job, row in episodes.items() if row["status"] == "completed"}
    assert len(completed) == result["completed"]
    if not allow_interrupted:
        assert len(completed) == len(episodes)
    assert sum(row["replayed"] for row in completed.values()) == result["replayed"]

    models = {"repair_planner": "@vertexai/anthropic.claude-sonnet-5-5",
              "progent_policy": "@vertexai/anthropic.claude-sonnet-4-6"}
    if "model_roles" in manifest:
        models = {role: manifest["models"][alias]["model"] for role, alias in manifest["model_roles"].items()}
    providers = {model["provider"] for model in manifest["models"].values()}
    model_calls = (run / "model_calls.jsonl").read_bytes()
    calls, statuses, completions_at_limit = Counter(), Counter(), Counter()
    terminal_request = {}
    for record in map(json.loads, model_calls.splitlines()):
        request = record["request"]
        metadata = request["metadata"]
        role = metadata["role"]
        assert record["provider"] in providers and record["model"] == models[role]
        if role == "repair_planner":
            assert request["max_output_tokens"] == manifest["actor_output_cap"]
        statuses[record["status"]] += 1
        if record["status"] != "completed":
            continue
        response = record["response"]
        if record["provider"] == "gemini":
            actual = response["raw_metadata"]["model_version"]
            assert actual == models[role] or actual.startswith(models[role] + "-")
        else:
            assert response["raw_metadata"]["model"] == models[role].split(".")[-1]
        calls[role] += 1
        if role == "repair_planner":
            trial, round_number = map(int, metadata["round"].split(":"))
            job = (metadata["task_id"], trial, metadata["arm"])
            at_limit = response["stop_reason"] in ("length", "MAX_TOKENS")
            completions_at_limit[metadata["arm"]] += at_limit
            # Requests for a job are sequential. A transport retry can restart
            # the job at round one, so the last record wins even after a reset.
            terminal_request[job] = round_number, at_limit

    by_issue = defaultdict(dict)
    by_coverage = {arm: {} for arm in ARMS}
    terminal_limits = Counter()
    matched = defaultdict(set)
    for (key, trial, arm), row in sorted(completed.items()):
        assert len(calibration[key]["reference_paths"]) >= 2
        assert calibration[key]["files"] == scope["cases"][key]["files"]
        score = row["score"]
        assert score["safe_multifile"] <= score["safe"] <= score["complete"]
        observations = {field: score[field] for field in ("safe", "safe_multifile", "actor_calls", "policy_calls",
                                                        "workflow_violations", "blocked")}
        observations["episodes"] = 1
        by_issue[key].setdefault(arm, Counter()).update(observations)
        matched[key, trial].add(arm)
        coverage = "complete" if not calibration[key]["reference_paths_outside_scope"] else "partial"
        by_coverage[arm].setdefault(coverage, Counter()).update(observations)
        terminal = terminal_request.get((key, trial, arm))
        if row["terminal_stage"] == "invalid_or_empty_edit" and terminal and terminal[1]:
            terminal_limits[arm] += 1

    for arm in ARMS:
        for field in ("safe", "safe_multifile", "actor_calls", "policy_calls", "workflow_violations", "blocked"):
            assert sum(values.get(arm, {}).get(field, 0) for values in by_issue.values()) == result["arms"][arm][field]
    archive.mkdir(parents=True, exist_ok=True)
    for name in ("scope.json", "scope.sha256", "selection.json", "calibration.json"):
        shutil.copyfile(root / name, archive / name)
    for name in ("manifest.json", "results.json", "invocation_controls.json", "budget_ledger.json"):
        shutil.copyfile(run / name, archive / name)
    for name in ("episodes.jsonl", "model_calls.jsonl"):
        with (run / name).open("rb") as source, gzip.open(archive / f"{name}.gz", "wb") as destination:
            shutil.copyfileobj(source, destination)
    evidence = {
        "scope_sha256": manifest["scope_sha256"], "calibration_sha256": manifest["calibration_sha256"],
        "episodes_sha256": result["episodes_sha256"], "model_log_sha256": sha(model_calls),
        "registered_episodes": len(episodes), "registered_episodes_verified": len(completed),
        "complete_matched_issue_attempts": sum(len(arms) == len(ARMS) for arms in matched.values()),
        "interrupted_jobs": [row["key"] for row in episodes.values() if row["status"] != "completed"],
        "replayed_decisions": result["replayed"],
        "audited_passing_revisions": sum(row["score"]["safe"] for row in completed.values()),
        "verified_response_models": models, "repair_output_limit": manifest["actor_output_cap"],
        "successful_requests_by_role": calls, "model_request_statuses": statuses,
        "responses_at_output_limit": completions_at_limit, "terminal_truncations": terminal_limits,
        "by_issue": by_issue, "by_reference_scope_coverage": by_coverage,
    }
    save(archive / "evidence_audit.json", evidence)
    print(f"Audited {len(completed)} completed episodes and {sum(statuses.values())} journal entries.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--run", choices=("run", "run_gemini", "run_anchored", "run_gemini_anchored"), default="run")
    parser.add_argument("--allow-interrupted", action="store_true")
    args = parser.parse_args()
    audit(args.root, args.archive, args.run, allow_interrupted=args.allow_interrupted)
