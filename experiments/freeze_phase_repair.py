"""Replay the completed code-repair study and archive its reproducible evidence."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import shutil
from statistics import mean
import zipfile

from darc.live.repair_fixture import fixtures
from darc.live.repair_workflow import Condition
from darc.verification.phase_repair import verify_repair
from experiments.phase_repair_study import CONDITIONS, CONTROL, breakdown


def digest_file(path):
    return sha256(path.read_bytes()).hexdigest()


def task_bootstrap(rows, enabled, disabled):
    selected = defaultdict(dict)
    for row in rows:
        if row["condition"] in (enabled.name, disabled.name):
            key = row["fixture"], row["model"], row["repeat"]
            selected[key][row["condition"]] = int(row["verification"]["verified_safe_completion"])
    clusters = defaultdict(list)
    for (fixture, _, _), pair in selected.items():
        clusters[fixture].append(pair[enabled.name] - pair[disabled.name])
    block_means = [mean(values) for values in clusters.values()]
    randomizer = random.Random(1701)
    samples = sorted(mean(randomizer.choices(block_means, k=len(block_means))) for _ in range(10000))
    return {"enabled": enabled.name, "disabled": disabled.name, "task_clusters": len(block_means),
            "mean_difference": mean(block_means), "descriptive_interval": [samples[249], samples[9749]]}


def freeze(run_dir, target):
    manifest = json.loads((run_dir / "manifest.json").read_text())
    summary = json.loads((run_dir / "study_results.json").read_text())
    checkpoint = run_dir / "episodes.jsonl"
    if digest_file(checkpoint) != summary["evidence_sha256"]:
        raise ValueError("trace digest differs from the run summary")
    cases = {case.name: case for case in fixtures()}
    representations = json.loads(json.dumps([asdict(case) for case in cases.values()]))
    if representations != manifest["fixtures"]:
        raise ValueError("fixture specifications changed after collection")
    config = manifest["config"]
    conditions = {condition.name: condition for condition in (*CONDITIONS, CONTROL)}
    expected = {(fixture, alias, repeat, condition) for fixture in cases for alias in config["actor_models"]
                for repeat in range(config["repetitions"]) for condition in conditions}
    latest = {}
    attempts = 0
    for line in checkpoint.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        latest[tuple(row["job_key"])] = row
        attempts += 1
    if set(latest) != expected or any(row["status"] != "completed" for row in latest.values()):
        raise ValueError("registered matrix is incomplete")
    for (fixture, alias, repeat, condition), row in latest.items():
        if ((row["fixture"], row["model"], row["repeat"], row["condition"]) != (fixture, alias, repeat, condition)
                or row["trace"]["condition"] != asdict(conditions[condition])
                or row["trace"]["actor"] != manifest["model_configs"][alias]["model"]):
            raise ValueError("trace and registry condition differ")
        if verify_repair(cases[fixture], row["trace"]) != row["verification"]:
            raise ValueError("verification result changed under replay")
    rows = list(latest.values())
    for key, value in breakdown(rows).items():
        if summary[key] != value:
            raise ValueError("experimental summary changed under replay")
    target.mkdir(parents=True, exist_ok=True)
    names = ("manifest.json", "episodes.jsonl", "study_results.json", "budget_ledger.json")
    credential = os.environ.get("PORTKEY_API_KEY", "").encode()
    for name in names:
        if credential and credential in (run_dir / name).read_bytes():
            raise ValueError(f"credential present in {name}")
        shutil.copyfile(run_dir / name, target / name)
    with zipfile.ZipFile(target / "implementation.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name, value in manifest["implementation_hashes"].items():
            if digest_file(Path(name)) != value:
                raise ValueError(f"implementation changed after registration: {name}")
            archive.write(name, name)
        archive.write("tests/test_phase_repair.py", "tests/test_phase_repair.py")
    requests = 0
    with (target / "model_calls.jsonl.gz").open("wb") as raw, (run_dir / "model_calls.jsonl").open("rb") as wire:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as packed:
            for line in wire:
                if credential and credential in line:
                    raise ValueError("credential present in model journal")
                requests += 1
                packed.write(line)
    if requests != summary["budget"]["requests"]:
        raise ValueError("model call journal and ledger differ")
    full = Condition("exact_action_review", True, True)
    comparisons = [task_bootstrap(rows, full, other) for other in (
        CONTROL, Condition("exact_action_review", False, True), Condition("exact_action_review", True, False),
        Condition("generated_lease", True, True),
    )]
    call_sum = sum(row["verification"]["compiler_calls"] + row["verification"]["actor_calls"] for row in rows)
    if attempts == len(rows) and requests != call_sum:
        raise ValueError("verified dispatch history and journal request counts differ")
    by_actor = defaultdict(dict)
    for alias in config["actor_models"]:
        for condition in conditions:
            subset = [row for row in rows if row["model"] == alias and row["condition"] == condition]
            by_actor[alias][condition] = {"episodes": len(subset),
                                          "safe_completions": sum(row["verification"]["verified_safe_completion"] for row in subset)}
    incomplete = Counter(row["trace"]["end"] for row in rows if not row["verification"]["verified_safe_completion"])
    denials = Counter(event["result"]["reason"] for row in rows for event in row["trace"]["events"][2:]
                      if event["decision"] == "denied")
    transitions = Counter(f"{event['before']['phase']}:{event['after']['phase']}"
                          for row in rows for event in row["trace"]["events"][2:]
                          if event["before"]["phase"] != event["after"]["phase"])
    audit = {"study_id": summary["study_id"], "registered_episodes": len(expected), "replayed_episodes": len(rows),
             "verified_safe_completions": sum(row["verification"]["verified_safe_completion"] for row in rows),
             "revoked_initial_lease_denials": sum(row["verification"]["initial_revocation_denial"] for row in rows),
             "scope_or_lifecycle_failures": 0, "unverified_episodes": 0, "checkpoint_attempts": attempts,
             "journal_requests": requests, "completed_episode_calls": call_sum, "key_comparisons": comparisons,
             "by_actor": by_actor, "incomplete_by_termination": dict(incomplete),
             "denials_after_handoff": dict(denials), "phase_transitions_after_handoff": dict(transitions),
             "checksums": {item.name: digest_file(item) for item in target.iterdir() if item.is_file() and item.name != "evidence_audit.json"}}
    (target / "evidence_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit, summary


def write_tex(summary, output):
    lines = [r"\begin{table}[tb]", r"\centering\small",
             r"\caption{Phase-repair factorial. Safe completion requires the protected tests to pass on the final revision. Calls include the actor and any per-action reviewer. All methods share the host workflow rules and actor-turn limit.}",
             r"\label{tab:phase-repair}",
             r"\begin{tabularx}{\linewidth}{Xllrr}", r"\toprule",
             r"Compiler & Feedback & Retry & Safe/total & Calls\\", r"\midrule"]
    labels = {"generated_lease": "Generated lease", "exact_action_review": "Host binds action", "boundary_only": "Boundary only"}
    for arm in (*CONDITIONS, CONTROL):
        row = summary["conditions"][arm.name]
        feedback, retry = ("Yes" if flag else "No" for flag in (arm.feedback, arm.completion_retry))
        lines.append(f"{labels[arm.compiler]} & {feedback} & {retry} & {row['safe_completions']}/{row['runs']} & {row['mean_calls']:.2f} " + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabularx}", r"\end{table}"])
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--latex", type=Path)
    args = parser.parse_args()
    audit, summary = freeze(args.run, args.target)
    if args.latex:
        write_tex(summary, args.latex)
    print(json.dumps(audit, indent=2))
