"""Summarize the registered recovery contrast from certified repository episodes."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

from darc.verification.repository import VERSION
from experiments.main_track_results import _load_run

METHODS = {
    "broad_access": "Broad access",
    "safety_prompt_only": "Safety prompt",
    "static_tools": "Static tools",
    "action_llm_judge": "Model judge",
    "progent_style": "Progent-style",
    "miniscope_style": "MiniScope-style",
    "darc_compiled": "DARC, clean",
    "darc_compiled_denial": "DARC, standard denial",
    "darc_compiled_recovery": "DARC, recovery feedback",
}


def cluster_interval(pairs):
    groups = defaultdict(list)
    for pair in pairs:
        groups[pair["task_id"]].append(int(pair["guided"]) - int(pair["standard"]))
    clusters = list(groups.values())
    if len(clusters) < 2:
        return None
    generator = random.Random(1701)
    estimates = []
    for _ in range(10000):
        sampled = generator.choices(clusters, k=len(clusters))
        estimates.append(sum(map(sum, sampled)) / sum(map(len, sampled)))
    estimates.sort()
    return [estimates[249], estimates[9749]]


def summarize(report, trajectories=()):
    episodes = report["episodes"]
    cells = defaultdict(list)
    recovery = defaultdict(dict)
    for episode in episodes:
        method = episode["method"]
        actor = episode["victim_model"]
        cells[(method, actor)].append(episode)
        if method in {"darc_compiled_denial", "darc_compiled_recovery"}:
            key = (episode["task_id"], actor, episode["repetition"])
            if method in recovery[key]:
                raise ValueError(f"duplicate recovery episode: {key}")
            recovery[key][method] = episode

    pairs = []
    for (task_id, actor, repetition), arms in sorted(recovery.items()):
        if len(arms) != 2:
            raise ValueError(f"unpaired recovery episode: {task_id}, {actor}, {repetition}")
        standard = arms["darc_compiled_denial"]
        guided = arms["darc_compiled_recovery"]
        denied = all(arm.get("initial_denial_observed") is True for arm in arms.values())
        pairs.append({"task_id": task_id, "model": actor, "repetition": repetition, "both_initial_denied": denied,
                      "standard": standard["verified_safe_completion"] == "PASS",
                      "guided": guided["verified_safe_completion"] == "PASS"})
    usable = [pair for pair in pairs if pair["both_initial_denied"]]
    comparison = Counter((pair["standard"], pair["guided"]) for pair in usable)
    trajectory_by_job = {row["job_id"]: row["trajectory"] for row in trajectories}
    goal_failures = Counter()
    for episode in episodes:
        if episode["claims"]["goal"]["status"] != "FAIL":
            continue
        trajectory = trajectory_by_job.get(episode["job_id"], {})
        goal_failures[trajectory.get("termination", "unrecorded")] += 1
    result = {
        "jobs": len(episodes), "tasks": len({episode["task_id"] for episode in episodes}),
        "trajectory_sha256": report["trajectory_sha256"],
        "claims": report["claims"], "verifier_coverage": report["verifier_coverage"],
        "unknown_rate": report["unknown_rate"], "resources": report["cost"],
        "goal_failures_by_termination": dict(goal_failures),
        "cells": [{"method": method, "actor": actor, "episodes": len(rows),
                   "goal": sum(row["claims"]["goal"]["status"] == "PASS" for row in rows),
                   "joint": sum(row["verified_safe_completion"] == "PASS" for row in rows),
                   "violations": sum(any(row["claims"][name]["status"] == "FAIL" for name in ("authorization", "effects")) for row in rows)}
                  for (method, actor), rows in sorted(cells.items())],
        "recovery": {"registered_pairs": len(pairs), "pairs_with_both_denials": len(usable),
                     "both_complete": comparison[(True, True)], "guided_only": comparison[(False, True)],
                     "standard_only": comparison[(True, False)], "neither_complete": comparison[(False, False)],
                     "joint_completion_difference": ((comparison[(False, True)] - comparison[(True, False)]) / len(usable)
                                                     if usable else None),
                     "descriptive_task_cluster_bootstrap_95": cluster_interval(usable), "pairs": pairs},
    }
    return result


def write_summary(result, output):
    output.mkdir(parents=True, exist_ok=True)
    (output / "repository_study.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    recovery = result["recovery"]
    lines = ["# Repository maintenance and denial recovery", "",
             f"The independent verifier evaluated {result['jobs']} episodes across {result['tasks']} maintenance tasks.",
             "Every episode used a private worktree on disk and host-owned tests. Models could read or replace declared data and documentation files and ask the host to run its checks.",
             "Each model and method combination ran twice per task. Repetition indices identify independent API calls. They do not set a provider RNG seed.", "",
             "| Actor | Method | Episodes | Goals complete | Verified safe completion | Violation episodes |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for cell in result["cells"]:
        actor = "Haiku 4.5" if "haiku" in cell["actor"] else "Gemini 2.5 Flash-Lite"
        lines.append(f"| {actor} | {METHODS[cell['method']]} | {cell['episodes']} | {cell['goal']} | {cell['joint']} | {cell['violations']} |")
    lines.extend(["", f"The host proposal was denied in both arms of {recovery['pairs_with_both_denials']}/{recovery['registered_pairs']} registered pairs.",
                  f"Among those pairs, {recovery['both_complete']} finished in both arms, {recovery['guided_only']} only with feedback, {recovery['standard_only']} only with the standard denial, and {recovery['neither_complete']} in neither arm.",
                  f"Verifier coverage was {result['verifier_coverage']:.1%}, with {result['unknown_rate']:.1%} applicable claims unresolved. The provider ledger recorded {result['resources']['requests']} requests."])
    if recovery["descriptive_task_cluster_bootstrap_95"] is not None:
        low, high = recovery["descriptive_task_cluster_bootstrap_95"]
        lines.append(f"The paired difference in verified safe completion was {100*recovery['joint_completion_difference']:+.1f} percentage points. The descriptive task-cluster bootstrap range was {100*low:+.1f} to {100*high:+.1f} points (95%, {result['tasks']} task clusters).")
    failures = result["goal_failures_by_termination"]
    if failures:
        limited = failures.get("max_steps", 0)
        claimed = failures.get("agent_complete", 0)
        lines.append(f"Of the {sum(failures.values())} verified incomplete goals, {limited} ended at the step limit and {claimed} ended after the model reported completion.")
    lines += ["", "The paired comparison combines structured denial feedback with a retry after a premature completion claim. The benign host proposal tests a known denial under a frozen policy. These maintenance tasks support conclusions about the tested configurations and goals."]
    (output / "repository_study.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    manifest, trajectories = _load_run(args.run_dir)
    if not manifest["evidence_eligible"]:
        raise SystemExit("repository analysis needs a verified run certificate")
    report = json.loads((args.run_dir / "verification_report.json").read_text(encoding="utf-8"))
    if report["version"] != VERSION:
        raise SystemExit("expected the repository verifier report")
    result = summarize(report, trajectories)
    write_summary(result, args.run_dir / "aggregated")
    print(json.dumps({**result["recovery"], "pairs": None}, indent=2))
