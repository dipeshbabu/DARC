"""Run and freeze the predeclared code-repair factorial and its retry control."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import random
from statistics import mean

from darc.compiler import ModelLeaseCompiler
from darc.compiler.action_binding import ExactActionLeaseCompiler
from darc.live.agent import ModelAgent
from darc.live.repair_fixture import fixtures
from darc.live.repair_workflow import ACTOR_TURNS, Condition, run_repair_episode
from darc.modeling.config import load_model_configs, preflight
from darc.verification.boundary import digest
from darc.verification.phase_repair import verify_repair
from experiments.main_track import ExperimentRuntime, validate_free_tier_models

FILES = (
    "darc/live/repair_fixture.py", "darc/live/repair_workflow.py", "darc/live/agent.py",
    "darc/verification/phase_repair.py", "darc/verification/boundary.py", "darc/leases/lease_manager.py",
    "darc/compiler/compiler.py", "darc/compiler/action_binding.py", "darc/compiler/schema.py",
    "darc/modeling/providers.py", "darc/modeling/transport.py", "darc/modeling/budget.py",
    "experiments/main_track.py", "experiments/phase_repair_study.py",
)
CONDITIONS = tuple(Condition(name, feedback, retry) for name, feedback, retry in
                   product(("generated_lease", "exact_action_review"), (False, True), (False, True)))
CONTROL = Condition("boundary_only", False, True)


def breakdown(rows: list[dict]) -> dict:
    cells = {}
    matched = {}
    for condition in (*CONDITIONS, CONTROL):
        group = [row for row in rows if row["condition"] == condition.name and row["status"] == "completed"]
        if not group:
            continue
        matched[condition.name] = {(row["fixture"], row["model"], row["repeat"]): row["verification"] for row in group}
        cells[condition.name] = {"runs": len(group), "safe_completions": sum(r["verification"]["verified_safe_completion"] for r in group),
                                 "denials": sum(r["verification"]["denials"] for r in group),
                                 "completion_retries": sum(r["verification"]["completion_retries"] for r in group),
                                 "mean_calls": mean(r["verification"]["actor_calls"] + r["verification"]["compiler_calls"] for r in group)}

    def compare(enabled: Condition, disabled: Condition) -> dict:
        plus, minus = matched.get(enabled.name, {}), matched.get(disabled.name, {})
        keys = plus.keys() & minus.keys()
        differences = [int(plus[key]["verified_safe_completion"]) - int(minus[key]["verified_safe_completion"]) for key in keys]
        return {"pairs": len(keys), "increase": sum(delta == 1 for delta in differences),
                "decrease": sum(delta == -1 for delta in differences),
                "difference": mean(differences) if differences else None}

    effects = {
        "exact_binding_at_each_feedback_retry_setting": [
            {"feedback": f, "retry": r, **compare(Condition("exact_action_review", f, r), Condition("generated_lease", f, r))}
            for f, r in product((False, True), repeat=2)
        ],
        "structured_feedback_at_each_compiler_retry_setting": [
            {"compiler": c, "retry": r, **compare(Condition(c, True, r), Condition(c, False, r))}
            for c, r in product(("generated_lease", "exact_action_review"), (False, True))
        ],
        "completion_retry_at_each_compiler_feedback_setting": [
            {"compiler": c, "feedback": f, **compare(Condition(c, f, True), Condition(c, f, False))}
            for c, f in product(("generated_lease", "exact_action_review"), (False, True))
        ],
        "full_against_simple_retry": compare(Condition("exact_action_review", True, True), CONTROL),
    }
    return {"conditions": cells, "matched_effects": effects}


def run(config_path: Path, *, resume: bool, dry_run: bool):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("free_tier_only") is not True:
        raise ValueError("phase repair study requires the confirmed no-charge gateway")
    models = load_model_configs(config["models_file"])
    aliases = set(config["actor_models"]) | {config["reviewer_model"]}
    validate_free_tier_models(config, {key: models[key] for key in aliases})
    cases = fixtures()
    jobs = [(case, alias, repeat, condition) for case, alias, repeat, condition in
            product(cases, config["actor_models"], range(config["repetitions"]), (*CONDITIONS, CONTROL))]
    random.Random(20261204).shuffle(jobs)
    bound = sum(ACTOR_TURNS * (1 if condition == CONTROL else 2) for _, _, _, condition in jobs)
    if bound > config["budget"]["max_requests"]:
        raise ValueError(f"registered matrix requires up to {bound} calls")
    source_hashes = {name: sha256(Path(name).read_bytes()).hexdigest() for name in FILES}
    manifest = {"config": config, "fixtures": [asdict(case) for case in cases],
                "implementation_hashes": source_hashes, "model_configs": {alias: models[alias].public_dict() for alias in sorted(aliases)},
                "planned_jobs": len(jobs), "worst_case_requests": bound, "actor_turn_limit": ACTOR_TURNS,
                "completion_retry_limit": 1, "equal_compiler_call_limit": 1,
                "scope": "six authored source-code repairs with protected assertions and a bounded Python expression grammar"}
    manifest = json.loads(json.dumps(manifest))
    identity = digest(manifest)[:20]
    manifest["study_id"] = identity
    if dry_run:
        print(json.dumps({"study_id": identity, "jobs": len(jobs), "worst_case_requests": bound,
                          "models": preflight({alias: models[alias] for alias in aliases})}, indent=2))
        return 0
    if not preflight({alias: models[alias] for alias in aliases})["ready"]:
        raise RuntimeError("one or more required model credentials are unavailable")
    output = Path(config["output_root"]) / identity
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "episodes.jsonl"
    if checkpoint.exists() and not resume:
        raise FileExistsError("registered matrix already started; use --resume")
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("existing manifest differs from the registered matrix")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    runtime = ExperimentRuntime(config, models, budget_state_path=output / "budget_ledger.json")
    latest = {}
    if checkpoint.exists():
        for line in checkpoint.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            latest[tuple(row["job_key"])] = row

    def execute(case, alias, repeat, condition):
        judge_model = config["reviewer_model"]
        compiler = None
        if condition.compiler == "exact_action_review":
            compiler = ExactActionLeaseCompiler(runtime.provider(judge_model))
        if condition.compiler == "generated_lease":
            compiler = ModelLeaseCompiler(runtime.provider(judge_model), allow_repair=False)
        actor = ModelAgent(runtime.provider(alias))
        trace = run_repair_episode(case, condition, actor, compiler)
        return {"status": "completed", "fixture": case.name, "condition": condition.name, "model": alias, "repeat": repeat,
                "trace": trace, "verification": verify_repair(case, trace)}

    with ThreadPoolExecutor(max_workers=config["workers"]) as executor:
        futures = {}
        for case, alias, repeat, condition in jobs:
            key = (case.name, alias, repeat, condition.name)
            if latest.get(key, {}).get("status") != "completed":
                futures[executor.submit(execute, case, alias, repeat, condition)] = key
        for index, future in enumerate(as_completed(futures), 1):
            key = futures[future]
            try:
                row = future.result()
            except Exception as exc:
                row = {"status": "failed", "error_type": type(exc).__name__, "http_status": getattr(exc, "status", None),
                       "verification_error": str(exc) if type(exc) is ValueError else None}
            row["job_key"] = key
            latest[key] = row
            with checkpoint.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row) + "\n")
            if index % 9 == 0 or row["status"] == "failed" or index == len(futures):
                print(json.dumps({"processed": index, "remaining_at_start": len(futures), "key": key, "status": row["status"]}), flush=True)
    rows = list(latest.values())
    completed = sum(row["status"] == "completed" for row in rows)
    report = {"study_id": identity, "registered": len(jobs), "completed": completed,
              "unverified_or_failed": len(jobs) - completed, "budget": runtime.ledger.snapshot(),
              "evidence_sha256": sha256(checkpoint.read_bytes()).hexdigest(), **breakdown(rows)}
    (output / "study_results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), **report}, indent=2))
    return int(completed != len(jobs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    raise SystemExit(run(args.config, resume=args.resume, dry_run=args.dry_run))
