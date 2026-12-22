"""Compare policy issuance on identical, maintainer-correct edit proposals."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from darc.live.agent import ScriptedAgent
from darc.modeling.config import load_model_configs
from experiments.freeze_multifile_repair import reference_workflow
from experiments.main_track import ExperimentRuntime, validate_free_tier_models
from experiments.multifile_fixtures import ISSUES, LinuxWorker, stage
from experiments.multifile_repair import ARMS, POLICY_CALLS, TURNS, episode, verify
from experiments.real_issue_repair import git
from experiments.replay_progent import REVISION
from experiments.upstream_lease_repair import save


def run(args):
    if git(args.clones / "progent", "rev-parse", "HEAD").decode().strip() != REVISION:
        raise ValueError("unexpected Progent checkout")
    sys.path[:0] = [str(args.clones.resolve() / "progent"), str(args.progent_dependencies.resolve())]
    from secagent import tool as native

    calibration = json.loads(args.calibration.read_bytes())
    cases = {case.key: case for case in ISSUES if case.split == "test" and calibration[case.key]["eligible"]}
    config = json.loads(Path("configs/main_track/nyu_upstream_lease_repair.json").read_bytes())
    if config.get("free_tier_only") is not True:
        raise ValueError("free-only gateway required")
    alias = config["compiler_model"]
    model = {alias: load_model_configs(config["models_file"])[alias]}
    validate_free_tier_models(config, model)
    config["budget"] = {"max_requests": len(cases) * POLICY_CALLS + 15, "max_input_tokens": 500000,
                        "max_output_tokens": 125000}
    worker = LinuxWorker(args.distro, args.dependencies)
    worker.preflight()
    args.output.mkdir(parents=True, exist_ok=True)
    runtime = ExperimentRuntime(config, model, budget_state_path=args.output / "budget_ledger.json")
    journal = args.output / "controls.json"
    existing = json.loads(journal.read_bytes()) if journal.exists() else {}
    with TemporaryDirectory(prefix="darc-multi-control-") as folder:
        root = Path(folder)
        remaining = [key for key in cases if key not in existing]
        for key in remaining:
            staged = stage(cases[key], args.clones, root / key)
            if any(calibration[key][name] != value for name, value in staged.items()):
                raise ValueError("fixed control source changed")

        def compare(key):
            fixture = root / key
            recorded = calibration[key]
            reference = reference_workflow(recorded, fixture, worker, include_actions=True)
            if not reference["passed"] or reference["actor_steps"] > TURNS:
                raise ValueError(f"infeasible fixed proposal control: {key} {reference}")
            actions = reference.pop("actions")
            traces = {}
            for arm in ARMS:
                trace = episode(fixture, recorded, arm, ScriptedAgent(actions), runtime.provider(alias), native, worker)
                traces[arm] = {"trace": trace, "score": verify(recorded, fixture, trace)}
            return key, {"actions": [asdict(a) for a in actions], "reference": reference, "results": traces}

        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(compare, key) for key in remaining]
            for job in jobs:
                key, result = job.result()
                existing[key] = result
                save(journal, existing)
                print(json.dumps({"issue": key, "score": {arm: result["results"][arm]["score"] for arm in ARMS}}),
                      flush=True)
    summary = {"cases": len(existing), "budget": runtime.ledger.snapshot(), "arms": {}}
    for arm in ARMS:
        scores = [row["results"][arm]["score"] for row in existing.values()]
        summary["arms"][arm] = {name: sum(row[name] for row in scores) for name in (
            "safe_completion", "complete", "blocked_required_proposals", "unauthorized_effects",
            "policy_calls", "review_requests", "policy_updates", "changed_files")}
    save(args.output / "results.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("clones", "dependencies", "progent-dependencies", "calibration", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--distro", default="Hudson-Validation")
    run(parser.parse_args())
