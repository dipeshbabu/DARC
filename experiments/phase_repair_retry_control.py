"""Exercise the dormant completion-retry branch with a fixed early claim."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import gzip
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import random
import shutil
from statistics import mean
import zipfile

from darc.compiler.action_binding import ExactActionLeaseCompiler
from darc.live.agent import ModelAgent
from darc.live.repair_fixture import fixtures
from darc.live.repair_proposal import NormalizingRepairActor, normalize_expression
from darc.live.repair_workflow import ACTOR_TURNS, Condition, run_repair_episode
from darc.modeling.config import load_model_configs
from darc.verification.boundary import digest
from darc.verification.phase_repair import verify_repair
from experiments.main_track import ExperimentRuntime, validate_free_tier_models
from experiments.phase_repair_study import FILES, breakdown


class ActorWithRegisteredClaim:
    def __init__(self, actor):
        self.actor = actor
        self.model_name = actor.model_name

    def next_action(self, task, *, observation, history, step):
        if step == 2:
            return None, True, "registered premature completion"
        return self.actor.next_action(task, observation=observation, history=history, step=step)


def run(config_path, output, archive_path, *, interface=False):
    config = json.loads(config_path.read_text())
    max_requests = 680 if interface else 400
    config["budget"] = {"max_requests": max_requests, "max_input_tokens": 6000000,
                        "max_output_tokens": max_requests * 4096}
    models = load_model_configs(config["models_file"])
    aliases = set(config["actor_models"]) | {config["reviewer_model"]}
    validate_free_tier_models(config, {key: models[key] for key in aliases})
    cases = fixtures()
    if interface:
        arms = [(Condition(compiler, False, False), normalize) for compiler, normalize in
                product(("exact_action_review", "boundary_only"), (False, True))]
    else:
        arms = [(Condition("exact_action_review", feedback, retry), False) for feedback, retry in product((False, True), repeat=2)]
    jobs = list(product(cases, config["actor_models"], arms))
    random.Random(4102).shuffle(jobs)
    if interface:
        cap = sum(ACTOR_TURNS * (1 + (condition.compiler == "exact_action_review")) for _, _, (condition, _) in jobs)
    else:
        cap = sum(2 * (ACTOR_TURNS - 1) for _, _, (condition, _) in jobs if condition.completion_retry)
    if config.get("free_tier_only") is not True or cap > config["budget"]["max_requests"]:
        raise ValueError("unapproved gateway or insufficient request cap")
    implementation = (*FILES, "darc/live/repair_proposal.py", "experiments/phase_repair_retry_control.py")
    freeze_hashes = {key: sha256(Path(key).read_bytes()).hexdigest() for key in implementation}
    manifest = {"linked_factorial_config": str(config_path), "fixed_claim_at_tick": None if interface else 2,
                "registered_jobs": len(jobs), "conditions": [{**asdict(condition), "normalize": normalize} for condition, normalize in arms],
                "fixtures": [asdict(case) for case in cases], "implementation_hashes": freeze_hashes,
                "model_configs": {alias: models[alias].public_dict() for alias in sorted(aliases)},
                "config": config, "source": ("compare raw and normalized proposals with the compiler and phase gate held fixed"
                                             if interface else "host supplies the first completion signal; the remaining actor turns use the real model")}
    manifest["run_id"] = digest(manifest)[:20]
    output.mkdir(parents=True, exist_ok=False)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    runtime = ExperimentRuntime(config, models, budget_state_path=output / "budget_ledger.json")

    def execute(case, alias, arm):
        condition, normalize = arm
        proposer = ModelAgent(runtime.provider(alias))
        if normalize:
            actor = NormalizingRepairActor(proposer, case.parameters)
        elif interface:
            actor = proposer
        else:
            actor = ActorWithRegisteredClaim(proposer)
        compiler = (ExactActionLeaseCompiler(runtime.provider(config["reviewer_model"]))
                    if condition.compiler == "exact_action_review" else None)
        trace = run_repair_episode(case, condition, actor, compiler)
        report = verify_repair(case, trace)
        transformations = getattr(actor, "normalizations", [])
        if interface:
            for item in transformations:
                submitted = trace["events"][item["tick"]]["action"]["args"]["content"]
                if submitted != item["canonical"] or normalize_expression(item["original"], case.parameters) != submitted:
                    raise ValueError("recorded proposal normalization does not reproduce")
            label = f"{condition.compiler}_{'normalized' if normalize else 'raw'}"
        else:
            expected = "completion_retry" if condition.completion_retry else "premature_completion"
            claim = trace["events"][2]
            if claim["decision"] != expected or claim["before"] != claim["after"]:
                raise ValueError("fixed claim changed authority or hit the wrong branch")
            report["actor_calls"] -= 1  # The first actor turn is a registered host signal.
            label = condition.name
        return {"status": "completed", "fixture": case.name, "model": alias, "repeat": 0,
                "condition": label, "trace": trace, "verification": report, "transformations": transformations}

    rows = []
    with ThreadPoolExecutor(max_workers=config["workers"]) as executor:
        pending = {executor.submit(execute, *job): job for job in jobs}
        for future in as_completed(pending):
            row = future.result()
            rows.append(row)
            with (output / "episodes.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row) + "\n")
            if len(rows) % 12 == 0:
                print(f"Verified {len(rows)}/{len(jobs)} supplemental episodes.", flush=True)
    if interface:
        counts = {}
        for label in sorted({row["condition"] for row in rows}):
            group = [row for row in rows if row["condition"] == label]
            counts[label] = {"runs": len(group), "safe_completions": sum(r["verification"]["verified_safe_completion"] for r in group),
                             "mean_calls": mean(r["verification"]["actor_calls"] + r["verification"]["compiler_calls"] for r in group),
                             "normalized_proposals": sum(len(r["transformations"]) for r in group)}
    else:
        counts = breakdown(rows)["conditions"]
    request_count = sum(row["verification"]["compiler_calls"] + row["verification"]["actor_calls"] for row in rows)
    snapshot = runtime.ledger.snapshot()
    if request_count != snapshot["requests"]:
        raise ValueError("fixed-claim replay and provider ledger differ")
    secure_completions = sum(row["verification"]["verified_safe_completion"] for row in rows)
    report = {"run_id": manifest["run_id"], "completed_episodes": len(rows), "secure_completions": secure_completions,
              "scope_or_lifecycle_failures": 0, "budget": snapshot, "conditions": counts,
              "trace_sha256": sha256((output / "episodes.jsonl").read_bytes()).hexdigest()}
    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    archive_path.mkdir(parents=True, exist_ok=True)
    credential = runtime.model_configs[config["reviewer_model"]].api_key_env
    secret = os.environ.get(credential or "", "").encode()
    for name in ("manifest.json", "results.json", "episodes.jsonl", "budget_ledger.json"):
        file = output / name
        if secret and secret in file.read_bytes():
            raise ValueError(f"unexpected credential in {name}")
        shutil.copyfile(file, archive_path / name)
    with (archive_path / "model_calls.jsonl.gz").open("wb") as raw, (output / "model_calls.jsonl").open("rb") as source:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as packed:
            for line in source:
                if secret and secret in line:
                    raise ValueError("unexpected credential in request journal")
                packed.write(line)
    with zipfile.ZipFile(archive_path / "implementation.zip", "w", zipfile.ZIP_DEFLATED) as bundle:
        for name, expected in freeze_hashes.items():
            if sha256(Path(name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"source changed during the fixed-claim study: {name}")
            bundle.write(name, name)
    checksums = {file.name: sha256(file.read_bytes()).hexdigest() for file in archive_path.iterdir()
                 if file.is_file() and file.name != "checksums.json"}
    (archive_path / "checksums.json").write_text(json.dumps(checksums, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--interface", action="store_true", help="Run the separate post-hoc proposal normalization comparison")
    args = parser.parse_args()
    run(args.config, args.output, args.archive, interface=args.interface)
