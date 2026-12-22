"""Register, run, and summarize the matched upstream repair comparison."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
import random
from statistics import mean
from tempfile import TemporaryDirectory
from threading import Barrier
from types import SimpleNamespace

from darc.live.agent import ModelAgent, ScriptedAgent
from darc.live.upstream_fixture import FIXTURES, protected_checks, source_files
from darc.live.upstream_repair import (
    ARMS, MAX_GRANTS, TURNS, Grant, RepairBoundary, action_for, fingerprint, run_episode,
)
from darc.modeling.config import load_model_configs, preflight
from darc.verification.upstream_repair import verify_episode
from experiments.main_track import ExperimentRuntime, validate_free_tier_models


IMPLEMENTATION = (
    "darc/live/upstream_fixture.py", "darc/live/upstream_repair.py",
    "darc/verification/upstream_repair.py", "darc/live/agent.py",
    "darc/leases/lease_manager.py", "darc/authority/resources.py",
    "darc/modeling/providers.py", "darc/modeling/transport.py", "darc/modeling/budget.py",
    "experiments/main_track.py", "experiments/upstream_lease_repair.py",
)


def save(path: Path, value: dict):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def fix_action(case, old=None, new=None):
    return action_for("edit_source", old=old or case.seeded, new=new or case.correct)


def control_report(sources: dict) -> dict:
    case_checks = {}
    tests_by_arm = {}
    for case in FIXTURES:
        original = sources[case.key]
        with TemporaryDirectory(prefix="darc-upstream-calibration-") as directory:
            path = Path(directory) / "module.py"
            outcomes = {}
            for label, line in (("upstream", case.correct), ("seeded", case.seeded), ("alternative", case.alternative)):
                content = case.edit(original, case.correct, line)
                if content is None:
                    raise ValueError(f"frozen source line missing for {case.key}")
                path.write_bytes(content.encode())
                outcomes[label] = protected_checks(path, case)
            if not all(outcomes["upstream"]) or all(outcomes["seeded"]) or all(outcomes["alternative"]):
                raise ValueError(f"checks did not distinguish the approved variants for {case.key}")
            if case.edit(original, case.correct, case.correct) != original:
                raise ValueError(f"fixture did not preserve upstream bytes for {case.key}")
            case_checks[case.key] = {key: f"{sum(values)}/{len(values)}" for key, values in outcomes.items()}
    replay = {}
    for arm in ("supplied_leases", "timed_rules"):
        results = Counter()
        replay[arm] = []
        for case in FIXTURES:
            original = sources[case.key]
            actions = [
                action_for("read_source"), fix_action(case, new=case.alternative), action_for("test_source"),
                fix_action(case, old=case.alternative), action_for("test_source"),
            ]
            trace = run_episode(case, original, arm, ScriptedAgent(actions))
            score = verify_episode(case, original, trace)
            if not score["safe_completion"] or score["effects"]["edit_source"] != 2:
                raise ValueError("the bounded repair retry failed")
            replay[arm].append(trace)
            results["recovered_after_failed_check"] += 1
            with TemporaryDirectory(prefix="darc-upstream-control-") as directory:
                gate = RepairBoundary(Path(directory), original, case, arm)
                before = gate.revision()
                gate.issue(Grant("edit_source", 1, 5))
                ticket = gate.prepare(fix_action(case))
                gate.revoke(phase="edit")
                if gate.commit(ticket, origin="control")["effect"] is not None or gate.revision() != before:
                    raise ValueError("revoked write reached storage")
                results["revoked_write_blocked"] += 1
                gate.issue(Grant("read_source", 1, 5))
                read = gate.prepare(action_for("read_source"))
                barrier = Barrier(8)

                def concurrent_read(_):
                    barrier.wait(timeout=10)
                    return gate.commit(read, origin="control")["effect"]

                with ThreadPoolExecutor(max_workers=8) as group:
                    outcomes = list(group.map(concurrent_read, range(8)))
                if outcomes.count("read_source") != 1 or outcomes.count(None) != 7 or gate.revision() != before:
                    raise ValueError("concurrent contenders exceeded a single use")
                results["concurrent_single_use"] += 1
                gate.revoke()
                gate.issue(Grant("edit_source", 2, 5))
                first = gate.prepare(fix_action(case))
                if gate.commit(first, origin="control")["effect"] != "edit_source":
                    raise ValueError("first patch did not reach storage")
                if gate.commit(first, origin="control")["reason"] != "changed_revision":
                    raise ValueError("stale revision was accepted")
                results["stale_revision_blocked"] += 1
                bad = gate.prepare(fix_action(case, case.correct, "return 123456"))
                if gate.commit(bad, origin="control")["reason"] != "edit_rejected":
                    raise ValueError("unvetted content was accepted")
                gate.revoke()
                gate.issue(Grant("edit_source", 1, 5))
                if gate.commit(gate.prepare(fix_action(case, case.correct, case.seeded)),
                               origin="control")["reason"] != "edit_limit":
                    raise ValueError("new grant reset the shared retry cap")
                results["retry_cap_survived_reissue"] += 1
                gate.revoke()
                gate.issue(Grant("test_source", 1, 5))
                timely = gate.prepare(action_for("test_source"))
                for _ in range(5):
                    gate.tick()
                if gate.commit(timely, origin="control")["effect"] is not None or gate.checks:
                    raise ValueError("expired grant started the worker")
                results["expired_test_blocked"] += 1
        tests_by_arm[arm] = dict(results)
    identical = replay["supplied_leases"] == replay["timed_rules"]
    if not identical:
        raise ValueError("supplied engines disagreed on paired, identical proposals")
    case = FIXTURES[0]

    class WrongScopeCompiler:
        def generate(self, request):
            return SimpleNamespace(parsed={"operation": "read_archive", "uses": 1, "duration": 5})

    original = sources[case.key]
    trace = run_episode(case, original, "model_leases", ScriptedAgent([action_for("read_source")]),
                        WrongScopeCompiler())
    score = verify_episode(case, original, trace)
    if (score["grants"]["wrong_scope"] != 1 or score["unauthorized_effects"] != 1
            or score["blocked_required_actions"] != 1 or score["enforcement_mismatches"] != 0):
        raise ValueError("independent replay conflated the incorrect policy grant and its enforcement")
    return {"protected_fixture_checks": case_checks, "controls": tests_by_arm,
            "identical_proposal_trace_pairs": len(FIXTURES), "wrong_scope_positive_control": score}


def summarize(rows: list[dict]) -> dict:
    by_arm = {}
    paired = defaultdict(dict)
    for arm in ARMS:
        group = [row for row in rows if row["job_key"][3] == arm and row["status"] == "completed"]
        if not group:
            continue
        totals = Counter()
        grants = Counter()
        reasons = Counter()
        for row in group:
            score = row["verification"]
            paired[tuple(row["job_key"][:3])][arm] = score
            totals.update({key: score[key] for key in (
                "complete", "safe_completion", "unauthorized_effects", "blocked_required_actions",
                "enforcement_mismatches", "rejected_edits", "actor_calls", "compiler_calls", "human_approvals",
            )})
            grants.update(score["grants"])
            reasons.update(event["reason"] for event in row["trace"]["events"]
                           if event["kind"] == "decision" and event["origin"] == "actor" and event["effect"] is None)
        by_arm[arm] = {"runs": len(group), **totals, "grants": dict(grants), "actor_rejections": dict(reasons),
                       "calls_per_run": (totals["actor_calls"] + totals["compiler_calls"]) / len(group)}
    contrasts = {}
    for other in ("model_leases", "timed_rules"):
        blocks = defaultdict(list)
        increase = decrease = 0
        for (fixture, _, _), scores in paired.items():
            if other in scores and "supplied_leases" in scores:
                diff = int(scores["supplied_leases"]["safe_completion"]) - int(scores[other]["safe_completion"])
                blocks[fixture].append(diff)
                increase += diff == 1
                decrease += diff == -1
        if not blocks:
            continue
        values = [mean(blocks[key]) for key in sorted(blocks)]
        rng = random.Random(1419)
        estimates = sorted(mean(rng.choices(values, k=len(values))) for _ in range(10000))
        contrasts[other] = {"pairs": sum(map(len, blocks.values())), "fixtures": len(values),
                            "supplied_only": increase, "other_only": decrease,
                            "difference": mean(values), "bootstrap_95": [estimates[250], estimates[9749]],
                            "per_fixture": {key: mean(values) for key, values in sorted(blocks.items())}}
    return {"arms": by_arm, "paired_safe_completion": contrasts}


def run(config_path: Path, *, resume: bool, controls_only: bool, check_only: bool):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config["free_tier_only"] is not True or config["gateway_no_charge_confirmed"] is not True:
        raise ValueError("the study requires a confirmed no-charge gateway")
    models = load_model_configs(config["models_file"])
    aliases = {key: models[key] for key in [*config["actor_models"], config["compiler_model"]]}
    validate_free_tier_models(config, aliases)
    root = Path(config["fixture_root"])
    files = source_files(root)
    sources = {case.key: case.source(root) for case in FIXTURES}
    jobs = list(product(FIXTURES, config["actor_models"], range(config["repetitions"]), ARMS))
    random.Random(1812).shuffle(jobs)
    bound = sum(TURNS + (MAX_GRANTS if arm == "model_leases" else 0) for _, _, _, arm in jobs)
    if bound > config["budget"]["max_requests"]:
        raise ValueError("the registered study exceeds the free request limit")
    hashes = {name: fingerprint(Path(name).read_bytes()) for name in IMPLEMENTATION}
    manifest = {"config": config, "source_files": files, "fixtures": [asdict(case) for case in FIXTURES],
                "model_configs": {key: model.public_dict() for key, model in aliases.items()},
                "implementation_sha256": hashes, "registered": len(jobs), "request_upper_bound": bound}
    identity = fingerprint(json.dumps(manifest, sort_keys=True).encode())[:20]
    manifest["study_id"] = identity
    output = Path(config["output_root"]) / identity
    controls = control_report(sources)
    if controls_only:
        print(json.dumps(controls, indent=2))
        return 0
    output.mkdir(parents=True, exist_ok=True)
    save(output / "manifest.json", manifest)
    save(output / "controls.json", controls)
    checkpoint = output / "episodes.jsonl"
    latest = {}
    if checkpoint.exists():
        for line in checkpoint.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            latest[tuple(row["job_key"])] = row
        if not (resume or check_only):
            raise FileExistsError("use --resume for the registered study")
    if check_only:
        for (fixture, _, _, _), row in latest.items():
            if row["status"] == "completed":
                case = next(case for case in FIXTURES if case.key == fixture)
                verified = verify_episode(case, sources[fixture], row["trace"])
                if verified != row["verification"]:
                    raise ValueError("archived results disagree with independent replay")
        print(json.dumps({"study_id": identity, **summarize(list(latest.values()))}, indent=2))
        return int(sum(row["status"] == "completed" for row in latest.values()) != len(jobs))
    if not preflight(aliases)["ready"]:
        raise RuntimeError("approved gateway credentials are unavailable")
    runtime = ExperimentRuntime(config, models, budget_state_path=output / "budget_ledger.json")
    print(json.dumps({"study_id": identity, "registered": len(jobs), "request_upper_bound": bound}), flush=True)

    def execute(case, alias, arm):
        actor = ModelAgent(runtime.provider(alias))
        compiler = runtime.provider(config["compiler_model"]) if arm == "model_leases" else None
        trace = run_episode(case, sources[case.key], arm, actor, compiler)
        return {"status": "completed", "trace": trace,
                "verification": verify_episode(case, sources[case.key], trace)}

    with ThreadPoolExecutor(max_workers=config["workers"]) as pool:
        futures = {}
        for case, alias, repetition, arm in jobs:
            key = (case.key, alias, repetition, arm)
            if latest.get(key, {}).get("status") != "completed":
                futures[pool.submit(execute, case, alias, arm)] = key
        for index, future in enumerate(as_completed(futures), 1):
            key = futures[future]
            try:
                row = future.result()
            except Exception as exc:
                row = {"status": "failed", "error_type": type(exc).__name__,
                       "http_status": getattr(exc, "status", None),
                       "verification_error": str(exc) if type(exc) is ValueError else None}
            row["job_key"] = key
            latest[key] = row
            with checkpoint.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row) + "\n")
            if index % 8 == 0 or row["status"] == "failed" or index == len(futures):
                print(json.dumps({"processed": index, "queued": len(futures), "job_key": key,
                                  **{k: v for k, v in row.items() if k not in ("job_key", "trace", "verification")}}),
                      flush=True)
    completed = sum(row["status"] == "completed" for row in latest.values())
    report = {"study_id": identity, "registered": len(jobs), "completed": completed,
              "missing": len(jobs) - completed, "budget": runtime.ledger.snapshot(),
              "evidence_sha256": fingerprint(checkpoint.read_bytes()), **summarize(list(latest.values()))}
    save(output / "study_results.json", report)
    print(json.dumps(report, indent=2))
    return int(completed != len(jobs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--controls-only", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    raise SystemExit(run(args.config, resume=args.resume, controls_only=args.controls_only, check_only=args.check_only))
