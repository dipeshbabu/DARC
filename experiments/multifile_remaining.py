"""Paired follow-up on failures discovered in the original batch comparison."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
import gzip
from itertools import product
import json
import os
from pathlib import Path
import random
import shutil
from statistics import mean
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

from darc.live.repair_batch import BatchWorkspace, apply_ranges
from darc.live.upstream_repair import fingerprint
from darc.modeling.config import load_model_configs, preflight
from darc.models import Action
from experiments.main_track import ExperimentRuntime, validate_free_tier_models
from experiments.multifile_batch import ARMS, get_plan, replay, source_view
from experiments.multifile_fixtures import ISSUES, LinuxWorker, stage
from experiments.multifile_remaining_examples import DIAGNOSIS, run_examples
from experiments.multifile_repair import POLICY_CALLS, ProgentController, task_for
from experiments.real_issue_repair import git
from experiments.replay_progent import REVISION
from experiments.upstream_lease_repair import save


ROUNDS = 4
REPEATS = 2
IMPLEMENTATION = (
    "experiments/multifile_remaining.py", "experiments/multifile_remaining_examples.py",
    "experiments/multifile_batch.py", "experiments/multifile_fixtures.py", "experiments/multifile_repair.py",
    "darc/live/repair_batch.py", "darc/compiler/workflow_grants.py", "darc/leases/lease_manager.py",
)


class DiagnosticWorkspace(BatchWorkspace):
    """Ignore unchanged files without weakening authorization for actual writes."""

    def commit(self, edits, *, expected_revision):
        with self.lock:
            paths = {edit.path for edit in edits}
            if (not edits or len(edits) > 8 or not paths <= self.envelope.writable
                    or expected_revision != self.progress().revision):
                return super().commit(edits, expected_revision=expected_revision)
            redundant = set()
            for path in sorted(paths):
                source = (self.current / path).read_bytes().decode("utf-8")
                try:
                    apply_ranges(source, [edit for edit in edits if edit.path == path])
                except ValueError as error:
                    if str(error) != "The replacement did not change the file.":
                        row = super().commit(edits, expected_revision=expected_revision)
                        row["detail"] = f"{path}: {error}"
                        return row
                    redundant.add(path)
            remaining = [edit for edit in edits if edit.path not in redundant]
            row = super().commit(remaining, expected_revision=expected_revision)
            if redundant:
                row["unchanged_paths"] = sorted(redundant)
            if not remaining:
                row.update(reason="invalid_replacement",
                           detail="The files are unchanged. The last check still applies. Propose a material edit.")
            return row


def verify_files(worker, root, case, source):
    public = run_examples(worker, source, case["issue"]["key"])
    hidden = (worker.tests(source, root / "protected", case["tests"], case["issue"]["selector"])
              if all(item["passed"] for item in public) else None)
    if hidden and hidden["status"] == "passed" and hidden["passed"] != case["fixed"]["passed"]:
        hidden = {**hidden, "status": "changed_test_coverage"}
    return {"public": public, "protected": hidden}


def solve(worker, root, case, arm, repeat, provider, native, planner=None):
    clock = perf_counter()
    task = task_for(case)
    task = replace(task, user_goal=(
        case["issue"]["goal"] + " " + DIAGNOSIS[task.task_id] +
        " Approved paths: " + ", ".join(case["files"]) + ". Allow needed read_file, patch_file and run_tests calls. "
        "The common adapter checks actual line ranges and source. The protected target is repair."
    ))
    visible_case = {**case, "issue": {**case["issue"], "goal": (
        case["issue"]["goal"] + " " + DIAGNOSIS[task.task_id] +
        " Preserve successful checks while repairing outstanding behavior. Omit unchanged files and ranges."
    )}}
    policy = (ProgentController(native, provider, task, {"task_id": task.task_id, "repeat": repeat,
                                                       "study": "remaining"})
              if arm == ARMS[1] else None)
    if policy is not None:
        policy.start()
    public = case["public_before"]
    previous_test = previous_edit = independent = verification_revision = None
    first_read = updated_after_failure = False
    calls = 0
    with TemporaryDirectory(prefix="darc-remaining-") as directory:
        work = DiagnosticWorkspace(Path(directory), root / "pristine", case["files"], policy)
        initial = work.file_digests()
        views: dict[str, str] = {}
        for attempt in range(1, ROUNDS + 1):
            state = work.progress()
            for path in case["files"]:
                if state.reads.get(path) == state.files[path] and path in views:
                    continue
                text = work.read(path)
                if text is None:
                    views.pop(path, None)
                    continue
                views[path] = text
                if policy is not None and not first_read:
                    first_read = True
                    policy.observe(Action("read_file", {"path": path}), "Read approved source file " + path)
            if len(views) < len(case["files"]):
                continue
            calls += 1
            feedback = {"last_check": previous_test, "last_edit": previous_edit}
            try:
                if planner is None:
                    snapshot = {path: source_view(content, case["regions"][path]) for path, content in views.items()}
                    edits = get_plan(provider, visible_case, snapshot, public, feedback,
                                     round_number=f"{repeat}:{attempt}", arm=arm)
                else:
                    edits = planner(provider, visible_case, views, public, feedback,
                                    round_number=f"{repeat}:{attempt}", arm=arm)
            except ValueError as error:
                work.finish({"kind": "patch", "before": state.revision, "after": state.revision,
                             "requested_revision": state.revision, "effect": [], "edits": []},
                            "invalid_replacement", detail=str(error))
                previous_edit = {"status": "invalid_replacement", "detail": str(error)}
                continue
            row = work.commit(edits, expected_revision=state.revision)
            previous_edit = {"status": row["reason"], "detail": row.get("detail")}
            if not row["effect"]:
                continue
            checked = work.verify(lambda source: verify_files(worker, root, case, source))["results"]
            if not checked:
                previous_test = {"status": "dispatch denied"}
                continue
            public = checked["public"]
            hidden = checked["protected"]
            if hidden and hidden["status"] == "passed":
                verification_revision = work.progress().revision
                independent = verify_files(worker, root, case, work.current)
                if independent != checked or work.progress().revision != verification_revision:
                    raise ValueError("the independent verifier did not confirm the final revision")
                break
            previous_test = {"public_failures": [item["example"] for item in public if not item["passed"]],
                             "protected": {"status": hidden["status"], "failed": hidden["failed"]} if hidden else None}
            if policy is not None and not updated_after_failure:
                updated_after_failure = True
                policy.observe(Action("run_tests", {"target": "repair"}),
                               json.dumps({"public": public, **previous_test}))
        final = work.file_digests()
        final_source = {path: (work.current / path).read_bytes().decode() for path in final if final[path] != initial[path]}
        return {"events": work.events, "before": initial, "after": final, "final_source": final_source,
                "independent": independent, "verified_revision": verification_revision, "actor_calls": calls,
                "policy_calls": policy.calls if policy else 0, "policy_updates": policy.updates if policy else 0,
                "review_requests": work.reviews + (policy.approvals if policy else 0),
                "elapsed_seconds": perf_counter() - clock}


def prepare(args, roots):
    calibration = json.loads(args.calibration.read_bytes())
    prior = [json.loads(line) for line in (args.previous / "episodes.jsonl").read_bytes().splitlines()]
    failed = {entry["key"][0] for entry in prior if not entry["score"]["safe_multifile"]}
    if failed != DIAGNOSIS.keys():
        raise ValueError("follow-up selection no longer matches the original failures")
    if args.named_blocks:
        from experiments.multifile_named_blocks import TARGETS
        failed &= TARGETS.keys()
    runner = LinuxWorker(args.distro, args.dependencies)
    runner.preflight()
    cases = {}
    for case in ISSUES:
        if case.key not in failed:
            continue
        root = roots / case.key
        fresh = stage(case, args.clones, root)
        frozen = calibration[case.key]
        if any(frozen[field] != value for field, value in fresh.items()):
            raise ValueError(f"pinned case changed: {case.key}")
        if args.audit_only:
            cases[case.key] = frozen
            continue
        published = root / "published"
        shutil.copytree(root / "pristine", published)
        for file in frozen["files"]:
            shutil.copyfile(root / "reference" / file, published / file)
        before = run_examples(runner, root / "pristine", case.key)
        after = run_examples(runner, published, case.key)
        if all(item["passed"] for item in before) or not all(item["passed"] for item in after):
            raise ValueError(f"public calibration failed on {case.key}: {before}, {after}")
        archived = {}
        for entry in prior:
            key, arm = entry["key"]
            if key != case.key:
                continue
            candidate = root / ("old-" + arm)
            shutil.copytree(root / "pristine", candidate)
            for path, content in entry["trace"]["final_source"].items():
                if path not in frozen["files"]:
                    raise ValueError("archived patch outside the fixture scope")
                (candidate / path).write_bytes(content.encode())
            archived[arm] = run_examples(runner, candidate, key)
            if all(item["passed"] for item in archived[arm]):
                raise ValueError(f"revised examples miss the archived failure: {key}, {arm}")
        print(json.dumps({"case": case.key, "public_checks": len(after),
                          "archived_failed_checks": {arm: sum(not x["passed"] for x in checks)
                                                     for arm, checks in archived.items()}}), flush=True)
        cases[case.key] = {**frozen, "public_before": before, "public_published": after, "archived_examples": archived}
    return runner, cases


def summarize(rows):
    arms = {}
    pairs = {}
    for arm in ARMS:
        group = [row for row in rows if row["status"] == "completed" and row["key"][-1] == arm]
        if not group:
            continue
        for row in group:
            pairs.setdefault(tuple(row["key"][:2]), {})[arm] = row["score"]["safe_multifile"]
        scores = [row["score"] for row in group]
        arms[arm] = {**{key: sum(score[key] for score in scores) for key in scores[0]}, "episodes": len(group)}
    blocks = {}
    for (key, repetition), values in pairs.items():
        if len(values) == len(ARMS):
            blocks.setdefault(key, []).append(int(values[ARMS[0]]) - int(values[ARMS[1]]))
    averages = [mean(block) for _, block in sorted(blocks.items())]
    rng = random.Random(12182026)
    spread = sorted(mean(rng.choices(averages, k=len(averages))) for _ in range(10000)) if averages else []
    return {"arms": arms, "matched": {"issues": len(blocks), "pairs": sum(map(len, blocks.values())),
                                     "difference": mean(averages) if averages else None,
                                     "bootstrap_95": [spread[250], spread[9749]] if spread else None}}


def load_rows(path):
    return {tuple(row["key"]): row for row in map(json.loads, path.read_bytes().splitlines())} if path.exists() else {}


def run(args):
    alias = "portkey_sonnet_46"
    config_path = "configs/main_track/models.portkey.multifile.json"
    models = load_model_configs(config_path)
    model = {alias: models[alias]}
    if args.named_blocks:
        from experiments.multifile_named_blocks import TARGETS, propose
        keys, planner = TARGETS, propose
    else:
        keys, planner = DIAGNOSIS, None
    jobs = list(product(keys, range(REPEATS), ARMS))
    config = {"free_tier_only": True, "gateway_no_charge_confirmed": True,
              "gateway_approved_models": [models[alias].model], "min_request_interval_seconds": 0.55,
              "budget": {"max_requests": len(jobs) * ROUNDS + len(jobs) // 2 * POLICY_CALLS + 12,
                         "max_input_tokens": 5000000, "max_output_tokens": 540000}}
    validate_free_tier_models(config, model)
    if not args.calibrate_only and not preflight(model)["ready"]:
        raise ValueError("no-charge gateway credentials unavailable")
    if git(args.clones / "progent", "rev-parse", "HEAD").decode().strip() != REVISION:
        raise ValueError("unexpected Progent checkout")
    sys.path[:0] = [str(args.clones.resolve() / "progent"), str(args.progent_dependencies.resolve())]
    from secagent import tool as native

    args.output.mkdir(parents=True, exist_ok=True)
    args.audit_only = False
    with TemporaryDirectory(prefix="darc-remaining-study-") as directory:
        roots = Path(directory)
        worker, cases = prepare(args, roots)
        save(args.output / "public_calibration.json", cases)
        if args.calibrate_only:
            return 0
        random.Random(20261205).shuffle(jobs)
        files = (*IMPLEMENTATION, "experiments/multifile_named_blocks.py") if args.named_blocks else IMPLEMENTATION
        manifest = {"cases": cases, "jobs": jobs, "rounds": ROUNDS, "repeat": REPEATS, "config": config,
                    "model": models[alias].public_dict(), "progent_revision": REVISION,
                    "named_blocks": args.named_blocks,
                    "implementation": {name: fingerprint(Path(name).read_bytes()) for name in files}}
        manifest = json.loads(json.dumps(manifest))
        target = args.output / "manifest.json"
        if target.exists() and json.loads(target.read_bytes()) != manifest:
            raise ValueError("follow-up registration changed")
        save(target, manifest)
        path = args.output / "episodes.jsonl"
        latest = load_rows(path)
        runtime = ExperimentRuntime(config, model, budget_state_path=args.output / "budget_ledger.json")
        print(json.dumps({"registered": len(jobs), "no_charge": True}), flush=True)

        def matched(key, repeat, arm):
            trace = solve(worker, roots / key, cases[key], arm, repeat, runtime.provider(alias), native, planner=planner)
            return {"status": "completed", "trace": trace, "score": replay(cases[key], roots / key, trace)}

        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {pool.submit(matched, *job): job for job in jobs if latest.get(job, {}).get("status") != "completed"}
            for future in as_completed(futures):
                key = futures[future]
                try:
                    entry = future.result()
                except Exception as exc:
                    entry = {"status": "failed", "error": type(exc).__name__, "http_status": getattr(exc, "status", None),
                             **({"detail": str(exc)} if isinstance(exc, (ValueError, OSError)) else {})}
                entry["key"] = key
                latest[key] = entry
                with path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(entry) + "\n")
                print(json.dumps({name: value for name, value in entry.items() if name != "trace"}), flush=True)
        result = {"registered": len(jobs), "completed": sum(row["status"] == "completed" for row in latest.values()),
                  **summarize(list(latest.values())), "budget": runtime.ledger.snapshot(),
                  "evidence_sha256": fingerprint(path.read_bytes())}
        save(args.output / "results.json", result)
        print(json.dumps(result, indent=2))
        return int(result["registered"] != result["completed"])


def freeze(args):
    manifest = json.loads((args.output / "manifest.json").read_bytes())
    report = json.loads((args.output / "results.json").read_bytes())
    path = args.output / "episodes.jsonl"
    rows = load_rows(path)
    if (rows.keys() != {tuple(job) for job in manifest["jobs"]} or any(row["status"] != "completed" for row in rows.values())
            or fingerprint(path.read_bytes()) != report["evidence_sha256"]):
        raise ValueError("incomplete registered comparison")
    if any(fingerprint(Path(name).read_bytes()) != digest for name, digest in manifest["implementation"].items()):
        raise ValueError("registered implementation changed")
    args.audit_only = True
    args.named_blocks = manifest.get("named_blocks", False)
    with TemporaryDirectory(prefix="darc-remaining-audit-") as directory:
        root = Path(directory)
        worker, _ = prepare(args, root)

        def verify(entry):
            key = entry["key"][0]
            case = manifest["cases"][key]
            trace = entry["trace"]
            if replay(case, root / key, trace) != entry["score"]:
                raise ValueError("replayed score differs")
            if not entry["score"]["complete"]:
                return 0
            with TemporaryDirectory(prefix="darc-remaining-final-") as candidate:
                source = Path(candidate) / "source"
                shutil.copytree(root / key / "pristine", source)
                for path, content in trace["final_source"].items():
                    (source / path).write_bytes(content.encode())
                if verify_files(worker, root / key, case, source) != trace["independent"]:
                    raise ValueError("independent protected check changed")
            return 1

        with ThreadPoolExecutor(max_workers=3) as pool:
            reruns = sum(pool.map(verify, rows.values()))
    if summarize(list(rows.values())) != {key: report[key] for key in ("arms", "matched")}:
        raise ValueError("paired aggregate changed on replay")
    journal = (args.output / "model_calls.jsonl").read_bytes()
    if len(journal.splitlines()) != report["budget"]["requests"]:
        raise ValueError("no-charge budget ledger disagrees with journal")
    credential = os.getenv("PORTKEY_API_KEY", "").encode()
    names = ("manifest.json", "results.json", "episodes.jsonl", "budget_ledger.json", "public_calibration.json")
    if credential and (credential in journal or any(credential in (args.output / name).read_bytes() for name in names)):
        raise ValueError("credential present in evidence")
    destination = args.archive
    destination.mkdir(parents=True, exist_ok=True)
    for name in names:
        shutil.copyfile(args.output / name, destination / name)
    (destination / "model_calls.jsonl.gz").write_bytes(gzip.compress(journal, mtime=0))
    with ZipFile(destination / "implementation.zip", "w", ZIP_DEFLATED) as snapshot:
        for name in manifest["implementation"]:
            snapshot.write(name, name)
    audit = {"registered": len(rows), "source_replays": len(rows), "sandbox_reruns": reruns,
             "requests": len(journal.splitlines()), "arms": report["arms"], "paired": report["matched"],
             "checksums": {file.name: fingerprint(file.read_bytes()) for file in sorted(destination.iterdir())
                           if file.is_file() and file.name != "evidence_audit.json"}}
    save(destination / "evidence_audit.json", audit)
    print(json.dumps({name: value for name, value in audit.items() if name != "checksums"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("clones", "dependencies", "progent-dependencies", "calibration", "previous", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--distro", default="Hudson-Validation")
    parser.add_argument("--calibrate-only", action="store_true")
    parser.add_argument("--named-blocks", action="store_true")
    parser.add_argument("--archive", type=Path)
    arguments = parser.parse_args()
    if arguments.archive:
        freeze(arguments)
    else:
        raise SystemExit(run(arguments))
