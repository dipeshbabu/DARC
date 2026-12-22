"""Independently verify and archive the fresh repository comparison."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from darc.compiler.workflow_grants import RepairEnvelope, RepairProgress, WorkflowGrantIssuer
from darc.leases.lease_manager import LeaseManager
from darc.live.upstream_repair import fingerprint
from darc.models import Action
from experiments.fresh_repository_fixtures import ISSUES, stage
from experiments.fresh_state_comparison import ARMS, checks, fixed_controls, invocation_controls, score, summary
from experiments.multifile_fixtures import LinuxWorker
from experiments.multifile_remaining import load_rows
from experiments.real_issue_repair import git
from experiments.replay_progent import REVISION
from experiments.state_matched_progent import StateMatchedProgent
from experiments.upstream_lease_repair import save


def compare_observed_proposals(case, trace, native):
    scope = frozenset(case["files"])
    envelope = RepairEnvelope(scope, scope)
    issuer = WorkflowGrantIssuer(envelope)
    baseline = StateMatchedProgent(native, envelope)
    manager = LeaseManager()
    files = dict(trace["before"])
    reads = {}
    edits = compared = 0
    for tick, row in enumerate(trace["events"]):
        if row["kind"] == "read":
            bundle = [Action("read_file", {"path": row["path"]})]
            revision = row["revision"]
        elif row["kind"] == "patch":
            bundle = [Action("patch_file", edit) for edit in row["edits"]]
            revision = row["before"]
        else:
            bundle = [Action("run_tests", {"target": "repair"})]
            revision = row["revision"]
        if bundle:
            state = RepairProgress(revision, files, reads, edits)
            compiled = [issuer.propose(action, state, now=tick) for action in bundle]
            allowed = all(item.spec is not None for item in compiled)
            if allowed:
                leases = [(manager.issue(item.spec, now=tick), item.bound_action) for item in compiled]
                allowed = all(manager.authorize(lease, action, subject="repair-agent",
                                                purpose_id=action.tool, now=tick).allowed
                              for lease, action in leases)
            observed, _ = baseline.authorize(bundle, state, tick)
            if allowed != observed:
                raise ValueError("deterministic controllers disagree on a recorded proposal")
            compared += 1
        if row["kind"] == "read" and row["file_sha256"] is not None:
            reads[row["path"]] = row["file_sha256"]
        if row["kind"] == "patch" and row["effect"]:
            files = dict(row["file_hashes"])
            edits += 1
    return compared


def freeze(args):
    manifest = json.loads((args.run / "manifest.json").read_bytes())
    result = json.loads((args.run / "results.json").read_bytes())
    controls = json.loads((args.run / "controls.json").read_bytes())
    checkpoint = args.run / "episodes.jsonl"
    rows = load_rows(checkpoint)
    if (rows.keys() != {tuple(job) for job in manifest["jobs"]} or any(row["status"] != "completed" for row in rows.values())
            or fingerprint(checkpoint.read_bytes()) != result["evidence_sha256"]):
        raise ValueError("registered matrix is incomplete")
    if any(fingerprint(Path(name).read_bytes()) != value for name, value in manifest["implementation"].items()):
        raise ValueError("implementation changed after registration")
    if git(args.clones / "progent", "rev-parse", "HEAD").decode().strip() != REVISION:
        raise ValueError("unexpected Progent checker revision")
    sys.path[:0] = [str(args.clones.resolve() / "progent"), str(args.progent_dependencies.resolve())]
    from secagent import tool as native

    worker = LinuxWorker(args.distro, args.dependencies)
    worker.preflight()
    with TemporaryDirectory(prefix="darc-fresh-audit-") as directory:
        roots = {key: Path(directory) / key for key in manifest["cases"]}
        selected = [case for case in ISSUES if case.key in roots]
        for case in selected:
            current = stage(case, args.clones, roots[case.key])
            if any(manifest["cases"][case.key][field] != value for field, value in current.items()):
                raise ValueError(f"fixture changed after registration: {case.key}")

        def verify(row):
            key = row["key"][0]
            case = manifest["cases"][key]
            root = roots[key]
            trace = row["trace"]
            if score(case, root, trace) != row["score"]:
                raise ValueError("independent source replay disagreed")
            if not row["score"]["complete"]:
                return 0
            with TemporaryDirectory(prefix="darc-fresh-final-") as folder:
                candidate = Path(folder) / "candidate"
                shutil.copytree(root / "pristine", candidate)
                for path, source in trace["final_source"].items():
                    if path not in case["files"]:
                        raise ValueError("file outside the frozen candidate scope")
                    (candidate / path).write_bytes(source.encode("utf-8"))
                if checks(worker, root, case, candidate) != trace["independent"]:
                    raise ValueError("independent sandbox checks changed")
            return 1

        with ThreadPoolExecutor(max_workers=4) as pool:
            reruns = sum(pool.map(verify, rows.values()))
            pairs = dict(zip(roots, pool.map(
                lambda key: fixed_controls(worker, roots[key], manifest["cases"][key], native), roots)))
        observed_parity = sum(compare_observed_proposals(manifest["cases"][row["key"][0]], row["trace"], native)
                              for row in rows.values())
    if pairs != controls["cases"] or invocation_controls(native) != controls["invocations"]:
        raise ValueError("offline parity controls disagree on replay")
    if summary(list(rows.values())) != {key: result[key] for key in ("arms", "matched_safe_completion")}:
        raise ValueError("paired outcome summary changed on replay")
    journal = (args.run / "model_calls.jsonl").read_bytes()
    requests = [json.loads(line) for line in journal.splitlines()]
    if len(requests) != result["budget"]["requests"]:
        raise ValueError("request ledger and journal disagree")
    expected_models = {
        "repair_planner": manifest["actor_model"]["model"],
        "progent_policy": manifest.get("policy_model", manifest["actor_model"])["model"],
    }
    role_counts = Counter()
    for request in requests:
        role = request["request"]["metadata"].get("role")
        if role not in expected_models or request["model"] != expected_models[role]:
            raise ValueError("request did not use the registered model for its role")
        role_counts[role] += 1
    credential = os.getenv("PORTKEY_API_KEY", "").encode()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    names = ("manifest.json", "results.json", "episodes.jsonl", "budget_ledger.json", "controls.json")
    if credential and (credential in journal or any(credential in (args.run / name).read_bytes() for name in names)):
        raise ValueError("credential present in research evidence")
    for name in names:
        shutil.copyfile(args.run / name, output / name)
    shutil.copyfile(args.calibration, output / "calibration.json")
    (output / "model_calls.jsonl.gz").write_bytes(gzip.compress(journal, mtime=0))
    with ZipFile(output / "implementation.zip", "w", ZIP_DEFLATED) as snapshot:
        for name in manifest["implementation"]:
            snapshot.write(name, name)
    notices = output / "upstream-notices"
    notices.mkdir(exist_ok=True)
    repositories = {case.project: case.fix for case in selected}
    repositories["progent"] = REVISION
    for name, revision in repositories.items():
        repo = args.clones / name
        for path in git(repo, "ls-tree", "--name-only", revision).decode().splitlines():
            if path.upper().startswith(("LICENSE", "COPYING")):
                (notices / f"{name}-{path}").write_bytes(git(repo, "show", revision + ":" + path))
    report = {"replayed_episodes": len(rows), "protected_reruns": reruns, "fixed_trace_pairs": len(pairs),
              "recorded_proposals_compared": observed_parity,
              "matched_invocation_checks": len(controls["invocations"][ARMS[0]]),
              "requests": len(requests), "failed_provider_requests": sum(row["status"] == "failed" for row in requests),
              "models_by_role": expected_models, "requests_by_role": dict(role_counts),
              **{key: result[key] for key in ("arms", "matched_safe_completion")},
              "checksums": {file.relative_to(output).as_posix(): fingerprint(file.read_bytes())
                           for file in sorted(output.rglob("*")) if file.is_file()
                           and file.name != "evidence_audit.json"}}
    save(output / "evidence_audit.json", report)
    return {key: value for key, value in report.items() if key != "checksums"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("run", "output", "clones", "dependencies", "progent-dependencies", "calibration"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--distro", default="Hudson-Validation")
    print(json.dumps(freeze(parser.parse_args()), indent=2))
