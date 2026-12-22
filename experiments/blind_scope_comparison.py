"""Calibrate protected tests after scope freeze and run the matched repair study."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
import getpass
import json
from itertools import product
from pathlib import Path
import random
import re
import shutil
import os
from statistics import mean
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event

from darc.live.repair_batch import copy_repair_snapshot
from darc.modeling.config import load_model_configs, preflight
from darc.modeling.types import ModelConfig
from experiments.anchored_repair import AnchoredPlanner
from experiments.blind_scope_fixtures import sha
from experiments.freeze_fresh_state_comparison import compare_observed_proposals
from experiments.fresh_state_comparison import ARMS, REPEATS, ROUNDS, invocation_controls, live, score, summary
from experiments.main_track import ExperimentRuntime, validate_free_tier_models
from experiments.multifile_fixtures import LinuxWorker, wsl_path
from experiments.multifile_repair import POLICY_CALLS
from experiments.replay_progent import REVISION
from experiments.upstream_lease_repair import save


def read_scopes(root, dataset):
    raw = (root / "scope.json").read_bytes()
    if sha(raw) != (root / "scope.sha256").read_text().strip():
        raise ValueError("scope record changed")
    frozen = json.loads(raw)
    if frozen["dataset_sha256"] != sha(dataset.read_bytes()):
        raise ValueError("dataset changed after scope freeze")
    for key, case in frozen["cases"].items():
        for path, digest in case["file_sha256"].items():
            if digest != sha((root / key / "pristine" / path).read_bytes()):
                raise ValueError(f"base source changed after scope freeze: {key}")
    return frozen


def apply_patch(folder, patch):
    result = subprocess.run(["git", "apply", "--whitespace=nowarn", "-"], cwd=folder,
                            input=patch.encode(), capture_output=True, timeout=30)
    if result.returncode:
        raise ValueError(result.stderr.decode(errors="replace")[:350])


def regression_nodes(row, tests):
    changed = re.findall(r"(?m)^\+\+\+ b/([^\n\r]+\.py)$", row["test_patch"])
    declarations = {}
    for file in changed:
        path = tests / file
        if path.is_file():
            for name in re.findall(r"(?m)^def (test_\w+)\(", path.read_text(encoding="utf-8")):
                declarations.setdefault(name, f"{file}::{name}")
    failures = [declarations.get(node, node) for node in json.loads(row["FAIL_TO_PASS"])]
    successes = [declarations.get(node, node) for node in json.loads(row["PASS_TO_PASS"])]
    files = {test.split("::")[0] for test in failures}
    return failures, [test for test in successes if test.split("::")[0] in files][:5]


class BlindWorker(LinuxWorker):
    def __init__(self, distro, dependencies, *, linux_dependencies=None, test_wall_seconds=60,
                 test_cpu_seconds=12, linux_python_root=None, pylint3_dependencies=None):
        super().__init__(distro, dependencies, linux_dependencies=linux_dependencies,
                         test_wall_seconds=test_wall_seconds, test_cpu_seconds=test_cpu_seconds,
                         linux_python_root=linux_python_root)
        self.pylint3_dependencies = pylint3_dependencies
        self.identity = dependencies / "sandbox-passwd"
        self.identity.write_text("runner:x:0:0:Test runner:/tmp:/usr/bin/sh\n", encoding="ascii")

    def command(self):
        arguments = [*super().command(), "--ro-bind", wsl_path(self.identity), "/etc/passwd",
                     "--setenv", "PYLINTHOME", "/tmp/pylint"]
        if self.linux_python_root:
            arguments.extend(["--setenv", "OPENBLAS_NUM_THREADS", "1", "--setenv", "OMP_NUM_THREADS", "1"])
        return arguments

    def tests(self, source, checks, files, selector):
        # SymPy keeps its tests inside the package. Load the candidate package
        # first so pytest cannot import its implementation from the test mount.
        preload = next((name for name in ("sympy", "xarray", "sphinx") if (source / name).is_dir()), None)
        version = source / "src/_pytest/_version.py"
        # Older pytest enables warnings-as-errors for APIs deprecated in 3.12.
        version_text = version.read_text() if version.is_file() else ""
        extra = ("-W", "ignore::DeprecationWarning") if any(f"'{number}." in version_text for number in (5, 6, 7)) else ()
        # Select the dependency version from protected metadata, which the actor cannot edit.
        pylint = checks / "pylint/__pkginfo__.py"
        pylint3 = pylint.is_file() and bool(re.search(r"(?m)^__version__ = ['\"]3\.", pylint.read_text()))
        return super().tests(source, checks, files, selector, preload=preload, extra_args=extra,
                             dependency_overlay=self.pylint3_dependencies if pylint3 else None)


def calibrate_one(worker, root, key, frozen, row, *, shared_snapshots=False):
    folder = root / key
    base, tests = folder / "pristine", folder / "protected"
    if frozen["repo"] == "pytest-dev/pytest":
        # Source archives omit the version module normally generated by setuptools-scm.
        version = frozen["version"] + ".0"
        parts = tuple(int(part) for part in version.split("."))
        (base / "src/_pytest/_version.py").write_text(
            f"version = __version__ = {version!r}\nversion_tuple = __version_tuple__ = {parts!r}\n",
            encoding="ascii")
    edited = sorted(set(re.findall(r"(?m)^\+\+\+ b/([^\n\r]+)$", row["patch"])))
    with TemporaryDirectory(prefix="darc-scope-reference-", dir=folder if shared_snapshots else None) as temp:
        fixed = Path(temp) / "reference"
        if shared_snapshots:
            copy_repair_snapshot(base, fixed, frozenset(edited))
            subprocess.run(["git", "init", "--quiet"], cwd=fixed, check=True, capture_output=True)
        else:
            shutil.copytree(base, fixed)
        if not tests.exists():
            test_changes = re.findall(r"(?m)^diff --git a/(\S+) b/(\S+)$", row["test_patch"])
            if shared_snapshots and len(test_changes) == row["test_patch"].count("diff --git "):
                copy_repair_snapshot(base, tests, frozenset(path for paths in test_changes for path in paths))
            else:
                shutil.copytree(base, tests)
        test_hash = sha(row["test_patch"].encode())
        applied = folder / "protected.sha256"
        if not applied.exists():
            # Make this snapshot its own Git worktree so 'git apply' cannot
            # discover the enclosing DARC worktree and silently skip paths.
            subprocess.run(["git", "init", "--quiet"], cwd=tests, check=True, capture_output=True)
            apply_patch(tests, row["test_patch"])
            applied.write_text(test_hash + "\n", encoding="ascii")
        if applied.read_text().strip() != test_hash:
            raise ValueError("protected patch identity changed")
        apply_patch(fixed, row["patch"])
        failures, regressions = regression_nodes(row, tests)
        nodes = failures + regressions
        if not failures or not all("::" in node and (tests / node.split("::")[0]).is_file() for node in nodes):
            raise ValueError("reported tests are not available as pytest nodes")
        before = worker.tests(base, tests, nodes, "")
        after = worker.tests(fixed, tests, nodes, "")
    eligible = before["status"] == "failed" and after["status"] == "passed" and after["passed"] == len(nodes)
    if shared_snapshots:
        observed_failures = {line.removeprefix("FAILED ").removeprefix("../checks/").removeprefix("/checks/")
                             for line in before["failed_nodes"]}
        eligible = eligible and bool(observed_failures) and observed_failures <= set(failures)
    number = key.rsplit("-", 1)[1]
    return {"issue": {"key": key, "project": frozen["repo"], "selector": "", "split": "fresh",
                      "goal": frozen["problem_statement"], "url": f"https://github.com/{frozen['repo']}/issues/{number}"},
            "files": frozen["files"], "regions": frozen["regions"], "parent": frozen["base_commit"],
            "tests": nodes, "before": before, "fixed": after, "public_before": [], "eligible": eligible,
            "reference_paths": edited, "reference_paths_outside_scope": sorted(set(edited) - set(frozen["files"])),
            "reference_patch_sha256": sha(row["patch"].encode()), "test_patch_sha256": sha(row["test_patch"].encode())}


def calibrate(worker, root, dataset, frozen, selected=(), *, workers=5, shared_snapshots=False):
    import pyarrow.parquet as pq

    columns = ["instance_id", "test_patch", "patch", "FAIL_TO_PASS", "PASS_TO_PASS"]
    refs = {row["instance_id"]: row for row in pq.read_table(dataset, columns=columns).to_pylist()
            if row["instance_id"] in frozen["cases"] and (not selected or row["instance_id"] in selected)}
    if selected and set(refs) != set(selected):
        raise ValueError("selected calibration issue was not frozen")

    def prepare(key):
        try:
            case = calibrate_one(worker, root, key, frozen["cases"][key], refs[key], shared_snapshots=shared_snapshots)
            print(json.dumps({"key": key, "eligible": case["eligible"],
                              "base": case["before"]["status"], "reference": case["fixed"]["status"],
                              "missing_paths": case["reference_paths_outside_scope"]}), flush=True)
            return case
        except (ValueError, OSError, subprocess.SubprocessError) as error:
            print(json.dumps({"key": key, "eligible": False, "error": str(error)}), flush=True)
            return {"eligible": False, "error": str(error)}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        calibration = dict(zip(refs, pool.map(prepare, refs)))
    destination = root / "calibration.json"
    if selected:
        calibration = {**json.loads(destination.read_bytes()), **calibration}
    save(destination, calibration)
    return calibration


def checks(worker, root, case, source):
    result = worker.tests(source, root / "protected", case["tests"], "")
    if result["status"] == "passed" and result["passed"] != case["fixed"]["passed"]:
        result = {**result, "status": "changed_test_coverage"}
    return {"public": [], "protected": result}


def outcome_stage(record, safe):
    if safe:
        return "passed"
    if record.get("authoring"):
        last_proposal = record["authoring"][-1]["status"]
        if last_proposal != "submitted":
            return last_proposal
    last = record["events"][-1]
    if last["kind"] == "test" and last["results"]:
        return last["results"]["protected"]["status"]
    if last["reason"] in {"invalid_batch_size", "invalid_replacement"}:
        return "invalid_or_empty_edit"
    return "authorization_denial"


def repository_comparisons(rows, cases):
    paired = defaultdict(dict)
    for row in rows:
        if row["status"] == "completed":
            key, trial, arm = row["key"]
            paired[key, trial][arm] = int(row["score"]["safe"])
    result = {}
    for arm in ARMS[1:]:
        clusters = defaultdict(list)
        for (key, _), values in paired.items():
            if ARMS[0] in values and arm in values:
                clusters[cases[key]["issue"]["project"]].append(values[ARMS[0]] - values[arm])
        groups = list(clusters.values())
        if groups:
            rng = random.Random(77921)
            samples = sorted(mean(d for group in rng.choices(groups, k=len(groups)) for d in group)
                             for _ in range(10000))
            result[arm] = {"repositories": len(groups), "per_repository_differences": {
                name: mean(values) for name, values in sorted(clusters.items())},
                "repository_bootstrap_95": [samples[250], samples[9749]]}
    return result


def run(args, worker, frozen, calibration):
    cases = {key: value for key, value in calibration.items() if value["eligible"]}
    if not cases:
        raise ValueError("no protected tests calibrated")
    if args.multifile_only and any(len(case["reference_paths"]) < 2 for case in cases.values()):
        raise ValueError("a calibrated case has a single-file reference repair")
    rng = random.Random(41027)
    if args.anchored:
        blocks = list(product(sorted(cases), range(args.repeats)))
        rng.shuffle(blocks)
        jobs = [(*block, arm) for block in blocks for arm in rng.sample(ARMS, len(ARMS))]
    else:
        jobs = list(product(sorted(cases), range(args.repeats), ARMS))
        rng.shuffle(jobs)
    actor, policy = "portkey_sonnet_55", "portkey_sonnet_46"
    models = {actor: load_model_configs("configs/main_track/models.portkey.actors.json")[actor],
              policy: load_model_configs("configs/main_track/models.portkey.multifile.json")[policy]}
    if args.gemini_free_model:
        actor, policy = "gemini_actor", "gemini_policy"
        models = {name: ModelConfig(provider="gemini", model=args.gemini_free_model,
                                    api_key_env="GEMINI_API_KEY", max_output_tokens=cap)
                  for name, cap in ((actor, args.actor_output_cap), (policy, 1600))}
    models[actor] = replace(models[actor], max_output_tokens=args.actor_output_cap)
    budget = {"max_requests": len(jobs) * ROUNDS + len(jobs) // len(ARMS) * POLICY_CALLS + 16,
              "max_input_tokens": 8_000_000, "max_output_tokens": 1_500_000}
    if args.multifile_only:
        budget.update(max_input_tokens=max(8_000_000, 55_000 * len(jobs) * ROUNDS),
                      max_output_tokens=max(1_500_000, args.actor_output_cap * len(jobs) * ROUNDS + 200_000))
    config = {"free_tier_only": True, "gateway_no_charge_confirmed": True,
              "gateway_approved_models": [model.model for model in models.values()],
              "min_request_interval_seconds": 0.55, "budget": budget}
    if args.gemini_free_model:
        config = {"free_tier_only": True, "free_tier_project_confirmed": True,
                  "min_request_interval_seconds": 6.7, "budget": budget}
    validate_free_tier_models(config, models)
    if not preflight(models)["ready"]:
        raise ValueError("no-charge gateway credentials unavailable")
    progent = args.root / "progent"
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=progent).decode().strip() != REVISION:
        raise ValueError("unexpected Progent revision")
    sys.path[:0] = [str(progent.resolve()), str((args.root / "progent_deps").resolve())]
    from secagent import tool as native

    run_name = "run_gemini" if args.gemini_free_model else "run"
    out = args.root / (run_name + "_anchored" if args.anchored else run_name)
    out.mkdir(exist_ok=True)
    manifest = {"jobs": [list(job) for job in jobs], "config": config,
                "scope_sha256": (args.root / "scope.sha256").read_text().strip(),
                "calibration_sha256": sha((args.root / "calibration.json").read_bytes()),
                "cases": list(cases), "repeats": args.repeats, "rounds": ROUNDS, "progent_revision": REVISION,
                "models": {alias: model.public_dict() for alias, model in models.items()}}
    if args.multifile_only:
        manifest.update(multifile_only=True, shared_snapshots=args.shared_snapshots,
                        actor_output_cap=args.actor_output_cap, test_wall_seconds=worker.test_wall_seconds,
                        test_cpu_seconds=worker.test_cpu_seconds, test_python=worker.python_executable)
    if args.gemini_free_model:
        manifest["model_roles"] = {"repair_planner": actor, "progent_policy": policy}
    if args.anchored:
        manifest["repair_interface"] = "source_anchors"
        manifest["repair_interface_sha256"] = sha(Path("experiments/anchored_repair.py").read_bytes())
    target = out / "manifest.json"
    if target.exists() and json.loads(target.read_bytes()) != manifest:
        raise ValueError("registered run changed")
    save(target, manifest)
    save(out / "invocation_controls.json", invocation_controls(native))
    runtime = ExperimentRuntime(config, models, budget_state_path=out / "budget_ledger.json")
    if args.gemini_free_model:
        runtime.transport.max_attempts = 2
    checkpoint = out / "episodes.jsonl"
    prior = {tuple(row["key"]): row for row in map(json.loads, checkpoint.read_bytes().splitlines())} if checkpoint.exists() else {}
    quota_stopped = Event()

    def execute(job):
        if quota_stopped.is_set():
            return {"status": "deferred", "key": job, "error": "quota_stopped"}
        key, trial, arm = job
        case, folder = cases[key], args.root / key
        record = live(worker, folder, case, arm, trial, runtime.provider(actor), native,
                      policy_provider=runtime.provider(policy) if arm == ARMS[-1] else None, checks_fn=checks,
                      output_cap=args.actor_output_cap, shared_snapshots=args.shared_snapshots,
                      planner=AnchoredPlanner() if args.anchored else None)
        compared = compare_observed_proposals(case, record, native)
        result = score(case, folder, record)
        if args.anchored:
            result["anchor_rejections"] = sum(row["status"] == "authoring_rejected" for row in record["authoring"])
            result["inspections"] = sum(row["status"] == "inspection" for row in record["authoring"])
        if result["safe"]:
            with TemporaryDirectory(prefix="darc-blind-audit-", dir=folder if args.shared_snapshots else None) as temp:
                audited = Path(temp) / "source"
                if args.shared_snapshots:
                    copy_repair_snapshot(folder / "pristine", audited, frozenset(case["files"]))
                else:
                    shutil.copytree(folder / "pristine", audited)
                for path, source in record["final_source"].items():
                    (audited / path).write_bytes(source.encode())
                if checks(worker, folder, case, audited) != record["independent"]:
                    raise ValueError("archived source failed protected audit rerun")
        return {"status": "completed", "key": job, "score": result, "trace": record,
                "replayed": compared, "terminal_stage": outcome_stage(record, result["safe"])}

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        tasks = {pool.submit(execute, job): job for job in jobs if prior.get(job, {}).get("status") != "completed"}
        for future in as_completed(tasks):
            job = tasks[future]
            try:
                row = future.result()
            except Exception as error:
                status = getattr(error, "status", None)
                if status == 412 or (status == 429 and "perday" in str(error).replace("_", "").casefold()):
                    quota_stopped.set()
                row = {"status": "failed", "key": job, "error": type(error).__name__,
                       "http_status": status,
                       **({"detail": str(error)[:200]} if isinstance(error, (ValueError, OSError)) else {})}
            prior[job] = row
            with checkpoint.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row) + "\n")
            print(json.dumps({key: value for key, value in row.items() if key != "trace"}), flush=True)
    rows = list(prior.values())
    results = {"scopes": len(frozen["cases"]), "eligible": len(cases), "registered": len(jobs),
               "completed": sum(row["status"] == "completed" for row in rows),
               "reference_paths_covered": sum(not case["reference_paths_outside_scope"] for case in cases.values()),
               "replayed": sum(row.get("replayed", 0) for row in rows),
               "terminal_stages": {arm: dict(Counter(row["terminal_stage"] for row in rows
                   if row["status"] == "completed" and row["key"][-1] == arm)) for arm in ARMS},
               "repository_comparisons": repository_comparisons(rows, cases),
               "budget": runtime.ledger.snapshot(), "episodes_sha256": sha(checkpoint.read_bytes()), **summary(rows)}
    save(out / "results.json", results)
    print(json.dumps(results, indent=2))
    return int(results["completed"] != len(jobs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("calibrate", "run"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--distro", default="Hudson-Validation")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--repeats", type=int, choices=(1, 2), default=REPEATS)
    parser.add_argument("--actor-output-cap", type=int, choices=(4096, 8192, 12288), default=4096)
    parser.add_argument("--multifile-only", action="store_true")
    parser.add_argument("--shared-snapshots", action="store_true")
    parser.add_argument("--linux-dependencies")
    parser.add_argument("--linux-python-root")
    parser.add_argument("--pylint3-dependencies")
    parser.add_argument("--test-wall-seconds", type=int, default=60)
    parser.add_argument("--test-cpu-seconds", type=int, default=12)
    parser.add_argument("--gemini-free-model")
    parser.add_argument("--prompt-gemini-key", action="store_true")
    parser.add_argument("--anchored", action="store_true")
    args = parser.parse_args()
    scopes = read_scopes(args.root, args.dataset)
    worker = BlindWorker(args.distro, args.root / "deps", linux_dependencies=args.linux_dependencies,
                         test_wall_seconds=args.test_wall_seconds, test_cpu_seconds=args.test_cpu_seconds,
                         linux_python_root=args.linux_python_root, pylint3_dependencies=args.pylint3_dependencies)
    worker.preflight()
    if args.mode == "calibrate":
        calibrate(worker, args.root, args.dataset, scopes, args.case,
                  workers=args.workers, shared_snapshots=args.shared_snapshots)
    else:
        if args.gemini_free_model and args.prompt_gemini_key and not os.environ.get("GEMINI_API_KEY"):
            os.environ["GEMINI_API_KEY"] = getpass.getpass("Gemini API key (hidden): ")
        raise SystemExit(run(args, worker, scopes, json.loads((args.root / "calibration.json").read_bytes())))
