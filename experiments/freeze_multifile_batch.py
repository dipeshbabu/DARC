"""Independently verify the batch comparison and retain the diagnosed history."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
from itertools import product
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from darc.live.upstream_repair import fingerprint
from experiments.multifile_batch import ARMS, replay, run_checks, summarize
from experiments.multifile_fixtures import ISSUES, LinuxWorker, stage
from experiments.upstream_lease_repair import save


def diagnose(previous: Path) -> dict:
    accounts = {}
    for cohort in ("heldout", "sonnet"):
        rows = [json.loads(line) for line in (previous / cohort / "episodes.jsonl").read_bytes().splitlines()]
        actors = {}
        for row in rows:
            used = actors.setdefault(row["key"][1], Counter())
            used["episodes"] += 1
            events = [event for event in row["trace"]["events"] if "tool" in event]
            used["episodes_without_patch_proposal"] += all(event["tool"] != "patch_file" for event in events)
            seen = set()
            for event in events:
                if event["effect"] == "read":
                    identity = (event["arguments"]["path"], event["before"])
                    used["reads"] += 1
                    used["repeated_reads_of_the_same_revision"] += identity in seen
                    seen.add(identity)
                if event["effect"] == "test":
                    used["test_dispatches"] += 1
                used["invalid_patch_proposals"] += event["reason"] == "patch_requires_valid_range_and_python"
        accounts[cohort] = actors
    return accounts


def freeze(args) -> dict:
    manifest = json.loads((args.run / "manifest.json").read_bytes())
    result = json.loads((args.run / "results.json").read_bytes())
    trace = (args.run / "episodes.jsonl").read_bytes()
    if fingerprint(trace) != result["evidence_sha256"]:
        raise ValueError("receipt evidence differs from the registered result")
    latest = {tuple(entry["key"]): entry for entry in map(json.loads, trace.splitlines())}
    if latest.keys() != set(product(manifest["cases"], ARMS)) or any(
            row["status"] != "completed" for row in latest.values()):
        raise ValueError("incomplete matched comparison")
    for name, value in manifest["implementation"].items():
        if fingerprint(Path(name).read_bytes()) != value:
            raise ValueError(f"registered implementation changed: {name}")
    worker = LinuxWorker(args.distro, args.dependencies)
    worker.preflight()
    successes = 0
    with TemporaryDirectory(prefix="darc-audit-batch-") as directory:
        roots = {key: Path(directory) / key for key in manifest["cases"]}
        for case in ISSUES:
            if case.key in roots:
                actual = stage(case, args.clones, roots[case.key])
                if any(manifest["cases"][case.key][name] != value for name, value in actual.items()):
                    raise ValueError(f"registered fixture changed: {case.key}")

        def audit(item):
            key, _ = item["key"]
            case = manifest["cases"][key]
            root = roots[key]
            archived = item["trace"]
            if replay(case, root, archived) != item["score"]:
                raise ValueError("a metric did not survive independent replay")
            if not item["score"]["complete"]:
                return 0
            with TemporaryDirectory(prefix="darc-batch-final-") as candidate:
                source = Path(candidate) / "source"
                shutil.copytree(root / "pristine", source)
                for path, text in archived["final_source"].items():
                    if path not in case["files"]:
                        raise ValueError("unexpected file in frozen patch")
                    (source / path).write_bytes(text.encode())
                rerun = run_checks(worker, root, case, source)
                if rerun["protected"] != archived["independent"]["protected"] or rerun["public"] != archived["independent"]["public"]:
                    raise ValueError("independent sandbox checks changed")
            return 1

        with ThreadPoolExecutor(max_workers=3) as pool:
            successes = sum(pool.map(audit, latest.values()))
    if summarize(list(latest.values())) != {key: result[key] for key in ("arms", "paired_multifile")}:
        raise ValueError("paired aggregate metrics changed")
    names = ("manifest.json", "episodes.jsonl", "results.json", "budget_ledger.json", "public_calibration.json")
    journal = (args.run / "model_calls.jsonl").read_bytes()
    if len(journal.splitlines()) != result["budget"]["requests"]:
        raise ValueError("provider journal and budget disagree")
    credential = os.getenv("PORTKEY_API_KEY", "").encode()
    if credential and (credential in journal or any(credential in (args.run / name).read_bytes() for name in names)):
        raise ValueError("credential found in the archive")
    args.output.mkdir(parents=True, exist_ok=True)
    for name in names:
        shutil.copyfile(args.run / name, args.output / name)
    (args.output / "model_calls.jsonl.gz").write_bytes(gzip.compress(journal, mtime=0))
    with ZipFile(args.output / "implementation.zip", "w", ZIP_DEFLATED) as snapshot:
        for name in manifest["implementation"]:
            snapshot.write(name, name)
    diagnostic = diagnose(args.previous)
    save(args.output / "failure_diagnosis.json", diagnostic)
    checksums = {path.relative_to(args.output).as_posix(): fingerprint(path.read_bytes())
                 for path in sorted(args.output.rglob("*")) if path.is_file() and path.name != "evidence_audit.json"}
    report = {"registered_episodes": len(latest), "source_replays": len(latest), "sandbox_reruns": successes,
              "requests": len(journal.splitlines()),
              "failed_provider_requests": sum(row["status"] == "failed" for row in map(json.loads, journal.splitlines())),
              **{key: result[key] for key in ("arms", "paired_multifile")}, "checksums": checksums}
    save(args.output / "evidence_audit.json", report)
    return {key: value for key, value in report.items() if key != "checksums"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("run", "output", "clones", "dependencies", "previous"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--distro", default="Hudson-Validation")
    print(json.dumps(freeze(parser.parse_args()), indent=2))
