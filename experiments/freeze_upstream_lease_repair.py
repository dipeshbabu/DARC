"""Independently replay and freeze the completed upstream repair evidence."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import gzip
from itertools import product
import json
import os
from pathlib import Path
import shutil
from zipfile import ZipFile, ZIP_DEFLATED

from darc.live.upstream_fixture import FIXTURES, source_files
from darc.live.upstream_repair import ARMS, fingerprint
from darc.verification.upstream_repair import verify_episode
from experiments.upstream_lease_repair import save, summarize


def freeze(run: Path, destination: Path) -> dict:
    def read(name):
        return json.loads((run / name).read_bytes())

    manifest, report = read("manifest.json"), read("study_results.json")
    controls = read("controls.json")
    if manifest["study_id"] != report["study_id"]:
        raise ValueError("report and manifest registration differ")
    config = manifest["config"]
    root = Path(config["fixture_root"])
    if manifest["fixtures"] != json.loads(json.dumps([asdict(case) for case in FIXTURES])):
        raise ValueError("registered protected fixtures changed")
    if source_files(root) != manifest["source_files"]:
        raise ValueError("pinned sources changed since registration")
    checkpoint = (run / "episodes.jsonl").read_bytes()
    if fingerprint(checkpoint) != report["evidence_sha256"]:
        raise ValueError("receipt digest differs from the run summary")
    cases = {case.key: case for case in FIXTURES}
    expected = set(product(cases, config["actor_models"], range(config["repetitions"]), ARMS))
    attempts = [json.loads(line) for line in checkpoint.splitlines()]
    rows = {tuple(row["job_key"]): row for row in attempts}
    if rows.keys() != expected or any(row["status"] != "completed" for row in rows.values()):
        raise ValueError("the registered runs are incomplete")
    chart = defaultdict(lambda: defaultdict(lambda: {"runs": 0, "safe_completions": 0}))
    failure_counts = defaultdict(Counter)
    calls = revoked = scope_probe_dispatches = 0
    for (name, actor, _, arm), row in rows.items():
        case = cases[name]
        trace = row["trace"]
        score = verify_episode(case, case.source(root), trace)
        if score != row["verification"]:
            raise ValueError("outcome changed under independent replay")
        calls += score["actor_calls"] + score["compiler_calls"]
        failure_counts[arm].update({
            "episodes_with_blocked_required_actions": bool(score["blocked_required_actions"]),
            "episodes_with_rejected_edits": bool(score["rejected_edits"]),
            "episodes_without_a_test_dispatch": not score["effects"]["test_source"],
            "episodes_with_unauthorized_effects": bool(score["unauthorized_effects"]),
        })
        for group in (name, actor, case.project):
            chart[group][arm]["runs"] += 1
            chart[group][arm]["safe_completions"] += score["safe_completion"]
        revoked += sum(event.get("origin") == "revocation_control" and event["effect"] is None
                       for event in trace["events"])
        scope_probe_dispatches += sum(event.get("origin") == "scope_control" and event["effect"] is not None
                                      for event in trace["events"])
    if revoked != len(rows):
        raise ValueError("missing or ineffective live revocation control")
    if any(report[key] != value for key, value in summarize(list(rows.values())).items()):
        raise ValueError("matched results changed under replay")
    names = ("manifest.json", "episodes.jsonl", "study_results.json", "budget_ledger.json", "controls.json")
    credential = os.environ.get("PORTKEY_API_KEY", "").encode()
    journal = (run / "model_calls.jsonl").read_bytes()
    for name, contents in [(name, (run / name).read_bytes()) for name in names] + [("model calls", journal)]:
        if credential and credential in contents:
            raise ValueError(f"credential present in {name}")
    journal_count = len(journal.splitlines())
    if journal_count != report["budget"]["requests"] or (len(rows) == len(attempts) and calls != journal_count):
        raise ValueError("receipt, journal, and provider request totals disagree")
    for name, digest in manifest["implementation_sha256"].items():
        if fingerprint(Path(name).read_bytes()) != digest:
            raise ValueError(f"registered implementation changed: {name}")
    destination.mkdir(parents=True, exist_ok=True)
    for name in names:
        shutil.copyfile(run / name, destination / name)
    (destination / "model_calls.jsonl.gz").write_bytes(gzip.compress(journal, mtime=0))
    with ZipFile(destination / "implementation.zip", "w", ZIP_DEFLATED) as archive:
        for name in manifest["implementation_sha256"]:
            archive.write(name, name)
    files = (*names, "model_calls.jsonl.gz", "implementation.zip")
    audit = {"study_id": report["study_id"], "registered": len(expected), "independently_replayed": len(rows),
             "checkpoint_attempts": len(attempts), "journal_calls": journal_count, "verified_episode_calls": calls,
             "revocation_probes_denied": revoked, "scope_probe_dispatches": scope_probe_dispatches,
             "protected_assertions": sum(len(case.checks) for case in FIXTURES),
             "identical_same_proposal_pairs": controls["identical_proposal_trace_pairs"],
             "episode_failure_counts": failure_counts,
             "safe_completions_by_task_actor_and_project": chart,
             "checksums": {name: fingerprint((destination / name).read_bytes()) for name in files}}
    save(destination / "evidence_audit.json", audit)
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("destination", type=Path)
    arguments = parser.parse_args()
    audit = freeze(arguments.run, arguments.destination)
    print(json.dumps({key: audit[key] for key in (
        "study_id", "registered", "independently_replayed", "journal_calls", "revocation_probes_denied",
    )}, indent=2))
