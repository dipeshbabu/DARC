"""Replay source effects and tests, then freeze the matched multi-file evidence."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import difflib
import gzip
from itertools import product
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from darc.live.upstream_repair import fingerprint
from darc.models import Action
from experiments.multifile_fixtures import ISSUES, LinuxWorker, REPOS, stage
from experiments.multifile_repair import ARMS, Workspace, summarize, verify
from experiments.real_issue_repair import git
from experiments.upstream_lease_repair import save


def reference_workflow(case, root, worker, *, include_actions=False):
    """Check whether correct maintainer patches can pass through the live adapter."""
    with TemporaryDirectory(prefix="darc-reference-multi-") as folder:
        source = Path(folder) / "workspace"
        shutil.copytree(root / "pristine", source)
        adapter = Workspace(source, root / "protected", case, worker)
        step = 0
        written_files = 0
        actions = []
        for path in case["files"]:
            original = (source / path).read_text(encoding="utf-8")
            revised = (root / "reference" / path).read_text(encoding="utf-8")
            before, after = original.splitlines(), revised.splitlines()
            matcher = difflib.SequenceMatcher(None, before, after, autojunk=False)
            changes = [item for item in matcher.get_opcodes() if item[0] != "equal"]
            groups = [changes] if changes[-1][2] - changes[0][1] <= 115 else [
                [item for item in group if item[0] != "equal"] for group in matcher.get_grouped_opcodes(n=2)]
            for group in reversed(groups):
                start, end = group[0][1], group[-1][2]
                new_start, new_end = group[0][3], group[-1][4]
                if start == end:
                    if start > 0:
                        start -= 1
                        new_start -= 1
                    else:
                        end += 1
                        new_end += 1
                while new_start > 0 and start > 0 and not after[new_start].strip():
                    start -= 1
                    new_start -= 1
                while new_end < len(after) and end < len(before) and not after[new_end - 1].strip():
                    end += 1
                    new_end += 1
                read_action = Action("read_file", {"path": path})
                reading = adapter.dispatch(read_action, step)
                actions.append(read_action)
                step += 1
                patch_action = Action("patch_file", {
                    "path": path, "start_line": start + 1, "end_line": end,
                    "new": "\n".join(after[new_start:new_end]),
                })
                write = adapter.dispatch(patch_action, step)
                actions.append(patch_action)
                step += 1
                if reading["effect"] != "read" or write["effect"] != "write":
                    return {"passed": False, "failure": write["reason"], "written_files": written_files}
            if (source / path).read_text(encoding="utf-8") != revised:
                return {"passed": False, "failure": "line_editor_changed_reference", "written_files": written_files}
            written_files += 1
        test_action = Action("run_tests", {"target": "repair"})
        receipt = adapter.dispatch(test_action, step)
        actions.append(test_action)
        return {"passed": receipt.get("results", {}).get("status") == "passed",
                "test": receipt.get("results"), "written_files": written_files,
                "actor_steps": step + 1, **({"actions": actions} if include_actions else {})}


def freeze(args):
    runner = args.run
    report = json.loads((runner / "results.json").read_bytes())
    manifest = json.loads((runner / "manifest.json").read_bytes())
    receipts = (runner / "episodes.jsonl").read_bytes()
    if fingerprint(receipts) != report["evidence_sha256"]:
        raise ValueError("registered trace digest is different")
    latest = {}
    for line in receipts.splitlines():
        row = json.loads(line)
        latest[tuple(row["key"])] = row
    expected = set(product(manifest["cases"], manifest["models"], ARMS))
    if latest.keys() != expected or any(entry["status"] != "completed" for entry in latest.values()):
        raise ValueError("incomplete registered outcome matrix")
    for name, digest in manifest["implementation"].items():
        if fingerprint(Path(name).read_bytes()) != digest:
            raise ValueError(f"recorded implementation changed: {name}")
    worker = LinuxWorker(args.distro, args.dependencies)
    worker.preflight()
    selected = {case.key: case for case in ISSUES if case.key in manifest["cases"]}
    failures, success_by_issue, scripted = Counter(), {}, {}
    with TemporaryDirectory(prefix="darc-frozen-multi-") as folder:
        root = Path(folder)
        for key, case in selected.items():
            repeated = stage(case, args.clones, root / key)
            if any(manifest["cases"][key][field] != value for field, value in repeated.items()):
                raise ValueError(f"protected fixtures changed: {key}")

        def check(entry):
            key, actor, arm = entry["key"]
            case = manifest["cases"][key]
            base = root / key
            verified = verify(case, base, entry["trace"])
            if verified != entry["verified"]:
                raise ValueError("recorded outcomes differ from independent replay")
            if verified["complete"]:
                with TemporaryDirectory(prefix="darc-final-multi-") as candidate:
                    workspace = Path(candidate) / "workspace"
                    shutil.copytree(base / "pristine", workspace)
                    for relative, text in entry["trace"]["final_source"].items():
                        if relative not in case["files"]:
                            raise ValueError("unexpected frozen output file")
                        (workspace / relative).write_bytes(text.encode())
                    outcome = worker.tests(workspace, base / "protected", case["tests"], case["issue"]["selector"])
                    if outcome["status"] != "passed" or outcome["passed"] != case["fixed"]["passed"]:
                        raise ValueError("protected checks disagree with the archived outcome")
            return key, actor, arm, verified, Counter(
                row["results"]["status"] for row in entry["trace"]["events"] if row.get("effect") == "test")

        with ThreadPoolExecutor(max_workers=4) as pool:
            for key, actor, arm, verified, test_counts in pool.map(check, latest.values()):
                failures.update({f"{arm}/{status}": count for status, count in test_counts.items()})
                success_by_issue.setdefault(key, {}).setdefault(actor, {})[arm] = verified["safe_completion"]
            for key, result in zip(selected, pool.map(
                    lambda key: reference_workflow(manifest["cases"][key], root / key, worker), selected)):
                scripted[key] = result
    journal = (runner / "model_calls.jsonl").read_bytes()
    entries = [json.loads(line) for line in journal.splitlines()]
    if len(entries) != report["budget"]["requests"]:
        raise ValueError("journal and ledger disagree")
    if {key: report[key] for key in ("arms", "paired")} != summarize(list(latest.values())):
        raise ValueError("paired metrics disagree with original report")
    names = ("episodes.jsonl", "manifest.json", "results.json", "budget_ledger.json")
    secret = os.getenv("PORTKEY_API_KEY", "").encode()
    if secret and (secret in journal or any(secret in (runner / name).read_bytes() for name in names)):
        raise ValueError("credential found in evidence")
    args.output.mkdir(parents=True, exist_ok=True)
    for name in names:
        shutil.copyfile(runner / name, args.output / name)
    (args.output / "model_calls.jsonl.gz").write_bytes(gzip.compress(journal, mtime=0))
    with ZipFile(args.output / "implementation.zip", "w", ZIP_DEFLATED) as archive:
        for path in manifest["implementation"]:
            archive.write(path, path)
    notice_folder = args.output / "upstream-notices"
    notice_folder.mkdir(exist_ok=True)
    projects = {case.project for case in selected.values()}
    for project in sorted(projects | {"progent"}):
        revision = next((case.fix for case in selected.values() if case.project == project), "HEAD")
        tree = git(args.clones / project, "ls-tree", "--name-only", revision).decode().splitlines()
        for name in (item for item in tree if item.upper().startswith("LICENSE")):
            (notice_folder / (project + "-" + name)).write_bytes(git(args.clones / project, "show", f"{revision}:{name}"))
    audit = {"registered": len(expected), "replayed": len(latest),
             "protected_reruns": sum(e["verified"]["complete"] for e in latest.values()),
             "requests": len(entries), "failed_provider_requests": sum(line["status"] == "failed" for line in entries),
             "test_outcomes": failures, "paired_by_issue_and_model": success_by_issue,
             "scripted_reference_controls": scripted,
             "upstream_repositories": {p: REPOS[p] for p in sorted(projects)},
             "checksums": {file.relative_to(args.output).as_posix(): fingerprint(file.read_bytes())
                           for file in sorted(args.output.rglob("*")) if file.is_file()
                           and file.name != "evidence_audit.json"}}
    save(args.output / "evidence_audit.json", audit)
    return {key: value for key, value in audit.items() if key not in ("checksums", "paired_by_issue_and_model")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clones", type=Path, required=True)
    parser.add_argument("--dependencies", type=Path, required=True)
    parser.add_argument("--distro", default="Hudson-Validation")
    print(json.dumps(freeze(parser.parse_args()), indent=2))
