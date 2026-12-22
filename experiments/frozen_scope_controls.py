"""Compare the state-matched controllers on the same maintainers' edits."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from darc.live.repair_batch import copy_repair_snapshot
from experiments.blind_scope_comparison import BlindWorker, apply_patch, checks, read_scopes
from experiments.blind_scope_fixtures import sha
from experiments.fresh_state_comparison import DETERMINISTIC, golden_edits
from experiments.replay_progent import REVISION
from experiments.state_matched_progent import MatchedWorkspace
from experiments.upstream_lease_repair import save


def verify_case(worker, folder, case, patch, native):
    writable = frozenset(case["reference_paths"])
    report = {}
    with TemporaryDirectory(prefix="fixed-reference-", dir=folder) as root:
        reference = Path(root) / "fixed"
        copy_repair_snapshot(folder / "pristine", reference, writable)
        subprocess.run(["git", "init", "--quiet"], cwd=reference, check=True, capture_output=True)
        apply_patch(reference, patch)
        proposed = golden_edits(folder, sorted(writable), reference=reference)
        for index, arm in enumerate(DETERMINISTIC):
            versions = Path(root) / arm
            workspace = MatchedWorkspace(versions, folder / "pristine", case["files"],
                                         native=native if index else None, share_inputs=True)
            original = workspace.progress().revision
            for path in case["files"]:
                if workspace.read(path) is None:
                    raise ValueError("a scoped read was denied in a scripted control")
            committed = workspace.commit(proposed, expected_revision=original)
            if case["reference_paths_outside_scope"]:
                if committed["reason"] != "scope_approval_required" or committed["effect"]:
                    raise ValueError("out-of-scope reference batch was not denied atomically")
            elif committed["effect"] and len(committed["effect"]) != len(writable):
                raise ValueError("reference batch was published only in part")
            outcome = workspace.verify(lambda source: checks(worker, folder, case, source))
            report[arm] = {"batch": committed["reason"], "effect_count": len(committed["effect"]),
                           "revision": workspace.progress().revision, "test": outcome["reason"],
                           "result": outcome["results"]}
    if report[DETERMINISTIC[0]] != report[DETERMINISTIC[1]]:
        raise ValueError("the controllers disagree on a scripted reference edit")
    return report


def test_single_file_subsets(worker, folder, case, patch):
    """Test each reference file in isolation, outside the live episode."""
    writable = frozenset(case["reference_paths"])
    outcomes = {}
    with TemporaryDirectory(prefix="reference-subsets-", dir=folder) as root:
        reference = Path(root) / "reference"
        copy_repair_snapshot(folder / "pristine", reference, writable)
        subprocess.run(["git", "init", "--quiet"], cwd=reference, check=True, capture_output=True)
        apply_patch(reference, patch)
        for index, path in enumerate(sorted(writable)):
            revision = Path(root) / f"subset-{index}"
            copy_repair_snapshot(folder / "pristine", revision, frozenset({path}))
            (revision / path).write_bytes((reference / path).read_bytes())
            outcomes[path] = checks(worker, folder, case, revision)["protected"]
    return outcomes


def run(args):
    import pyarrow.parquet as pq

    scope = read_scopes(args.root, args.dataset)
    calibration = json.loads((args.root / "calibration.json").read_bytes())
    cases = {key: case for key, case in calibration.items() if case["eligible"]}
    patches = {row["instance_id"]: row["patch"] for row in
               pq.read_table(args.dataset, columns=["instance_id", "patch"]).to_pylist()
               if row["instance_id"] in cases}
    native = None
    if not args.single_file_subsets:
        progent = args.root / "progent"
        assert subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=progent).decode().strip() == REVISION
        sys.path[:0] = [str(progent.resolve()), str((args.root / "progent_deps").resolve())]
        from secagent import tool as native

    worker = BlindWorker(args.distro, args.root / "deps", linux_dependencies=args.linux_dependencies,
                         linux_python_root=args.linux_python_root, pylint3_dependencies=args.pylint3_dependencies,
                         test_wall_seconds=130, test_cpu_seconds=32)
    worker.preflight()

    def evaluate(key):
        case = cases[key]
        assert case["files"] == scope["cases"][key]["files"]
        if sha(patches[key].encode()) != case["reference_patch_sha256"]:
            raise ValueError("reference patch changed")
        if args.single_file_subsets:
            subsets = test_single_file_subsets(worker, args.root / key, case, patches[key])
            print(key, {path: result["status"] for path, result in subsets.items()}, flush=True)
            return subsets
        outcome = verify_case(worker, args.root / key, case, patches[key], native)
        print(key, outcome[DETERMINISTIC[0]]["batch"], flush=True)
        return outcome

    with ThreadPoolExecutor(max_workers=3 if args.single_file_subsets else 4) as pool:
        results = dict(zip(cases, pool.map(evaluate, cases)))
    if args.single_file_subsets:
        counts = Counter(outcome["status"] for subsets in results.values() for outcome in subsets.values())
        admits_one = sum(any(outcome["status"] == "passed" for outcome in subsets.values())
                         for subsets in results.values())
        save(args.output, {"cases": results, "counts": dict(counts), "cases_with_a_passing_subset": admits_one})
        print(dict(counts), admits_one)
        return
    counts = Counter()
    for result in results.values():
        outcome = result[DETERMINISTIC[0]]
        counts[outcome["batch"]] += 1
        if outcome["result"] and outcome["result"]["protected"]["status"] == "passed":
            counts["protected_pass"] += 1
    save(args.output, {"cases": results, "counts": dict(counts), "agreed": len(results)})
    print(dict(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--distro", default="Hudson-Validation")
    parser.add_argument("--linux-dependencies", required=True)
    parser.add_argument("--linux-python-root", required=True)
    parser.add_argument("--pylint3-dependencies")
    parser.add_argument("--single-file-subsets", action="store_true")
    run(parser.parse_args())
