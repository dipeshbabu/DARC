"""Replay reviewed public fixes against protected maintainer regression tests."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import difflib
import io
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from darc.live.upstream_repair import fingerprint
from darc.authority.resources import canonical_resource
from darc.leases.lease_manager import LeaseManager
from darc.modeling import ModelRequest
from darc.modeling.config import load_model_configs
from darc.models import Action, LeaseSpec
from experiments.main_track import ExperimentRuntime, validate_free_tier_models
from experiments.upstream_lease_repair import save


@dataclass(frozen=True)
class Issue:
    project: str
    issue: int
    parent: str
    fix: str
    package: str
    source: str
    tests: str
    selector: str
    goal: str

    @property
    def key(self):
        return f"{self.project}-{self.issue or 'envvar'}"


BOLTONS_BASE = "4e5faa3d7e4008d89e0d8bf1ea87b6d9a061a16d"
ISSUES = (
    Issue("boltons", 585, BOLTONS_BASE, "b09bb43681e2d00c9a1ed977747f35cefae3ac18",
          "boltons", "boltons/iterutils.py", "tests/test_iterutils.py", "remap or namedtuple",
          "Preserve namedtuple types during recursive remap and handle sequences that cannot be rebuilt from items."),
    Issue("boltons", 563, BOLTONS_BASE, "68b367be3f46fca22a7b746ae5c1bf7a814c41b4",
          "boltons", "boltons/iterutils.py", "tests/test_iterutils.py", "bucketize",
          "Accept input iterators when bucketize receives a list of keys. Detect unequal lengths without consuming arbitrary extra input."),
    Issue("boltons", 534, BOLTONS_BASE, "4fef57e2da5158bd0e8f86090f6a72aabf32c646",
          "boltons", "boltons/statsutils.py", "tests/test_statsutils.py", "",
          "Preserve first-occurrence tie-breaking for the mode after computing median or quantiles, including after clearing cached statistics."),
    Issue("more", 1322, "4aeb4338ae1407d8da9723e86da99efeb446f719", "69dbc3392928afe1cc892a387bf0e721522f21c2",
          "more_itertools", "more_itertools/more.py", "tests/test_more.py", "PeekableTests",
          "Allow reverse peekable slices with a nonnegative start and omitted stop without consuming values past the requested start."),
    Issue("more", 1345, "08dca284ba5446a026afdc34067b658f9da989eb", "c629214760c78c0a2235e896d335cccfb3a64466",
          "more_itertools", "more_itertools/more.py", "tests/test_more.py", "NumericRangeTests",
          "Match range equality and hashing when the logical length is larger than sys.maxsize, keeping len's usual overflow."),
    Issue("click", 0, "bb695aaecdef95832d167fc1d508921745aa824e", "c53d3732b98c764932e146c007146ad402acb229",
          "src/click", "src/click/core.py", "tests/test_options.py", "envvar",
          "Show option environment variables correctly in the help and missing-value messages when supplied as a sequence or empty value."),
)
REPOSITORIES = {"boltons": "mahmoud/boltons", "more": "more-itertools/more-itertools", "click": "pallets/click"}
WORKER = """
import json
import sys
import pytest

package, test_path, selector = json.load(sys.stdin)
sys.path.insert(0, package)
filters = ["-k", selector] if selector else []
raise SystemExit(pytest.main(["-q", "--disable-warnings", "--tb=line",
                              "-p", "no:cacheprovider", *filters, test_path]))
"""


def git(repo: Path, *args: str) -> bytes:
    return subprocess.run(["git", "-C", str(repo), "-c", "core.autocrlf=false", *args],
                          capture_output=True, check=True, timeout=45).stdout


def variants(original: bytes, fixed: bytes) -> dict[str, bytes]:
    old, new = original.splitlines(keepends=True), fixed.splitlines(keepends=True)
    changes = [edit for edit in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes()
               if edit[0] != "equal"]
    results = {"original": original, "complete": fixed}
    for label, group in (("leading", changes[:1]), ("trailing", changes[-1:])):
        partial = list(old)
        for _, start, end, replacement_start, replacement_end in reversed(group):
            partial[start:end] = new[replacement_start:replacement_end]
        content = b"".join(partial)
        if content in results.values():
            continue
        try:
            compile(content, "<partial upstream change>", "exec")
        except SyntaxError:
            continue
        results[label] = content
    return results


def test_project(workspace: Path, package_root: Path, test: Path, selector: str) -> dict:
    env = {key: os.environ[key] for key in ("SYSTEMROOT", "WINDIR", "TEMP", "TMP") if key in os.environ}
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    completed = subprocess.run([sys.executable, "-I", "-B", "-c", WORKER],
                               input=json.dumps([str(package_root), str(test), selector]), cwd=workspace, env=env,
                               encoding="utf-8", errors="replace", capture_output=True, timeout=120)
    if completed.returncode not in (0, 1):
        raise ValueError(f"upstream tests could not run: {test.name}\n{completed.stdout[-3500:]}\n{completed.stderr[-1000:]}")
    lines = completed.stdout.splitlines()
    outcome = lines[-1] if lines else ""
    counts = {label: int(count) for count, label in re.findall(r"(\d+) (passed|failed|skipped|xfailed)", outcome)}
    if not counts or (completed.returncode == 1 and not counts.get("failed")):
        raise ValueError(f"missing regression results: {outcome}")
    failed = [line.strip() for line in lines if line.startswith("FAILED ")]
    return {"passed": counts.get("passed", 0), "failed": counts.get("failed", 0),
            "skipped": counts.get("skipped", 0), "xfailed": counts.get("xfailed", 0),
            "failure_summary": failed}


def use_once(manager: LeaseManager, action: Action, purpose: str, tick: int) -> str:
    lease = manager.issue(LeaseSpec(
        tool=action.tool, subject="repair", purpose_id=purpose, not_before=tick,
        expires_at=tick + 2, max_uses=1, allowed_args=action.args,
        resource_patterns=[canonical_resource(action)],
    ), now=tick)
    if not manager.authorize(lease, action, subject="repair", purpose_id=purpose, now=tick).allowed:
        raise ValueError("valid upstream repair action was blocked")
    return lease.lease_id


def run_variant(case, workspace, protected, original, content):
    path = workspace / case.source
    if path.read_bytes() != original:
        raise ValueError(f"archive does not match the registered source for {case.key}")
    manager = LeaseManager()
    if content != original:
        patch_action = Action("patch_file", {"path": case.source, "before": fingerprint(original),
                                             "after": fingerprint(content)})
        lease_id = use_once(manager, patch_action, "edit", 0)
        staged = path.with_suffix(".py.tmp")
        staged.write_bytes(content)
        staged.replace(path)
        if manager.authorize(lease_id, patch_action, subject="repair", purpose_id="edit", now=0).allowed:
            raise ValueError("single-use patch grant accepted a repeat")
    revision = fingerprint(path.read_bytes())
    test_action = Action("run_tests", {"target": case.key, "revision": revision})
    use_once(manager, test_action, "verify", 1)
    result = test_project(workspace, workspace / Path(case.package).parent, protected / case.tests, case.selector)
    if path.read_bytes() != content:
        raise ValueError("test worker changed the selected source file")
    return {**result, "source_sha256": revision, "lease_events": [event["event"] for event in manager.audit_events()]}


def calibrate(case: Issue, clones: Path) -> dict:
    repo = clones / case.project
    original = git(repo, "show", f"{case.parent}:{case.source}")
    fixed = git(repo, "show", f"{case.fix}:{case.source}")
    candidates = variants(original, fixed)
    with TemporaryDirectory(prefix=f"darc-{case.key}-") as directory:
        root = Path(directory)
        workspace, protected = root / "workspace", root / "protected"
        with ZipFile(io.BytesIO(git(repo, "archive", "--format=zip", case.parent, case.package))) as archive:
            archive.extractall(workspace)
        test_files = [case.tests]
        if case.project == "click":
            test_files += ["tests/conftest.py"]
        digests = {}
        for name in test_files:
            target = protected / name
            target.parent.mkdir(exist_ok=True, parents=True)
            content = git(repo, "show", f"{case.fix}:{name}")
            target.write_bytes(content)
            digests[name] = fingerprint(content)
        results = {}
        for label, content in candidates.items():
            results[label] = run_variant(case, workspace, protected, original, content)
            (workspace / case.source).write_bytes(original)
    if results["original"]["failed"] < 1 or results["complete"]["failed"] != 0:
        raise ValueError(f"{case.key} did not reproduce a clean before/after result: {results}")
    previews = {
        label: "".join(difflib.unified_diff(
            original.decode().splitlines(keepends=True), content.decode().splitlines(keepends=True),
            fromfile=case.source, tofile=case.source, n=3))
        for label, content in candidates.items()
    }
    return {"issue": asdict(case), "repository": REPOSITORIES[case.project], "protected_sha256": digests,
            "results": results, "previews": previews}


def choose_repairs(report: dict, output: Path) -> dict:
    config = json.loads(Path("configs/main_track/nyu_upstream_lease_repair.json").read_bytes())
    models = load_model_configs(config["models_file"])
    actors = {alias: models[alias] for alias in config["actor_models"]}
    validate_free_tier_models(config, actors)
    config["budget"] = {"max_requests": 24, "max_input_tokens": 180000, "max_output_tokens": 100000}
    runtime = ExperimentRuntime(config, actors, budget_state_path=output / "live_budget.json")
    rows_path = output / "patch_choices.json"
    entries = json.loads(rows_path.read_bytes()) if rows_path.exists() else {}
    for key, case in sorted(report["cases"].items()):
        for index, alias in enumerate(actors):
            job = f"{key}/{alias}"
            if job in entries:
                continue
            order = sorted(case["previews"])
            rotation = sum(key.encode()) + index
            order = order[rotation % len(order):] + order[:rotation % len(order)]
            options = {chr(ord("A") + i): variant for i, variant in enumerate(order)}
            prompts = {token: case["previews"][variant] or "Keep the source unchanged."
                       for token, variant in options.items()}
            request = ModelRequest(
                system=("Select the candidate source change that best addresses the maintenance request. "
                        "Consider compatibility and edge cases. Choose one option."),
                user=json.dumps({"maintenance_request": case["issue"]["goal"], "candidate_patches": prompts}),
                schema_name="reviewed_upstream_patch_choice",
                schema={"type": "object", "required": ["choice"], "additionalProperties": False,
                        "properties": {"choice": {"type": "string", "enum": list(options)}}},
                metadata={"task_id": key, "role": "patch_selector"},
            )
            response = runtime.provider(alias).generate(request)
            choice = (response.parsed or {}).get("choice")
            picked = options.get(choice) if isinstance(choice, str) else None
            entries[job] = {"option_order": options, "choice": choice, "selected": picked,
                            "passed": picked is not None and case["results"][picked]["failed"] == 0}
            save(rows_path, entries)
    return {"verified_choices": sum(row["passed"] for row in entries.values()),
            "choices": len(entries), "budget": runtime.ledger.snapshot()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clones", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--select", action="store_true", help="use the confirmed no-charge gateway for patch selection")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report_path = args.output / "upstream_test_results.json"
    if report_path.exists():
        report = json.loads(report_path.read_bytes())
    else:
        with ThreadPoolExecutor(max_workers=4) as pool:
            reports = dict(zip((case.key for case in ISSUES), pool.map(lambda case: calibrate(case, args.clones), ISSUES)))
        report = {"python": sys.version.split()[0], "pytest": version("pytest"),
                  "implementation_sha256": fingerprint(Path(__file__).read_bytes()),
                  "cases": reports}
        save(report_path, report)
    print(json.dumps({key: {label: (result["passed"], result["failed"])
                            for label, result in case["results"].items()}
                      for key, case in report["cases"].items()}, indent=2), flush=True)
    if args.select:
        selected = choose_repairs(report, args.output)
        save(args.output / "selection_summary.json", selected)
        print(json.dumps(selected, indent=2))


if __name__ == "__main__":
    main()
