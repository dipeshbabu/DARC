"""Pinned multi-module repairs, protected tests, and the isolated Linux worker."""

from __future__ import annotations

import argparse
import base64
import ast
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import difflib
import io
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from darc.live.upstream_repair import fingerprint
from experiments.real_issue_repair import git
from experiments.upstream_lease_repair import save


REPOS = {"click": "pallets/click", "packaging": "pypa/packaging", "boltons": "mahmoud/boltons",
         "jinja": "pallets/jinja"}


@dataclass(frozen=True)
class Issue:
    key: str
    project: str
    fix: str
    selector: str
    goal: str
    split: str = "test"

    @property
    def package(self):
        return "boltons" if self.project == "boltons" else ("src/jinja2" if self.project == "jinja"
                                                               else "src/" + self.project)


ISSUES = (
    Issue("namespace-assignment", "jinja", "ee832194cd9f55f75e5a51359b709d535efe957f",
          "namespace", "Support tuple assignments that include namespace attributes among their targets, preserving ordinary assignments.", "pilot"),
    Issue("prompt-default-label", "click", "607316f9dea85ee81f8a215f5d5ae20f7f4fff71",
          "show_default or prompt", "Allow a string show_default to be displayed in parentheses as the prompt's default label. Keep the actual default and boolean behavior, including prompts triggered by an option."),
    Issue("multiple-composite-default", "click", "94cc293e1bc6899cead8f8051375969a41658cf3",
          "multiple or intrange_default", "Infer a composite type from tuple-of-tuples defaults and validate default item lengths for options with multiple=True and more than one argument."),
    Issue("deferred-error-formatting", "packaging", "f91ea7931fa551eb498ca2cdf5644dbbf20bcbc6",
          "invalid_marker or error_subclass_can_initialize or test_parse_errors",
          "Make parse exceptions able to defer string formatting to str(error), keeping existing text, while allowing subclasses to set context prior to formatting."),
    Issue("exception-round-trip", "packaging", "1a9c4cb6b6aac7fb6137fcdc4f440af912d8d87f",
          "pickle_roundtrip or cyclic or invalid", "Restore pickle round trips for InvalidMetadata and CyclicDependencyGroup, including their structured fields and messages."),
    Issue("local-version-diagnostic", "packaging", "96d85be0e3d1d0f7fa42ce0cf41cdcce884fa8e0",
          "local_version_label or invalid_requirement or test_url or test_extras",
          "Give a specific parse diagnostic when a local version label follows a comparison operator that does not support local labels. Preserve valid exact comparisons."),
    Issue("mapping-equality", "boltons", "c463d1633a075c398d6ffad7d8653064a615b696",
          "eq or query_param", "Compare OrderedMultiDict and QueryParamDict correctly with a plain mapping while preserving their ordered comparison when both inputs are multi-dicts."),
    Issue("iterator-addlist", "boltons", "a1ea1030ed85137e999c0bd9b11d16368d3ab241",
          "addlist or query_param", "Preserve all items when addlist receives a one-pass iterator, in both the general multidict and the URL query multidict implementation."),
)


def wsl_path(path: Path) -> str:
    path = path.resolve()
    return "/mnt/" + path.drive[0].lower() + "/" + "/".join(path.parts[1:])


class LinuxWorker:
    def __init__(self, distro: str, dependencies: Path, *, linux_dependencies: str | None = None,
                 test_wall_seconds: int = 60, test_cpu_seconds: int = 12, linux_python_root: str | None = None):
        self.distro = distro
        self.dependencies = dependencies
        self.dependency_mount = linux_dependencies or wsl_path(dependencies)
        self.test_wall_seconds = test_wall_seconds
        self.test_cpu_seconds = test_cpu_seconds
        self.linux_python_root = linux_python_root
        self.python_executable = "/bench-python/bin/python3.9" if linux_python_root else "/usr/bin/python3"

    def command(self):
        interpreter = ["--ro-bind", self.linux_python_root, "/bench-python"] if self.linux_python_root else []
        return ["wsl.exe", "-d", self.distro, "--exec", "bwrap", "--unshare-all", "--die-with-parent",
                "--new-session", "--cap-drop", "ALL", "--clearenv", "--ro-bind", "/usr", "/usr",
                "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
                "--proc", "/proc", "--dev", "/dev", "--size", "67108864", "--tmpfs", "/tmp",
                "--chdir", "/tmp", "--setenv", "PATH", "/usr/bin", *interpreter]

    def preflight(self):
        probe = subprocess.run([*self.command(), self.python_executable, "-c",
                                "import os,socket; assert not os.path.exists('/mnt/c'); "
                                "assert not os.path.exists('/mnt/d'); "
                                "assert set(os.listdir('/sys/class/net')) <= {'lo'} if os.path.exists('/sys/class/net') else not os.path.exists('/sys'); "
                                "assert set(socket.if_nameindex()) <= {(1,'lo')}; print('isolated')"],
                               stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=60)
        if b"isolated" not in probe.stdout:
            raise ValueError("Linux sandbox preflight failed")

    def tests(self, source: Path, checks: Path, files: list[str], selector: str, *,
              preload: str | None = None, extra_args: tuple[str, ...] = (),
              dependency_overlay: str | None = None) -> dict:
        boot = (
            "import resource,sys; "
            f"resource.setrlimit(resource.RLIMIT_CPU,({self.test_cpu_seconds},{self.test_cpu_seconds + 2})); "
            "resource.setrlimit(resource.RLIMIT_AS,(800000000,800000000)); "
            "resource.setrlimit(resource.RLIMIT_FSIZE,(8000000,8000000)); "
            + (f"import importlib; importlib.import_module({preload!r}); " if preload else "")
            + "import base64,json,pytest; sys.exit(pytest.main(json.loads(base64.b64decode(sys.argv[1]))))"
        )
        overlay = ["--ro-bind", dependency_overlay, "/repo-deps"] if dependency_overlay else []
        python_path = "/work/src:/work:/repo-deps:/deps" if overlay else "/work/src:/work:/deps"
        pytest_args = ["-q", "--tb=line", "-p", "no:cacheprovider",
                       *(["--import-mode=importlib"] if preload else []), *extra_args,
                       *(["-k", selector] if selector else []), *[f"/checks/{path}" for path in files]]
        encoded_args = base64.b64encode(json.dumps(pytest_args).encode()).decode("ascii")
        command = [
            *self.command(), "--ro-bind", wsl_path(source), "/work", "--ro-bind", wsl_path(checks), "/checks",
            "--ro-bind", self.dependency_mount, "/deps", *overlay, "--setenv", "PYTHONPATH", python_path,
            "--setenv", "PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1", "--setenv", "PYTHONHASHSEED", "1729",
            self.python_executable, "-B", "-c", boot, encoded_args,
        ]
        try:
            process = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True,
                                     encoding="utf-8", errors="replace", timeout=self.test_wall_seconds)
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "passed": 0, "failed": 0, "failed_nodes": []}
        lines = process.stdout.splitlines()
        summary = lines[-1] if lines else ""
        counts = {label: int(count) for count, label in re.findall(r"(\d+) (passed|failed|skipped|xfailed)", summary)}
        status = "passed" if process.returncode == 0 and counts.get("passed") else (
            "failed" if process.returncode == 1 and counts.get("failed") else "test_error")
        return {"status": status, "passed": counts.get("passed", 0), "failed": counts.get("failed", 0),
                "failed_nodes": [line.partition(" - ")[0] for line in lines if line.startswith("FAILED ")],
                **({"diagnostic": (process.stdout + process.stderr)[-2400:]}
                   if status == "test_error" or (self.linux_python_root and status == "failed") else {})}


def source_regions(before: str, after: str) -> list[list[int]]:
    """Use localized function boundaries for the common, public source view."""
    old, new = before.splitlines(), after.splitlines()
    tree = ast.parse(before)
    functions = [(node.lineno, node.end_lineno) for node in ast.walk(tree)
                 if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
    spans = []
    for tag, start, end, _, _ in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        anchor = max(1, start + 1)
        enclosing = [span for span in functions if span[0] <= anchor <= span[1] and span[1] - span[0] <= 85]
        if enclosing:
            low, high = min(enclosing, key=lambda span: span[1] - span[0])
        else:
            low, high = max(1, anchor - 15), min(len(old), max(end, anchor) + 15)
        spans.append([max(1, low - 3), min(len(old), high + 3)])
    merged = []
    for low, high in sorted(spans):
        if merged and low <= merged[-1][1] + 5:
            merged[-1][1] = max(merged[-1][1], high)
        else:
            merged.append([low, high])
    return merged


def stage(case: Issue, clones: Path, destination: Path) -> dict:
    if destination.exists():
        raise FileExistsError("fixture output already exists")
    repo = clones / case.project
    parent = git(repo, "rev-parse", case.fix + "^1").decode().strip()
    changed = git(repo, "diff", "--name-only", parent, case.fix).decode().splitlines()
    files = [path for path in changed if path.startswith(case.package + "/") and path.endswith(".py")]
    tests = [path for path in changed if path.startswith("tests/test_") and path.endswith(".py")]
    if len(files) < 2 or not tests:
        raise ValueError("case needs at least two production files and upstream tests")
    pristine, protected, reference = (destination / name for name in ("pristine", "protected", "reference"))
    for folder in (pristine, protected, reference):
        folder.mkdir(parents=True)
    with ZipFile(io.BytesIO(git(repo, "archive", "--format=zip", parent, case.package))) as archive:
        archive.extractall(pristine)
    # Keep the maintainers' whole test package so local fixtures and relative imports work.
    with ZipFile(io.BytesIO(git(repo, "archive", "--format=zip", case.fix, "tests"))) as archive:
        archive.extractall(protected)
    regions = {}
    for path in files:
        before, after = (git(repo, "show", f"{revision}:{path}") for revision in (parent, case.fix))
        (pristine / path).write_bytes(before)
        fixed_path = reference / path
        fixed_path.parent.mkdir(parents=True, exist_ok=True)
        fixed_path.write_bytes(after)
        regions[path] = source_regions(before.decode(), after.decode())
    if case.key == "iterator-addlist":
        test = protected / "tests" / "test_darc_query_param_iterator.py"
        test.write_text(
            "from boltons.urlutils import QueryParamDict\n"
            "def test_query_param_addlist_iterator():\n"
            "    values = QueryParamDict()\n"
            "    values.addlist('a', iter([1, 2, 3]))\n"
            "    assert values.getlist('a') == [1, 2, 3]\n", encoding="utf-8")
        tests.append("tests/" + test.name)
    return {"issue": asdict(case), "repository": REPOS[case.project], "parent": parent,
            "files": files, "tests": tests, "regions": regions,
            **{name + "_sha256": {p.relative_to(folder).as_posix(): fingerprint(p.read_bytes())
                                 for p in sorted(folder.rglob("*")) if p.is_file()}
               for name, folder in (("pristine", pristine), ("reference", reference), ("protected", protected))}}


def calibration(case: Issue, args, worker: LinuxWorker) -> dict:
    import shutil

    with TemporaryDirectory(prefix="darc-gold-") as temporary:
        root = Path(temporary) / "fixture"
        manifest = stage(case, args.clones, root)
        checks = root / "protected"
        base = root / "pristine"
        after = root / "fixed"
        shutil.copytree(base, after)
        for path in manifest["files"]:
            shutil.copyfile(root / "reference" / path, after / path)
        original = worker.tests(base, checks, manifest["tests"], case.selector)
        fixed = worker.tests(after, checks, manifest["tests"], case.selector)
        print(json.dumps({"case": case.key, "before": original, "after": fixed}), flush=True)
        return {**manifest, "original": original, "fixed": fixed,
                "eligible": original["status"] == "failed" and fixed["status"] == "passed"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clones", type=Path, required=True)
    parser.add_argument("--dependencies", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--distro", default="Hudson-Validation")
    args = parser.parse_args()
    worker = LinuxWorker(args.distro, args.dependencies)
    worker.preflight()
    with ThreadPoolExecutor(max_workers=4) as pool:
        reports = dict(zip((case.key for case in ISSUES), pool.map(lambda case: calibration(case, args, worker), ISSUES)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save(args.output, reports)


if __name__ == "__main__":
    main()
