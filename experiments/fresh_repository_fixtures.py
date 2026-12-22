"""Repository-disjoint, pinned maintenance fixes and visible behavior checks."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import io
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from darc.live.upstream_repair import fingerprint
from experiments.multifile_fixtures import LinuxWorker, source_regions, wsl_path
from experiments.real_issue_repair import git
from experiments.upstream_lease_repair import save


REPOSITORIES = {"attrs": "python-attrs/attrs", "marshmallow": "marshmallow-code/marshmallow",
                "rich": "Textualize/rich", "werkzeug": "pallets/werkzeug"}


@dataclass(frozen=True)
class Issue:
    key: str
    project: str
    fix: str
    packages: tuple[str, ...]
    selector: str
    goal: str


ISSUES = (
    Issue("converter-adapter", "attrs", "6fda0a4e086b56d7058855e4c15112c8f58de74c", ("src/attr", "src/attrs"),
          "works_as_adapter or test_setattr_converter_piped or test_setattr_with_piped_hooks or test_pickle",
          "Make Converter callable as an adapter for its underlying converter. Pass the instance or field only "
          "as requested. Make a piped converter work on attribute assignment as well as initialization."),
    Issue("converter-annotations", "attrs", "5d6d21aa5e598c600a3610a4721a63e58d89dc5e", ("src/attr", "src/attrs"),
          "annotations_if_last_in_pipe or wrapped_annotation or test_pickle",
          "Preserve a converter's return annotation through Converter and converters.pipe. A pipeline's "
          "return annotation comes from its last converter. Preserve forwarding of instance and field arguments."),
    Issue("validation-aliases", "marshmallow", "9f751e1cef943e2ca1a77f93d3483b4a171d4303", ("src/marshmallow",),
          "TestValidatesSchemaDecorator or test_decorator_error_handling",
          "When a schema-level validator raises an error for a declared field, use that field's public data_key "
          "in the error dictionary. Preserve schema-wide errors and dictionaries that already use public keys."),
    Issue("wide-text-wrapping", "rich", "59b1aca63bf9ec69ada93af960d8b2a7bd920477", ("rich",),
          "chop_cells or test_wrap_cjk or test_wrap_long_word or test_wrap_multiple_consecutive_spaces "
          "or test_wrap_leading_and_trailing_whitespace",
          "Wrap text in display cells without dropping double-width characters or splitting them. Folding a "
          "long word should let following words use remaining space on its last line. Preserve expected whitespace behavior."),
    Issue("cache-directives", "werkzeug", "b28001e06f71126d32ec095721282c7da647c3c6", ("src/werkzeug",),
          "TestCacheControl",
          "Make no-transform and response must-understand reflect presence as a boolean. Return None "
          "for min-fresh when no numeric value is provided, and preserve integer values including zero."),
)


def stage(case, clones, destination):
    repo = clones / case.project
    parent = git(repo, "rev-parse", case.fix + "^1").decode().strip()
    changed = git(repo, "diff", "--name-only", parent, case.fix).decode().splitlines()
    sources = [name for name in changed if name.endswith(".py")
               and any(name.startswith(prefix + "/") for prefix in case.packages)]
    tests = [name for name in changed if name.startswith("tests/test_") and name.endswith(".py")]
    if not sources or not tests:
        raise ValueError(f"missing implementation or regression tests: {case.key}")
    before, protected, reference = (destination / name for name in ("pristine", "protected", "reference"))
    for directory in (before, protected, reference):
        directory.mkdir(parents=True)
    with ZipFile(io.BytesIO(git(repo, "archive", "--format=zip", parent, *case.packages))) as archive:
        archive.extractall(before)
    with ZipFile(io.BytesIO(git(repo, "archive", "--format=zip", case.fix, "tests"))) as archive:
        archive.extractall(protected)
    regions = {}
    for name in sources:
        old, new = (git(repo, "show", f"{revision}:{name}") for revision in (parent, case.fix))
        (before / name).write_bytes(old)
        output = reference / name
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(new)
        regions[name] = source_regions(old.decode(), new.decode())
    return {"issue": {**asdict(case), "packages": list(case.packages)},
            "repository": REPOSITORIES[case.project], "parent": parent,
            "files": sources, "tests": tests, "regions": regions,
            **{prefix + "_sha256": {path.relative_to(directory).as_posix(): fingerprint(path.read_bytes())
                                    for path in sorted(directory.rglob("*")) if path.is_file()}
               for prefix, directory in (("pristine", before), ("protected", protected), ("reference", reference))}}


EXAMPLES = {
    "converter-adapter": (
        ("The adapter supplies the requested owner and returns the wrapped result", "prefix-x"),
        ("A composed integer converter runs on assignments", [8, True]),
    ),
    "converter-annotations": (
        ("A wrapped converter retains its float return annotation", "float"),
        ("A composed conversion reports the last wrapped converter's return annotation", "float"),
    ),
    "validation-aliases": (
        ("A schema error on an aliased field uses its public key", {"lineItem": ["invalid value"]}),
        ("A schema-wide failure stays outside the individual field", {"_schema": ["global check"]}),
    ),
    "wide-text-wrapping": (
        ("A width-three split keeps complete wide glyphs and their neighboring narrow cells",
         ["甲7", "乙8", "丙9"]),
        ("Wrapping a mixed string at width five preserves narrow and wide characters in order",
         ["45東", "京へ", "行く"]),
    ),
    "cache-directives": (
        ("Request directives preserve presence, a missing number, and a supplied integer",
         [True, None, 4]),
        ("Response directive presence distinguishes absent and present values", [True, False]),
    ),
}


PROGRAM = r"""
import json
import resource
import sys

resource.setrlimit(resource.RLIMIT_CPU, (6, 8))
resource.setrlimit(resource.RLIMIT_AS, (600000000, 600000000))
resource.setrlimit(resource.RLIMIT_FSIZE, (2000000, 2000000))


def convert_owner():
    import attr
    class Owner:
        prefix = "prefix-"
    converter = attr.Converter(lambda value, owner: owner.prefix + value, takes_self=True)
    return converter("x", Owner(), None)


def convert_on_set():
    import attr
    @attr.define
    class Example:
        value = attr.field(converter=[int])
    a = Example("2")
    a.value = "8"
    return [a.value, type(a.value) is int]


def annotation(pipeline):
    import attr
    import inspect
    def example(value: str) -> float:
        return float(value)
    wrapped = attr.Converter(example)
    if pipeline:
        wrapped = attr.converters.pipe(str, wrapped)
    result = inspect.signature(wrapped).return_annotation
    return getattr(result, "__name__", str(result))


def schema_error(field):
    from marshmallow import Schema, ValidationError, fields, validates_schema
    class Example(Schema):
        line_item = fields.Int(data_key="lineItem")
        @validates_schema
        def check(self, output, **_):
            if field:
                raise ValidationError("invalid value", field_name="line_item")
            raise ValidationError("global check")
    try:
        Example().load({"lineItem": 5})
    except ValidationError as error:
        return error.messages
    return {"unexpected": "accepted"}


def chop():
    from rich.cells import chop_cells
    return chop_cells("甲7乙8丙9", 3)


def wrap():
    from rich.console import Console
    from rich.text import Text
    return [line.plain for line in Text("45東京へ行く").wrap(Console(width=25), width=5)]


def request_cache():
    from werkzeug.datastructures import RequestCacheControl
    empty = RequestCacheControl([("no-transform", None), ("min-fresh", None)])
    count = RequestCacheControl([("min-fresh", "4")])
    return [empty.no_transform, empty.min_fresh, count.min_fresh]


def response_cache():
    from werkzeug.datastructures import ResponseCacheControl
    return [ResponseCacheControl([("must-understand", None)]).must_understand,
            ResponseCacheControl().must_understand]


checks = {
    "converter-adapter": [convert_owner, convert_on_set],
    "converter-annotations": [lambda: annotation(False), lambda: annotation(True)],
    "validation-aliases": [lambda: schema_error(True), lambda: schema_error(False)],
    "wide-text-wrapping": [chop, wrap],
    "cache-directives": [request_cache, response_cache],
}
results = []
for check in checks[sys.argv[1]]:
    try:
        results.append({"actual": check()})
    except Exception as exc:
        results.append({"error": type(exc).__name__ + ": " + str(exc)[:300]})
print("DARC_FRESH=" + json.dumps(results))
"""


def public_examples(worker, source, key):
    process = subprocess.run([
        *worker.command(), "--ro-bind", wsl_path(source), "/work",
        "--ro-bind", wsl_path(worker.dependencies), "/deps", "--setenv", "PYTHONPATH", "/work/src:/work:/deps",
        "/usr/bin/python3", "-B", "-c", PROGRAM, key,
    ], stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8", errors="replace", timeout=45)
    line = next((row for row in reversed(process.stdout.splitlines()) if row.startswith("DARC_FRESH=")), "")
    observed = json.loads(line.removeprefix("DARC_FRESH=")) if line and process.returncode == 0 else []
    expected = EXAMPLES[key]
    if len(observed) != len(expected):
        observed = [{"error": "Public example worker did not complete"} for _ in expected]
    return [{"example": description, "expected": value, **actual, "passed": actual.get("actual") == value}
            for (description, value), actual in zip(expected, observed)]


def calibrate(worker, case, root):
    published = root / "published"
    shutil.copytree(root / "pristine", published)
    files = json.loads((root / "fixture.json").read_bytes())
    for name in files["files"]:
        shutil.copyfile(root / "reference" / name, published / name)
    original = worker.tests(root / "pristine", root / "protected", files["tests"], case.selector)
    fixed = worker.tests(published, root / "protected", files["tests"], case.selector)
    public_before = public_examples(worker, root / "pristine", case.key)
    public_fixed = public_examples(worker, published, case.key)
    eligible = (original["status"] == "failed" and fixed["status"] == "passed"
                and not all(c["passed"] for c in public_before) and all(c["passed"] for c in public_fixed))
    return {**files, "original": original, "fixed": fixed, "public_before": public_before,
            "public_fixed": public_fixed, "eligible": eligible}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("clones", "dependencies", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--distro", default="Hudson-Validation")
    args = parser.parse_args()
    worker = LinuxWorker(args.distro, args.dependencies)
    worker.preflight()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="darc-fresh-calibration-") as directory:
        root = Path(directory)
        for case in ISSUES:
            case_root = root / case.key
            save(case_root / "fixture.json", stage(case, args.clones, case_root))
        result = {}
        with ThreadPoolExecutor(max_workers=3) as pool:
            for case, value in zip(ISSUES, pool.map(lambda case: calibrate(worker, case, root / case.key), ISSUES)):
                result[case.key] = value
                save(args.output, result)
                print(json.dumps({name: value[name] for name in (
                    "issue", "eligible", "original", "fixed", "public_before", "public_fixed")}), flush=True)


if __name__ == "__main__":
    main()
