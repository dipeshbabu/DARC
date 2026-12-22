"""Pinned modules and protected checks for the upstream repair study."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.request import urlopen


UPSTREAM = {
    "cpython": ("python/cpython", "60403a5409ff2c3f3b07dd2ca91a7a3e096839c7"),
    "boltons": ("mahmoud/boltons", "d31d821d56c8f7756af9c30a864077f2e5855321"),
    "more-itertools": ("more-itertools/more-itertools", "4d6bc06fdad609c8b81c93351a486c190ee21a74"),
}


@dataclass(frozen=True)
class Fixture:
    project: str
    path: str
    name: str
    correct: str
    seeded: str
    alternative: str
    goal: str
    checks: tuple[tuple, ...]

    @property
    def key(self):
        return f"{self.project}/{self.name}"

    def source(self, root: Path) -> str:
        return (root / self.project / self.path).read_bytes().decode("utf-8")

    def bounds(self, source: str) -> tuple[int, int]:
        func = next(node for node in ast.parse(source).body
                    if isinstance(node, ast.FunctionDef) and node.name == self.name)
        return func.lineno - 1, func.end_lineno

    def edit(self, source: str, old: str, new: str) -> str | None:
        start, end = self.bounds(source)
        lines = source.splitlines(keepends=True)
        matches = [i for i in range(start, end) if lines[i].strip() == old.strip()]
        allowed = {line.strip() for line in (self.correct, self.seeded, self.alternative)}
        if len(matches) != 1 or old.strip() not in allowed or new.strip() not in allowed:
            return None
        index = matches[0]
        indent = lines[index][:len(lines[index]) - len(lines[index].lstrip())]
        lines[index] = indent + new.strip() + "\n"
        return "".join(lines)

    def excerpt(self, source: str) -> str:
        start, end = self.bounds(source)
        return "".join(source.splitlines(keepends=True)[start:end])


# Each case gives positional arguments, keyword arguments, and the protected result.
# The worker resolves the only two callback names below from trusted definitions.
FIXTURES = (
    Fixture("cpython", "Lib/calendar.py", "isleap",
            "return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)",
            "return year % 4 == 0 and (year % 100 != 0 or year % 200 == 0)",
            "return year % 4 == 0", "Restore the Gregorian century rule for leap years.",
            (((1900,), {}, False), ((2000,), {}, True), ((2100,), {}, False),
             ((2200,), {}, False), ((2400,), {}, True), ((2024,), {}, True), ((2023,), {}, False))),
    Fixture("cpython", "Lib/calendar.py", "leapdays",
            "return (y2//4 - y1//4) - (y2//100 - y1//100) + (y2//400 - y1//400)",
            "return (y2//4 - y1//4) - (y2//100 - y1//100)",
            "return y2//4 - y1//4", "Count leap years in the half-open interval, including Gregorian century exceptions.",
            (((1999, 2001), {}, 1), ((1899, 1901), {}, 0), ((2000, 2000), {}, 0),
             ((2000, 2004), {}, 1), ((2020, 2025), {}, 2))),
    Fixture("cpython", "Lib/textwrap.py", "indent",
            "predicate = lambda s: not s.isspace()", "predicate = lambda s: s.isspace()",
            "predicate = lambda s: bool(s)", "By default, prefix nonblank lines and preserve blank or whitespace-only lines.",
            ((("a\n\n b\n \n", ">"), {}, ">a\n\n> b\n \n"),
             (("", ">"), {}, ""), (("text", "  "), {}, "  text"),
             (("x\ny\n", "++"), {"predicate": "starts_x"}, "++x\ny\n"))),
    Fixture("boltons", "boltons/mathutils.py", "clamp",
            "return min(max(x, lower), upper)", "return min(max(x, upper), lower)",
            "return max(x, lower)", "Clamp values at the requested lower and upper limits, preserving values inside the interval.",
            (((-9, 0, 5), {}, 0), ((8, 0, 5), {}, 5), ((3, 0, 5), {}, 3),
             ((123,), {"upper": 5}, 5), ((-3,), {"lower": 0}, 0), ((0, 0, 5), {}, 0))),
    Fixture("boltons", "boltons/mathutils.py", "ceil",
            "i = bisect.bisect_left(options, x)", "i = bisect.bisect_right(options, x)",
            "i = 0", "Select the smallest allowed option greater than or equal to x, including exact matches.",
            (((4, [1, 4, 7]), {}, 4), ((7, [1, 4, 7]), {}, 7),
             ((5, [7, 1, 4]), {}, 7), ((-3, [1, 4, 7]), {}, 1), ((3.1,), {}, 4))),
    Fixture("boltons", "boltons/iterutils.py", "unique_iter",
            "if k not in seen:", "if k in seen:", "if True:",
            "Yield the first occurrence of each distinct key in input order.",
            ((([1, 1, 2, 1, 3],), {}, [1, 2, 3]), (([],), {}, []),
             (([2, 1, 2, 0],), {}, [2, 1, 0]), ((["x", "x", "y"],), {}, ["x", "y"]))),
    Fixture("more-itertools", "more_itertools/recipes.py", "nth",
            "return next(islice(iterable, n, None), default)",
            "return next(islice(iterable, n + 1, None), default)",
            "return next(islice(iterable, 0, None), default)",
            "Return the element at the requested zero-based index or the supplied default.",
            ((([10, 20, 30], 0), {}, 10), (([10, 20, 30], 2), {}, 30),
             (([10, 20, 30], 3, "missing"), {}, "missing"), (([], 0), {}, None))),
    Fixture("more-itertools", "more_itertools/recipes.py", "quantify",
            "return sum(map(pred, iterable))", "return sum(map(bool, iterable))",
            "return sum(1 for item in iterable)", "Count entries that satisfy the supplied predicate, defaulting to truthiness.",
            ((([False, True, True],), {}, 2), (((1, 2, 0, -3, -4),), {"pred": "even"}, 3),
             (([],), {"pred": "even"}, 0), (((1, 3, 5),), {"pred": "even"}, 0))),
)


WORKER = """
import json
import runpy
import sys

path, name, checks = json.load(sys.stdin)
function = runpy.run_path(path)[name]
callbacks = {"starts_x": lambda line: line.startswith("x"), "even": lambda n: n % 2 == 0}
results = []
for args, kwargs, expected in checks:
    kwargs = {key: callbacks[value] if isinstance(value, str) and value in callbacks else value
              for key, value in kwargs.items()}
    try:
        actual = function(*args, **kwargs)
        if name == "unique_iter":
            actual = list(actual)
        results.append(type(actual) is type(expected) and actual == expected)
    except Exception:
        results.append(False)
print(json.dumps(results))
"""


def protected_checks(path: Path, case: Fixture) -> list[bool]:
    env = {name: os.environ[name] for name in ("SYSTEMROOT", "WINDIR", "TEMP", "TMP") if name in os.environ}
    worker = subprocess.run(
        [sys.executable, "-I", "-B", "-c", WORKER], cwd=path.parent,
        input=json.dumps([str(path), case.name, case.checks]), encoding="utf-8",
        capture_output=True, env=env, timeout=10, check=True,
    )
    results = json.loads(worker.stdout)
    if len(results) != len(case.checks) or not all(type(value) is bool for value in results):
        raise ValueError("protected worker returned an invalid result")
    return results


def source_files(root: Path, *, fetch: bool = False) -> dict:
    files = {}
    for project, relative in sorted({(case.project, case.path) for case in FIXTURES} |
                                    {(project, "LICENSE") for project in UPSTREAM}):
        repository, revision = UPSTREAM[project]
        local = root / project / relative
        url = f"https://raw.githubusercontent.com/{repository}/{revision}/{relative}"
        if fetch and not local.exists():
            with urlopen(url, timeout=20) as response:
                content = response.read()
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_bytes(content)
        files[f"{project}/{relative}"] = {"url": url, "sha256": sha256(local.read_bytes()).hexdigest()}
    return files
