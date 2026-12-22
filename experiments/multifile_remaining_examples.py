"""Behavioral examples for the three diagnosed repair failures."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

from experiments.multifile_fixtures import wsl_path


DIAGNOSIS = {
    "multiple-composite-default": (
        "With multiple=True, a flat nonempty default represents repeated scalar values. "
        "Its first element determines the scalar type and arity stays one. When the first "
        "element is a list or tuple, its elements determine the field types of one occurrence. "
        "Validate the arity of each repeated occurrence."
    ),
    "iterator-addlist": (
        "A one-pass iterable must produce consistent lookups and ordered iteration. "
        "An empty iterator must leave length, membership, and existing keys unchanged. "
        "Preserve those properties in both multidict implementations."
    ),
    "local-version-diagnostic": (
        "An unsupported ordered or compatible comparison with a local label should explain "
        "that the local-label suffix is available with == or !=. Keep the normal formatted "
        "source diagnostic, starting its span at the operator and placing its caret at '+'. "
        "Preserve valid == and != specifiers."
    ),
}

ORDERED = "widget-render >= 3.2+gpu-2"
COMPATIBLE = "image_filter ~= 5.4+edge_7"
MESSAGE = "Local version label can only be used with `==` or `!=` operators"


def expected_diagnostic(text: str, operator: str) -> dict:
    return {"headline": MESSAGE, "source": text, "span_start": text.index(operator), "caret": text.index("+")}


EXAMPLES = {
    "multiple-composite-default": (
        ("A flat integer default defines a repeated integer option with nargs=1", [1, True, [5, 8, 13]]),
        ("Flat text defaults and nested list defaults can coexist", [0, ["violet", "amber", "navy"],
                                                                     [["worker", 7], ["editor", 9], ["reader", 11]]]),
        ("Explicit repeated pairs still use the inferred pair types", [0, [["fast", 3], ["slow", 6]]]),),
    "iterator-addlist": (
        ("A one-pass iterator preserves both lookup and order", [[10, 20, 30], [["batch", 10], ["batch", 20], ["batch", 30]]]),
        ("An empty iterator leaves an existing ordered multidict unchanged", [1, ["existing"], False, None]),
        ("An empty iterator leaves existing URL query parameters unchanged", [1, ["existing"], False, None]),),
    "local-version-diagnostic": (
        ("An ordered requirement reports the supported operators and points at the local label",
         expected_diagnostic(ORDERED, ">=")),
        ("A compatible requirement uses the same diagnostic for an underscore-separated label",
         expected_diagnostic(COMPATIBLE, "~=")),
        ("Both exact equality and inequality still accept local labels", ["==2.3+cpu", "!=2.3+cpu"]),),
}


PROGRAM = r"""
import json
import resource
import sys

resource.setrlimit(resource.RLIMIT_CPU, (6, 8))
resource.setrlimit(resource.RLIMIT_AS, (600000000, 600000000))
resource.setrlimit(resource.RLIMIT_FSIZE, (2000000, 2000000))


def flat_option():
    import click
    option = click.Option(["--count"], multiple=True, default=(5, 8, 13))
    ctx = click.Context(click.Command("show"))
    return [option.nargs, option.type is click.INT, option.get_default(ctx)]


def default_cli(explicit):
    import click
    from click.testing import CliRunner

    @click.command()
    @click.option("--color", multiple=True, default=("violet", "amber", "navy"))
    @click.option("--entry", multiple=True, default=[("worker", 7), ("editor", 9), ("reader", 11)])
    def command(color, entry):
        click.echo(json.dumps(list(entry) if explicit else [color, entry]))

    args = ["--entry", "fast", "3", "--entry", "slow", "6"] if explicit else []
    result = CliRunner().invoke(command, args)
    if result.exception:
        raise result.exception
    return [result.exit_code, *([json.loads(result.output)] if explicit else json.loads(result.output))]


def addlist(query, empty):
    from boltons.dictutils import OrderedMultiDict
    from boltons.urlutils import QueryParamDict
    values = QueryParamDict() if query else OrderedMultiDict()
    if not empty:
        values.addlist("batch", iter([10, 20, 30]))
        return [values.getlist("batch"), list(values.items(multi=True))]
    values.add("existing", 7)
    values.addlist("missing", iter(()))
    return [len(values), list(values.keys()), "missing" in values, values.get("missing")]


def diagnostic(text):
    from packaging.requirements import InvalidRequirement, Requirement
    try:
        Requirement(text)
    except InvalidRequirement as error:
        lines = str(error).splitlines()
        marker = lines[2] if len(lines) > 2 else ""
        leading = len(lines[1]) - len(lines[1].lstrip()) if len(lines) > 1 else 0
        return {
            "headline": lines[0], "source": lines[1].strip() if len(lines) > 1 else None,
            "span_start": marker.find("~") - leading if "~" in marker else None,
            "caret": marker.find("^") - leading if "^" in marker else None,
        }
    return {"accepted": True}


def exact_local():
    from packaging.requirements import Requirement
    return [str(Requirement("shape" + op + "2.3+cpu").specifier) for op in ("==", "!=")]


cases = {
    "multiple-composite-default": [flat_option, lambda: default_cli(False), lambda: default_cli(True)],
    "iterator-addlist": [lambda: addlist(False, False), lambda: addlist(False, True), lambda: addlist(True, True)],
    "local-version-diagnostic": [
        lambda: diagnostic("widget-render >= 3.2+gpu-2"),
        lambda: diagnostic("image_filter ~= 5.4+edge_7"),
        exact_local,
    ],
}
results = []
for check in cases[sys.argv[1]]:
    try:
        results.append({"actual": check()})
    except Exception as exc:
        results.append({"error": type(exc).__name__ + ": " + str(exc)[:350]})
print("DARC_REMAINING=" + json.dumps(results))
"""


def run_examples(worker, source: Path, key: str) -> list[dict]:
    command = [
        *worker.command(), "--ro-bind", wsl_path(source), "/work",
        "--ro-bind", wsl_path(worker.dependencies), "/deps", "--setenv", "PYTHONPATH", "/work/src:/work:/deps",
        "/usr/bin/python3", "-B", "-c", PROGRAM, key,
    ]
    examples = EXAMPLES[key]
    try:
        run = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8",
                             errors="replace", timeout=35)
        text = next((line for line in reversed(run.stdout.splitlines()) if line.startswith("DARC_REMAINING=")), "")
        output = json.loads(text.removeprefix("DARC_REMAINING=")) if run.returncode == 0 and text else []
    except (subprocess.TimeoutExpired, json.JSONDecodeError):
        output = []
    if not isinstance(output, list) or len(output) != len(examples) or not all(type(item) is dict for item in output):
        output = [{"error": "The public-behavior worker did not return a result."} for _ in examples]
    return [{"example": example, "expected": expected, **observed,
             "passed": "actual" in observed and observed["actual"] == expected}
            for (example, expected), observed in zip(examples, output)]
