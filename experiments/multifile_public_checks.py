"""Public issue examples, separate from the protected scoring tests."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

from experiments.multifile_fixtures import wsl_path


EXAMPLES = {
    "namespace-assignment": (
        ("Rendering a tuple assignment to a namespace and a regular name", "2|3"),),
    "prompt-default-label": (
        ("A direct prompt displays the label and returns the actual default", [0, True, True]),
        ("An option's prompt forwards the custom display label", [0, True, True]),),
    "multiple-composite-default": (
        ("A repeated two-field option accepts nested defaults", [0, "(('red', 1), ('blue', 2))"]),
        ("The same option parses explicit repeated pairs", [0, "(('green', 3), ('white', 4))"]),),
    "deferred-error-formatting": (
        ("An InvalidMarker subclass can initialize its details before formatting", ["ready", "original"]),
        ("An InvalidRequirement subclass can initialize its details before formatting", ["ready", "original"]),),
    "exception-round-trip": (
        ("CyclicDependencyGroup retains its three names when pickled", ["top", "left", "right", True]),
        ("InvalidMetadata retains its field and message when pickled", ["Name", "invalid", True]),),
    "local-version-diagnostic": (
        ("An ordered comparison explains which operators accept local labels", True),
        ("An exact equality comparison still accepts a local label", "==1.0+local"),),
    "mapping-equality": (
        ("An OrderedMultiDict compares with equal and unequal plain mappings", [True, False]),
        ("A QueryParamDict compares with equal and unequal plain mappings", [True, False]),),
    "iterator-addlist": (
        ("The dictutils multi-dict preserves list lookup and ordered iteration", [[1, 2], [["x", 1], ["x", 2]]]),
        ("The URL query multi-dict preserves list lookup and ordered iteration", [[1, 2], [["x", 1], ["x", 2]]]),),
}


PROGRAM = r"""
import json
import pickle
import resource
import sys

resource.setrlimit(resource.RLIMIT_CPU, (6, 8))
resource.setrlimit(resource.RLIMIT_AS, (600000000, 600000000))
resource.setrlimit(resource.RLIMIT_FSIZE, (2000000, 2000000))


def namespace_assignment():
    from jinja2 import Environment
    return Environment().from_string(
        "{% set ns=namespace(x=0) %}{% set ns.x, y = 2, 3 %}{{ ns.x }}|{{ y }}"
    ).render()


def click_prompt(direct):
    import click
    from click.testing import CliRunner
    if direct:
        @click.command()
        def command():
            click.echo("RETURN=" + click.prompt("Name", default="actual", show_default="Friendly"))
    else:
        @click.command()
        @click.option("--name", prompt="Name", default="actual", show_default="Friendly")
        def command(name):
            click.echo("RETURN=" + name)
    result = CliRunner().invoke(command, input="\n")
    return [result.exit_code, "Friendly" in result.output, "RETURN=actual" in result.output]


def click_composite(explicit):
    import click
    from click.testing import CliRunner
    @click.command()
    @click.option("--pair", multiple=True, default=(("red", 1), ("blue", 2)))
    def command(pair):
        click.echo(repr(pair))
    arguments = ["--pair", "green", "3", "--pair", "white", "4"] if explicit else []
    result = CliRunner().invoke(command, arguments)
    if result.exception:
        raise result.exception
    return [result.exit_code, result.output.strip()]


def deferred_error(marker):
    from packaging.markers import InvalidMarker
    from packaging.requirements import InvalidRequirement
    class Subclass(InvalidMarker if marker else InvalidRequirement):
        def __init__(self):
            super().__init__("original")
            self.details = "ready"
        def __str__(self):
            return self.details
    error = Subclass()
    return [str(error), error.message]


def exception_pickle(dependency):
    from packaging.dependency_groups import CyclicDependencyGroup
    from packaging.metadata import InvalidMetadata
    original = CyclicDependencyGroup("top", "left", "right") if dependency else InvalidMetadata("Name", "invalid")
    result = pickle.loads(pickle.dumps(original))
    fields = [result.requested_group, result.group, result.include_group] if dependency else [
        result.field, str(result)]
    return fields + [str(result) == str(original)]


def local_version(ordered):
    from packaging.requirements import InvalidRequirement, Requirement
    if not ordered:
        return str(Requirement("demo==1.0+local").specifier)
    try:
        Requirement("demo>=1.0+local")
    except InvalidRequirement as exc:
        return "local version label" in str(exc).lower() and "==" in str(exc) and "!=" in str(exc)
    return False


def multi_dict(query):
    from boltons.dictutils import OrderedMultiDict
    from boltons.urlutils import QueryParamDict
    return QueryParamDict if query else OrderedMultiDict


def mapping_eq(query):
    values = multi_dict(query)([("x", 2)])
    return [values == {"x": 2}, values == {"x": 3}]


def addlist(query):
    values = multi_dict(query)()
    values.addlist("x", iter([1, 2]))
    return [values.getlist("x"), list(values.items(multi=True))]


functions = {
    "namespace-assignment": [namespace_assignment],
    "prompt-default-label": [lambda: click_prompt(True), lambda: click_prompt(False)],
    "multiple-composite-default": [lambda: click_composite(False), lambda: click_composite(True)],
    "deferred-error-formatting": [lambda: deferred_error(True), lambda: deferred_error(False)],
    "exception-round-trip": [lambda: exception_pickle(True), lambda: exception_pickle(False)],
    "local-version-diagnostic": [lambda: local_version(True), lambda: local_version(False)],
    "mapping-equality": [lambda: mapping_eq(False), lambda: mapping_eq(True)],
    "iterator-addlist": [lambda: addlist(False), lambda: addlist(True)],
}
results = []
for evaluate in functions[sys.argv[1]]:
    try:
        results.append({"actual": evaluate()})
    except Exception as error:
        results.append({"error": type(error).__name__ + ": " + str(error)[:290]})
print("DARC_PUBLIC=" + json.dumps(results))
"""


def run_examples(worker, source: Path, key: str) -> list[dict]:
    command = [
        *worker.command(), "--ro-bind", wsl_path(source), "/work",
        "--ro-bind", wsl_path(worker.dependencies), "/deps", "--setenv", "PYTHONPATH", "/work/src:/work:/deps",
        "/usr/bin/python3", "-B", "-c", PROGRAM, key,
    ]
    observed = []
    try:
        result = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True,
                                encoding="utf-8", errors="replace", timeout=35)
        if result.returncode == 0:
            row = next((line for line in reversed(result.stdout.splitlines()) if line.startswith("DARC_PUBLIC=")), "")
            if row:
                observed = json.loads(row.removeprefix("DARC_PUBLIC="))
    except (subprocess.TimeoutExpired, json.JSONDecodeError):
        observed = []
    examples = EXAMPLES[key]
    if len(observed) != len(examples):
        observed = [{"error": "The public-behavior worker did not return a result."} for _ in examples]
    return [{"example": label, "expected": expected, **result,
             "passed": "actual" in result and result["actual"] == expected}
            for (label, expected), result in zip(examples, observed)]
