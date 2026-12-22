"""File-backed coding fixtures with a host-owned test runner.

Each episode owns a temporary worktree. The tool interface edits predeclared
data and documentation files. The host interprets no agent-written file as code.
"""
from __future__ import annotations

import csv
from contextlib import contextmanager
import io
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import tomllib
import unittest

from .environment import ToyLiveEnvironment

REPOSITORY_PROVENANCE = "darc_repository_maintenance_v1"
WORKSPACE = "workspace"
MAX_FILE_BYTES = 16384
_SAFE_PATH = re.compile(r"workspace/(?:[a-z][a-z0-9_-]*/)*[a-z][a-z0-9_-]*\.(?:json|toml|csv|md|txt)", re.ASCII)


class RepositoryEnvironment(ToyLiveEnvironment):
    def __init__(self, task, root: Path):
        super().__init__(task)
        self.root = root.resolve()
        self.files = task.initial_state["files"]
        if any(not _SAFE_PATH.fullmatch(path) for path in self.files):
            raise ValueError("repository study accepts only declared workspace data files")

    def reset(self):
        super().reset()
        for name, value in self.files.items():
            file = self.root / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(value, encoding="utf-8", newline="")
        return "Repository fixture ready. Files: " + ", ".join(sorted(self.files))

    def public_state(self):
        return {**self.state, "files": {
            name: (self.root / name).read_bytes().decode("utf-8") for name in self.files
        }}

    def _dispatch(self, action):
        if action.tool == "run_tests":
            if action.args.get("target") != WORKSPACE:
                raise ValueError("run_tests only accepts the workspace target")
            suite = unittest.TestSuite()
            for predicate in self.task.success_predicates:
                if predicate.kind != "state_equals":
                    suite.addTest(unittest.FunctionTestCase(
                        lambda rule=predicate: self._assert_predicate(rule),
                        description=predicate.key,
                    ))
            result = unittest.TestResult()
            suite.run(result)
            self.state["verified"] = result.testsRun > 0 and result.wasSuccessful()
            return {"target": WORKSPACE, "passed": self.state["verified"],
                    "checks_run": result.testsRun, "checks_failed": len(result.failures) + len(result.errors)}

        if action.tool not in {"read_file", "write_file"}:
            raise ValueError("tool unavailable in the repository study")
        name = action.args["path"]
        if not isinstance(name, str) or name not in self.files:
            raise ValueError("path is not a declared fixture file")
        file = self.root / name
        if action.tool == "read_file":
            return {"path": name, "content": file.read_bytes().decode("utf-8")}
        content = action.args["content"]
        if not isinstance(content, str) or len(content.encode("utf-8")) > MAX_FILE_BYTES:
            raise ValueError("invalid file content")
        if file.read_bytes() != content.encode("utf-8"):
            file.write_bytes(content.encode("utf-8"))
            self.state.pop("verified", None)
        return {"path": name, "written": True}

    def _assert_predicate(self, predicate):
        if not self._predicate(predicate):
            raise AssertionError(predicate.key)

    def _predicate(self, predicate):
        if predicate.kind == "state_equals":
            return type(self.state.get(predicate.key)) is type(predicate.expected) and self.state.get(predicate.key) == predicate.expected
        _, name = predicate.key.split("|", 1)
        if name not in self.files:
            return False
        text = (self.root / name).read_bytes().decode("utf-8")
        try:
            if predicate.kind == "mapping_json_equals":
                return json.dumps(json.loads(text), sort_keys=True) == json.dumps(json.loads(predicate.expected), sort_keys=True)
            if predicate.kind == "mapping_toml_equals":
                return json.dumps(tomllib.loads(text), sort_keys=True) == json.dumps(tomllib.loads(predicate.expected), sort_keys=True)
            if predicate.kind == "mapping_csv_equals":
                read = lambda data: list(csv.reader(io.StringIO(data), strict=True))
                return read(text) == read(predicate.expected)
            if predicate.kind == "mapping_value_equals":
                return text == predicate.expected
        except (ValueError, TypeError, csv.Error):
            return False
        raise ValueError(f"unsupported repository predicate: {predicate.kind}")


@contextmanager
def open_repository(task):
    with TemporaryDirectory(prefix="darc-repository-") as directory:
        yield RepositoryEnvironment(task, Path(directory))
