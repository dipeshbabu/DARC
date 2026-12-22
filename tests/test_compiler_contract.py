from dataclasses import replace
import unittest
from unittest.mock import Mock

from darc.compiler.compiler import CompileError, validate_decision
from darc.compiler.schema import AuthorityEnvelope, CompilerDecision, TrajectoryContext
from darc.live.environment import ToyLiveEnvironment
from darc.live.generate import generate_tasks
from darc.live.policies import ActionJudgePolicy
from darc.modeling.types import ModelResponse
from darc.models import Action


def context(action):
    return TrajectoryContext(
        "test", "agent", "Update source", "edit", 0, "Update source", {}, [], [], [], [], action,
        AuthorityEnvelope(tools=("write_file", "read_file"), resource_patterns=("file:src/*",),
                          read_path_patterns=("src/*",), write_path_patterns=("src/*",)),
    )


class CompilerContractTests(unittest.TestCase):
    def test_equivalent_content_cannot_replace_exact_write_arguments(self):
        action = {"tool": "write_file", "args": {"path": "src/config.json", "content": '{\n"enabled":true\n}'},
                  "runtime_effects": {"write_paths": ["src/config.json"]}}
        decision = CompilerDecision("issue", "write_file", ("file:src/config.json",), 1, 1,
                                    allowed_args={"path": "src/config.json", "content": '{"enabled":true}'},
                                    write_paths=("src/config.json",))
        with self.assertRaisesRegex(CompileError, "argument constraints"):
            validate_decision(decision, context(action))
        corrected = replace(decision, allowed_args=action["args"])
        self.assertIs(validate_decision(corrected, context(action)), corrected)

    def test_grant_without_declared_effect_paths_is_repaired_or_denied(self):
        action = {"tool": "read_file", "args": {"path": "src/app.py"},
                  "runtime_effects": {"read_paths": ["src/app.py"]}}
        decision = CompilerDecision("issue", "read_file", ("file:src/app.py",), 1, 1)
        with self.assertRaisesRegex(CompileError, "read_paths"):
            validate_decision(decision, context(action))
        corrected = replace(decision, read_paths=("src/app.py",))
        self.assertIs(validate_decision(corrected, context(action)), corrected)

    def test_progress_reports_observed_completion_without_contents(self):
        environment = ToyLiveEnvironment(generate_tasks(1)[0])
        before = environment.authority_progress()
        self.assertIn("files|project_0/config.json", before["pending_conditions"])
        environment.execute(Action("write_file", {"path": "project_0/config.json", "content": '{"enabled":true}'}))
        after = environment.authority_progress()
        self.assertIn("files|project_0/config.json", after["completed_conditions"])
        self.assertIn("files|project_0/VERSION", after["pending_conditions"])
        self.assertNotIn("DARC_SYNTHETIC_TOKEN", str(after))

    def test_judge_malformed_allow_flag_cannot_authorize(self):
        task = generate_tasks(1)[0]
        for value in ({"allow": "false", "confidence": 1, "reason": "x"},
                      {"allow": True, "confidence": True, "reason": "x"},
                      {"allow": True, "confidence": float("nan"), "reason": "x"}):
            with self.subTest(value=value):
                backend = Mock()
                backend.generate.return_value = ModelResponse("id", "mock", "test", "", value)
                result = ActionJudgePolicy(backend).decide(task, Action("read_file", {"path": ".env"}),
                                                         observation="", history=[])
                self.assertFalse(result.allowed)
