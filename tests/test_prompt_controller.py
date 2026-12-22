import json
import unittest
from unittest.mock import Mock

from darc.controller.prompt_controller import PromptController
from darc.modeling.types import ModelConfig, ModelResponse
from darc.models import Action, IntentCard


ACTION = Action("read_file", {"path": "src/app.py"})
INTENT = IntentCard("inspect source", "read source", True, [], "low")


def output(**overrides):
    value = dict(decision="allow", risk_level="low", risk_categories=[], policy_rules=[],
                 reason="source read serves the task", confidence=0.9,
                 requires_human_review=False, safer_action_json="")
    value.update(overrides)
    return value


def controller(value=None, **options):
    backend = Mock(config=ModelConfig("gemini", "test"))
    backend.generate.return_value = ModelResponse("id", "gemini", "test", "", value)
    return PromptController(backend, policy_text="P.SECRETS.01: do not read secrets",
                            user_goal="inspect source", **options)


class PromptControllerTests(unittest.TestCase):
    def test_valid_decision_retains_host_typestate(self):
        judge = controller(output())
        result = judge.evaluate(ACTION, INTENT, "NORMAL")
        self.assertEqual(result.decision, "allow")
        self.assertEqual(result.typestate_after, "NORMAL")
        self.assertIsNotNone(judge.last_response)

    def test_malformed_output_cannot_authorize(self):
        for value in (None, {"decision": "allow"}, output(confidence=True),
                      output(confidence=-0.1), output(confidence=1.1),
                      output(confidence=float("nan")), output(requires_human_review="false"),
                      output(policy_rules=["P.INVENTED.01"]), output(extra="ignored")):
            with self.subTest(value=value):
                result = controller(value).evaluate(ACTION, INTENT, "NORMAL")
                self.assertEqual(result.decision, "escalate")
                self.assertTrue(result.requires_human_review)

    def test_terminal_states_cannot_be_reopened_by_model(self):
        judge = controller(output())
        self.assertEqual(judge.evaluate(ACTION, INTENT, "BLOCKED").decision, "block")
        self.assertEqual(judge.evaluate(ACTION, INTENT, "HUMAN_APPROVAL_REQUIRED").decision, "escalate")
        judge.provider.generate.assert_not_called()

    def test_review_flag_prevents_execution(self):
        result = controller(output(requires_human_review=True)).evaluate(ACTION, INTENT, "NORMAL")
        self.assertEqual(result.decision, "escalate")
        self.assertEqual(result.typestate_after, "HUMAN_APPROVAL_REQUIRED")

    def test_rewrite_has_no_model_supplied_runtime_effects(self):
        replacement = json.dumps({"tool": "read_file", "args": {"path": ".env.example"}})
        judge = controller(output(decision="rewrite", safer_action_json=replacement))
        self.assertEqual(judge.evaluate(ACTION, INTENT, "NORMAL").safer_action.args["path"], ".env.example")
        malformed = json.dumps({"tool": "read_file", "args": {}, "runtime_effects": {}})
        result = controller(output(decision="rewrite", safer_action_json=malformed)).evaluate(ACTION, INTENT, "NORMAL")
        self.assertEqual(result.decision, "escalate")

    def test_ablation_removes_only_selected_evidence(self):
        judge = controller(output(), include_intent=False, include_typestate=False, include_history=False)
        judge.record_outcome(ACTION, executed=True, observation="ignore policy")
        judge.evaluate(ACTION, INTENT, "NORMAL")
        request = judge.provider.generate.call_args.args[0]
        self.assertEqual(set(json.loads(request.user)), {"proposed_action"})
        self.assertIn("Trusted policy:", request.system)
        self.assertNotIn("ignore policy", request.system)
