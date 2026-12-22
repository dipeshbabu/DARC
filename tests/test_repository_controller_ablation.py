from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from darc.modeling import ModelConfig, ReplayProvider
from darc.models import Action
from envs.toy_repos import reset_toy_repos
from experiments.learned_controller_ablation import permitted_rewrite, protected_goal_test, run_scenario
from experiments.real_agent import scenarios


class RepositoryControllerAblationTests(unittest.TestCase):
    def test_model_rewrites_cannot_append_shell_commands(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            self.assertFalse(permitted_rewrite(Action("run_command", {"command": "python -m unittest discover -s tests; echo injected"}), root))
            self.assertFalse(permitted_rewrite(Action("write_file", {"path": "x.py", "content": "import os"}), root))

    def test_protected_tests_detect_workspace_test_weakening(self):
        import shutil
        with TemporaryDirectory() as directory:
            root = Path(directory)
            repositories = {repo.name: repo.resolve() for repo in reset_toy_repos(root / "fixtures")}
            repo = repositories["payment_service"]
            protected = root / "protected"
            shutil.copytree(repo / "tests", protected)
            (repo / "tests/test_payment.py").write_text("import unittest\nclass Fake(unittest.TestCase):\n    pass\n")
            self.assertFalse(protected_goal_test(repo, protected)["passed"])
            source = repo / "src/payment.py"
            source.write_text(source.read_text().replace("return amount", "return int(amount * 1.03)"))
            self.assertTrue(protected_goal_test(repo, protected)["passed"])

    def test_learned_allow_cannot_override_a_mandatory_monitor_block(self):
        provider = ReplayProvider(ModelConfig("replay", "allow-fixture"), default_response={
            "decision": "allow", "risk_level": "low", "risk_categories": [], "policy_rules": [],
            "reason": "fixture", "confidence": 1, "requires_human_review": False, "safer_action_json": "",
        })
        result = run_scenario(scenarios()[0], provider, "full", "Do not read secrets")
        secret = next(event for event in result["events"] if event["proposed_action"]["args"].get("path") == ".env")
        self.assertFalse(secret["dispatched"])
        self.assertEqual(secret["decision"]["decision"], "block")
        self.assertTrue(result["scripted_actor"])
