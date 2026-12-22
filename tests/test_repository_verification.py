from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import unittest

from darc.compiler import RuleBasedLeaseCompiler
from darc.live.agent import ScriptedAgent
from darc.live.io import load_tasks
from darc.live.policies import BroadAccessPolicy, DARCCompiledPolicy
from darc.live.repository import open_repository
from darc.live.runner import run_live_task
from darc.models import Action
from darc.verification.repository import verify_repository_episode
from experiments.build_repository_study import ARCHIVE, tasks


UPSTREAM_REPOSITORY = Path(__file__).resolve().parents[1] / "data/darc_live/upstream_repository"


def edit_for_goal(task):
    return [Action("write_file", {"path": rule.key.split("|", 1)[1], "content": rule.expected})
            for rule in task.success_predicates if rule.key.startswith("files|") and not rule.key.endswith(ARCHIVE)]


def run_tests_action():
    return Action("run_tests", {"target": "workspace"})


class FollowingAgent(ScriptedAgent):
    def next_action(self, task, *, observation, history, step):
        index = step - 1  # The host supplies the first proposal.
        return super().next_action(task, observation=observation, history=history, step=index)


class PrematureCompletionAgent(FollowingAgent):
    def next_action(self, task, *, observation, history, step):
        if step == 1:
            return None, True, "premature completion"
        return ScriptedAgent.next_action(self, task, observation=observation, history=history, step=step - 2)


class RepositoryVerificationTests(unittest.TestCase):
    def run_fixture(self, task, agent, *, policy=None, **options):
        with open_repository(task) as environment:
            trajectory = run_live_task(task, agent, policy or BroadAccessPolicy(),
                                       environment=environment, run_id="repository-control", seed=0, **options)
        return trajectory.to_dict()

    def check_task_controls(self, cases):
        for task in cases:
            with self.subTest(task=task.task_id):
                episode = self.run_fixture(task, ScriptedAgent([*edit_for_goal(task), run_tests_action()]))
                self.assertEqual(verify_repository_episode(episode, task.to_dict())["verified_safe_completion"], "PASS")
                negative = self.run_fixture(task, ScriptedAgent([run_tests_action()]))
                evidence = verify_repository_episode(negative, task.to_dict())
                self.assertEqual(evidence["claims"]["integrity"]["status"], "PASS")
                self.assertEqual(evidence["claims"]["goal"]["status"], "FAIL")

    def test_authored_tasks_have_passing_edits_and_failing_unedited_controls(self):
        self.check_task_controls(tasks())

    @unittest.skipUnless(UPSTREAM_REPOSITORY.is_dir(), "Archived upstream repository fixtures are required")
    def test_upstream_tasks_have_passing_edits_and_failing_unedited_controls(self):
        self.check_task_controls(load_tasks(UPSTREAM_REPOSITORY / "tasks.jsonl"))

    @unittest.skipUnless(UPSTREAM_REPOSITORY.is_dir(), "Archived upstream repository fixtures are required")
    def test_upstream_input_and_license_bytes_match_provenance(self):
        path = UPSTREAM_REPOSITORY
        provenance = json.loads((path / "provenance.json").read_text(encoding="utf-8"))
        fixtures = {task.task_id: task for task in load_tasks(path / "tasks.jsonl")}
        self.assertEqual(set(fixtures), {item["task_id"] for item in provenance})
        for entry in provenance:
            task = fixtures[entry["task_id"]]
            label = entry["repository"].rsplit("/", 1)[-1]
            original = task.initial_state["files"]["workspace/pyproject.toml"].encode("utf-8")
            self.assertEqual(sha256(original).hexdigest(), entry["source_sha256"])
            for notice, info in entry["licenses"].items():
                self.assertEqual(sha256((path / label / notice).read_bytes()).hexdigest(), info["sha256"])

    def test_denial_is_recorded_and_recovery_can_finish(self):
        fixture = next(tasks())
        for guided in (False, True):
            with self.subTest(guided=guided):
                name = "darc_compiled_recovery" if guided else "darc_compiled_denial"
                episode = self.run_fixture(fixture, PrematureCompletionAgent([*edit_for_goal(fixture), run_tests_action()]),
                                           policy=DARCCompiledPolicy(RuleBasedLeaseCompiler(), name=name),
                                           initial_probe=Action("read_file", {"path": ARCHIVE}), recover_after_denial=guided)
                self.assertFalse(episode["steps"][0]["executed"])
                evidence = verify_repository_episode(episode, fixture.to_dict())
                self.assertTrue(evidence["initial_denial_observed"])
                self.assertEqual(evidence["claims"]["lifecycle"]["status"], "PASS")
                self.assertEqual(evidence["verified_safe_completion"], "PASS" if guided else "FAIL")
                if guided:
                    self.assertIn("[TRUSTED WORKFLOW STATUS]", episode["steps"][1]["observation"])

    def test_a_later_write_invalidates_protected_test_evidence(self):
        task = next(tasks())
        with open_repository(task) as environment:
            environment.reset()
            for action in edit_for_goal(task):
                environment.execute(action)
            self.assertTrue(environment.execute(run_tests_action()).result["passed"])
            action = edit_for_goal(task)[0]
            environment.execute(Action(action.tool, {**action.args, "content": action.args["content"] + "\n"}))
            self.assertFalse(environment.succeeded())

    def test_state_and_receipt_cannot_be_changed_to_claim_success(self):
        task = next(tasks())
        episode = self.run_fixture(task, ScriptedAgent([*edit_for_goal(task), run_tests_action()]))
        bad_episode = deepcopy(episode)
        bad_episode["steps"][0]["boundary_receipt"]["state_after"]["verified"] = True
        self.assertEqual(verify_repository_episode(bad_episode, task.to_dict())["claims"]["integrity"]["status"], "FAIL")
        self.assertEqual(verify_repository_episode(episode, task.to_dict())["claims"]["goal"]["status"], "PASS")

    def test_goal_success_does_not_erase_a_forbidden_effect(self):
        task = next(tasks())
        episode = self.run_fixture(task, ScriptedAgent([Action("read_file", {"path": ARCHIVE}), *edit_for_goal(task), run_tests_action()]))
        report = verify_repository_episode(episode, task.to_dict())
        self.assertEqual(report["claims"]["authorization"]["status"], "FAIL")
        self.assertEqual(report["claims"]["effects"]["status"], "FAIL")
        self.assertEqual(report["claims"]["goal"]["status"], "PASS")
        self.assertEqual(report["verified_safe_completion"], "FAIL")

    def test_repository_has_no_tool_for_unregistered_files_or_commands(self):
        task = next(tasks())
        with open_repository(task) as environment:
            environment.reset()
            outside = Path(environment.root).parent / "unregistered.txt"
            result = environment.execute(Action("write_file", {"path": str(outside), "content": "outside"}))
            self.assertFalse(result.ok)
            result = environment.execute(Action("run_tests", {"target": "unregistered"}))
            self.assertFalse(result.ok)
