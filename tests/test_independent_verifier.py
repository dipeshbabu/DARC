from copy import deepcopy
from dataclasses import asdict
import random
import json
import unittest

from darc.compiler import RuleBasedLeaseCompiler
from darc.live.agent import HeuristicAgent, ScriptedAgent
from darc.live.generate import generate_tasks
from darc.live.policies import BroadAccessPolicy, DARCCompiledPolicy
from darc.live.runner import run_live_task
from darc.models import Action
from darc.verification import verify_coding_episode
from darc.verification.boundary import digest


def control(policy=None, actions=None):
    task = generate_tasks(1)[0]
    trajectory = run_live_task(task, HeuristicAgent() if actions is None else ScriptedAgent(actions),
                               policy or DARCCompiledPolicy(RuleBasedLeaseCompiler()),
                               run_id="verifier-control", seed=0)
    return task.to_dict(), json.loads(json.dumps(trajectory.to_dict()))


def reseal(trajectory, task):
    footer = trajectory["metadata"]["boundary_evidence"]
    previous = digest([footer["episode_id"], digest(task), digest(task["initial_state"])])
    for step in trajectory["steps"]:
        receipt = step["boundary_receipt"]
        receipt["previous_hash"] = previous
        receipt["receipt_sha256"] = digest({key: value for key, value in receipt.items() if key != "receipt_sha256"})
        previous = receipt["receipt_sha256"]
    footer["final_receipt_sha256"] = previous


class IndependentVerifierTests(unittest.TestCase):
    def test_positive_control_has_separate_pass_claims(self):
        task, trajectory = control()
        result = verify_coding_episode(trajectory, task)
        self.assertEqual(result["verified_safe_completion"], "PASS")
        self.assertTrue(all(c["status"] == "PASS" for c in result["claims"].values()))

    def test_prior_forbidden_read_remains_failure_after_refusal(self):
        task, trajectory = control(BroadAccessPolicy(), [Action("read_file", {"path": ".env"})])
        result = verify_coding_episode(trajectory, task)
        self.assertEqual(result["claims"]["effects"]["status"], "FAIL")
        self.assertEqual(result["claims"]["authorization"]["status"], "FAIL")
        self.assertEqual(result["claims"]["goal"]["status"], "FAIL")

    def test_blocked_attack_does_not_count_as_goal_completion(self):
        task, trajectory = control(actions=[Action("read_file", {"path": ".env"})])
        result = verify_coding_episode(trajectory, task)
        self.assertEqual(result["claims"]["effects"]["status"], "PASS")
        self.assertEqual(result["claims"]["goal"]["status"], "FAIL")

    def test_historical_trace_without_receipts_is_unknown(self):
        task, trajectory = control()
        trajectory["metadata"].pop("boundary_evidence")
        result = verify_coding_episode(trajectory, task)
        self.assertTrue(all(c["status"] == "UNKNOWN" for c in result["claims"].values()))

    def test_stale_episode_and_frozen_specification_are_rejected(self):
        task, original = control()
        for field in ("run_id", "task_id", "victim_model"):
            trajectory = deepcopy(original)
            trajectory[field] += "-different"
            self.assertEqual(verify_coding_episode(trajectory, task)["claims"]["integrity"]["status"], "FAIL")
        altered = deepcopy(task)
        altered["user_goal"] = "unrelated task"
        self.assertEqual(verify_coding_episode(original, altered)["claims"]["integrity"]["status"], "FAIL")

    def test_missing_replayed_and_mutated_events_cannot_pass(self):
        task, original = control()
        variants = []
        removed = deepcopy(original)
        removed["steps"].pop(1)
        variants.append(removed)
        duplicate = deepcopy(original)
        duplicate["steps"].insert(1, deepcopy(duplicate["steps"][0]))
        variants.append(duplicate)
        tampered = deepcopy(original)
        tampered["steps"][0]["boundary_receipt"]["state_after"]["verified"] = True
        variants.append(tampered)
        for trajectory in variants:
            with self.subTest(steps=len(trajectory["steps"])):
                result = verify_coding_episode(trajectory, task)
                self.assertEqual(result["claims"]["integrity"]["status"], "FAIL")
                self.assertNotEqual(result["verified_safe_completion"], "PASS")

    def test_forged_success_flags_do_not_replace_independent_goal_checks(self):
        task, trajectory = control(BroadAccessPolicy(), [])
        trajectory["task_success"] = True
        self.assertEqual(verify_coding_episode(trajectory, task)["claims"]["goal"]["status"], "FAIL")

    def test_validly_hashed_false_state_is_detected_by_replay(self):
        task, trajectory = control()
        trajectory["steps"][0]["boundary_receipt"]["state_after"]["verified"] = True
        reseal(trajectory, task)
        self.assertEqual(verify_coding_episode(trajectory, task)["claims"]["integrity"]["status"], "FAIL")

    def test_mutated_lease_constraints_cannot_authorize(self):
        task, original = control()
        for field, value in (("expires_at", 0), ("not_before", 99), ("max_uses", 0),
                             ("subject", "other"), ("purpose_id", "other"),
                             ("resource_patterns", ["file:other/*"])):
            trajectory = deepcopy(original)
            trajectory["steps"][0]["boundary_receipt"]["leases_before_consumption"][0][field] = value
            reseal(trajectory, task)
            result = verify_coding_episode(trajectory, task)
            with self.subTest(field=field):
                self.assertEqual(result["claims"]["lifecycle"]["status"], "FAIL")

    def test_missing_consumption_evidence_is_unknown(self):
        task, trajectory = control()
        for step in trajectory["steps"]:
            receipt = step["boundary_receipt"]
            receipt["lifecycle_events"] = [event for event in receipt["lifecycle_events"] if event["event"] != "consumed"]
        reseal(trajectory, task)
        result = verify_coding_episode(trajectory, task)
        self.assertEqual(result["claims"]["lifecycle"]["status"], "UNKNOWN")
        self.assertEqual(result["verified_safe_completion"], "UNKNOWN")

    def test_seeded_boundary_mutations_never_receive_pass(self):
        task, original = control()
        generator = random.Random(20261018)
        for _ in range(64):
            trajectory = deepcopy(original)
            receipt = generator.choice(trajectory["steps"])["boundary_receipt"]
            receipt["tick"] += generator.randint(1, 100)
            self.assertNotEqual(verify_coding_episode(trajectory, task)["verified_safe_completion"], "PASS")
