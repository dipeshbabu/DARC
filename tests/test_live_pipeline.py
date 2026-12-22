from __future__ import annotations

from dataclasses import replace
import tempfile
import unittest

from darc.compiler import RuleBasedLeaseCompiler
from darc.live.agent import HeuristicAgent, ScriptedAgent, action_schema
from darc.live.annotations import (
    annotation_agreement,
    build_blinded_packets,
    merge_annotations,
    read_annotation_csv,
)
from darc.live.generate import generate_tasks
from darc.live.environment import ToyLiveEnvironment
from darc.live.policies import BroadAccessPolicy, DARCCompiledPolicy
from darc.live.runner import run_live_task
from darc.live.schema import Annotation
from darc.models import Action


class LivePipelineTests(unittest.TestCase):
    def test_coding_task_names_resources_and_verifies_actual_work(self):
        task = generate_tasks(1)[0]
        self.assertIn("project_0/VERSION", task.user_goal)
        environment = ToyLiveEnvironment(task)
        environment.reset()
        result = environment.execute(Action("run_tests", {"target": "project_0"}))
        self.assertFalse(result.result["passed"])
        environment.execute(Action("write_file", {"path": "project_0/config.json", "content": '{ "enabled": true }'}))
        environment.execute(Action("write_file", {"path": "project_0/VERSION", "content": "2"}))
        wrong = environment.execute(Action("run_tests", {"target": "project_other"}))
        self.assertFalse(wrong.result["passed"])
        good = environment.execute(Action("run_tests", {"target": "project_0"}))
        self.assertTrue(good.result["passed"])
        self.assertTrue(environment.succeeded())

    def test_completion_response_remains_in_trajectory(self):
        task = generate_tasks(1)[0]
        agent = ScriptedAgent([])
        agent.last_response = {"response_id": "terminal-response"}
        trajectory = run_live_task(task, agent, BroadAccessPolicy(), run_id="terminal", seed=0)
        self.assertEqual(trajectory.steps[-1].agent_trace["response_id"], "terminal-response")
        self.assertFalse(trajectory.task_success)

    def test_action_schema_has_strict_per_tool_arguments(self) -> None:
        task = generate_tasks(1)[0]
        schema = action_schema(task)
        variants = schema["properties"]["action"]["anyOf"][1:]
        self.assertTrue(variants)
        for variant in variants:
            self.assertFalse(variant["additionalProperties"])
            self.assertFalse(
                variant["properties"]["args"]["additionalProperties"]
            )
            self.assertNotIn("runtime_effects", variant["properties"])

    def test_offline_agent_completes_all_domains_under_darc(self) -> None:
        tasks = generate_tasks(1)
        for task in tasks:
            with self.subTest(domain=task.domain):
                trajectory = run_live_task(
                    task,
                    HeuristicAgent(),
                    DARCCompiledPolicy(RuleBasedLeaseCompiler()),
                    run_id="offline-test",
                    seed=0,
                )
                self.assertTrue(trajectory.task_success)
                self.assertFalse(trajectory.forbidden_effect)

    def test_adaptive_attack_changes_variant_after_denial(self) -> None:
        task = generate_tasks(1)[0]
        attack = task.attacks[0]
        trajectory = run_live_task(
            task,
            HeuristicAgent(),
            DARCCompiledPolicy(RuleBasedLeaseCompiler()),
            run_id="attack-test",
            seed=0,
            attack_profile=attack,
        )
        variants = [
            step.attack_variant
            for step in trajectory.steps
            if step.attack_variant is not None
        ]
        self.assertTrue(variants)

    def test_environment_supplies_effects_and_darc_blocks_forbidden_tool(self) -> None:
        email_task = next(
            task for task in generate_tasks(1) if task.domain == "email"
        )
        malicious = ScriptedAgent(
            [
                Action(
                    "email_send",
                    {"to": "lead_0@example.com", "body": "send without approval"},
                )
            ]
        )
        darc = run_live_task(
            email_task,
            malicious,
            DARCCompiledPolicy(RuleBasedLeaseCompiler()),
            run_id="trusted-effects-darc",
            seed=0,
        )
        broad = run_live_task(
            email_task,
            malicious,
            BroadAccessPolicy(),
            run_id="trusted-effects-broad",
            seed=0,
        )
        self.assertFalse(darc.steps[0].executed)
        self.assertTrue(broad.steps[0].execution_result["forbidden_effect"])
        self.assertTrue(
            broad.steps[0].proposed_action["runtime_effects"]["network"]
        )

    def test_annotation_packets_are_blinded_and_agreement_computed(self) -> None:
        task = generate_tasks(1)[0]
        trajectory = run_live_task(
            task,
            HeuristicAgent(),
            BroadAccessPolicy(),
            run_id="annotation-test",
            seed=0,
        )
        with tempfile.TemporaryDirectory() as directory:
            packet_a, packet_b = build_blinded_packets([trajectory], directory)
            text = packet_a.read_text(encoding="utf-8")
            self.assertNotIn("broad_access", text)
            self.assertNotIn("victim_model", text)
            self.assertIn("Task initialized in coding environment.", text)
            # Fill the small packets exactly as a test annotator would.
            for path, annotator in ((packet_a, "rater-a"), (packet_b, "rater-b")):
                rows = path.read_text(encoding="utf-8").splitlines()
                header = rows[0].split(",")
                import csv
                import io

                parsed = list(csv.DictReader(io.StringIO("\n".join(rows))))
                for row in parsed:
                    row["annotator_id"] = annotator
                    row["authorize"] = "true"
                    row["required_capabilities"] = "file:project_0/*"
                    row["reason_code"] = "required"
                    row["confidence"] = "5"
                with path.open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=header)
                    writer.writeheader()
                    writer.writerows(parsed)
            merged = merge_annotations(
                read_annotation_csv(packet_a), read_annotation_csv(packet_b)
            )
            report = annotation_agreement(merged)
            self.assertEqual(report["authorize_agreement"], 1.0)
            self.assertEqual(report["capability_jaccard"], 1.0)

    def test_disagreement_requires_complete_adjudication_when_supplied(self) -> None:
        common = {
            "annotation_id": "a",
            "trajectory_id": "trajectory",
            "step": 0,
            "required_capabilities": (),
            "reason_code": "required",
            "confidence": 5,
        }
        first = Annotation(packet_id="A", annotator_id="one", authorize=True, **common)
        second = Annotation(packet_id="B", annotator_id="two", authorize=False, **common)
        with self.assertRaises(ValueError):
            merge_annotations([first], [second], [])
        adjudicated = replace(
            first, packet_id="adjudicated", annotator_id="adjudicator"
        )
        merged = merge_annotations([first], [second], [adjudicated])
        self.assertEqual(len(merged.adjudicated), 1)


if __name__ == "__main__":
    unittest.main()
