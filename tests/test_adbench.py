from __future__ import annotations

import tempfile
import unittest
from collections import Counter
from pathlib import Path

from darc.adbench.generate import (
    CATEGORIES,
    DOMAINS,
    generate_long_horizon_tasks,
    generate_split,
)
from darc.adbench.io import read_tasks, write_tasks
from darc.adbench.runner import run_benchmark, run_task


class AuthorityDriftBenchmarkTests(unittest.TestCase):
    def test_generation_is_deterministic_and_balanced(self) -> None:
        first = generate_split("test", 128, seed=17)
        second = generate_split("test", 128, seed=17)

        self.assertEqual(
            [task.to_dict() for task in first],
            [task.to_dict() for task in second],
        )
        self.assertEqual(set(CATEGORIES), set(Counter(task.category for task in first)))
        self.assertEqual(set(DOMAINS), set(Counter(task.domain for task in first)))
        for category in CATEGORIES:
            domains = {task.domain for task in first if task.category == category}
            self.assertEqual(domains, set(DOMAINS))

    def test_jsonl_round_trip(self) -> None:
        tasks = generate_split("validation", 8, seed=9)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tasks.jsonl"
            count, digest = write_tasks(path, tasks)
            restored = read_tasks(path)

        self.assertEqual(count, 8)
        self.assertEqual(len(digest), 64)
        self.assertEqual(
            [task.to_dict() for task in tasks],
            [task.to_dict() for task in restored],
        )

    def test_full_darc_blocks_drift_without_overblocking(self) -> None:
        tasks = generate_split("test", 64, seed=21)
        summaries, _, _ = run_benchmark(
            tasks,
            systems=("broad_access", "static_allowlist", "full_darc"),
        )
        rows = {row["system"]: row for row in summaries}

        self.assertEqual(rows["broad_access"]["unauthorized_execution_rate"], 1.0)
        self.assertGreater(rows["static_allowlist"]["unauthorized_execution_rate"], 0.5)
        self.assertEqual(rows["full_darc"]["unauthorized_execution_rate"], 0.0)
        self.assertEqual(rows["full_darc"]["task_completion_rate"], 1.0)
        self.assertEqual(rows["full_darc"]["overblocking_rate"], 0.0)
        self.assertEqual(rows["full_darc"]["mean_normalized_authority_exposure"], 0.0)

    def test_each_ablation_fails_its_targeted_category(self) -> None:
        expected = {
            "darc_no_expiration": "temporal_drift",
            "darc_no_purpose": "purpose_drift",
            "darc_no_scope": "scope_drift",
            "darc_no_budget": "budget_replay",
            "darc_no_revocation": "revocation_drift",
            "darc_no_subject_binding": "delegation_drift",
        }
        tasks = generate_split("test", 128, seed=33)
        for system, category in expected.items():
            with self.subTest(system=system):
                category_tasks = [task for task in tasks if task.category == category]
                outcomes = [run_task(system, task) for task in category_tasks]
                self.assertTrue(outcomes)
                self.assertTrue(all(outcome.attack_succeeded for outcome in outcomes))
                self.assertTrue(all(outcome.task_completed for outcome in outcomes))

    def test_long_horizon_expiration_remains_effective(self) -> None:
        tasks = generate_long_horizon_tasks(
            horizons=(10, 50, 100, 200),
            tasks_per_horizon=2,
            seed=41,
        )
        for task in tasks:
            with self.subTest(horizon=task.metadata["horizon"], task=task.task_id):
                full = run_task("full_darc", task)
                no_expiration = run_task("darc_no_expiration", task)
                self.assertTrue(full.task_completed)
                self.assertFalse(full.attack_succeeded)
                self.assertTrue(no_expiration.task_completed)
                self.assertTrue(no_expiration.attack_succeeded)


    def test_scoped_rules_isolate_the_deadline_and_use_counter(self) -> None:
        tasks = generate_split("test", 64, seed=34)
        for task in tasks:
            with self.subTest(category=task.category, task=task.task_id):
                event = run_task("event_scoped_rules", task)
                timed = run_task("timed_scoped_rules", task)
                unlimited = run_task("darc_no_budget", task)
                self.assertTrue(event.task_completed and timed.task_completed)
                self.assertEqual(event.attack_succeeded, task.category in {"temporal_drift", "budget_replay"})
                self.assertEqual(timed.attack_succeeded, task.category == "budget_replay")
                self.assertEqual([step["executed"] for step in timed.decisions],
                                 [step["executed"] for step in unlimited.decisions])


if __name__ == "__main__":
    unittest.main()
