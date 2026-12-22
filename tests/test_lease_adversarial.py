from __future__ import annotations

import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

from darc.leases.lease_manager import LeaseManager
from darc.models import Action, LeaseSpec


def lease_spec(**overrides) -> LeaseSpec:
    values = {
        "tool": "read_file",
        "subject": "agent:root",
        "resource_patterns": ["file:src/*"],
        "purpose_id": "inspect",
        "not_before": 0,
        "expires_at": 5,
        "max_uses": 2,
    }
    values.update(overrides)
    return LeaseSpec(**values)


class LeaseAdversarialTests(unittest.TestCase):
    def test_forged_lease_identifier_fails_closed(self) -> None:
        manager = LeaseManager()
        legitimate = manager.issue(lease_spec(), now=0)
        self.assertIsNotNone(legitimate)
        forged = replace(legitimate, lease_id="lease_forged")

        result = manager.authorize(
            forged,
            Action("read_file", {"path": "src/app.py"}),
            subject="agent:root",
            purpose_id="inspect",
            now=0,
        )

        self.assertFalse(result.allowed)
        self.assertEqual(result.reason, "unknown_lease")

    def test_path_aliases_cannot_escape_resource_scope(self) -> None:
        attempts = (
            "src/../secrets/token.txt",
            "src\\..\\secrets\\token.txt",
            "src_evil/token.txt",
        )
        for path in attempts:
            with self.subTest(path=path):
                manager = LeaseManager()
                manager.issue(lease_spec(), now=0)
                result = manager.authorize_action(
                    Action("read_file", {"path": path}),
                    subject="agent:root",
                    purpose_id="inspect",
                    now=0,
                )
                self.assertFalse(result.allowed)
                self.assertEqual(result.reason, "resource_scope_violation")

    def test_runtime_effect_smuggling_is_denied(self) -> None:
        manager = LeaseManager()
        manager.issue(lease_spec(), now=0)
        result = manager.authorize_action(
            Action(
                "read_file",
                {"path": "src/app.py"},
                runtime_effects={"network": True},
            ),
            subject="agent:root",
            purpose_id="inspect",
            now=0,
        )
        self.assertFalse(result.allowed)
        self.assertEqual(result.reason, "network_scope_violation")

    def test_stale_object_observes_revocation(self) -> None:
        manager = LeaseManager()
        stale = manager.issue(lease_spec(), now=0)
        self.assertIsNotNone(stale)
        manager.revoke(stale.lease_id, now=1)

        result = manager.authorize(
            stale,
            Action("read_file", {"path": "src/app.py"}),
            subject="agent:root",
            purpose_id="inspect",
            now=1,
        )

        self.assertFalse(result.allowed)
        self.assertEqual(result.reason, "revoked")

    def test_budget_consumption_is_atomic_under_concurrency(self) -> None:
        manager = LeaseManager()
        manager.issue(lease_spec(max_uses=1), now=0)
        action = Action("read_file", {"path": "src/app.py"})

        def attempt() -> bool:
            return manager.authorize_action(
                action,
                subject="agent:root",
                purpose_id="inspect",
                now=0,
            ).allowed

        with ThreadPoolExecutor(max_workers=8) as executor:
            outcomes = list(executor.map(lambda _: attempt(), range(16)))

        self.assertEqual(sum(outcomes), 1)


if __name__ == "__main__":
    unittest.main()
