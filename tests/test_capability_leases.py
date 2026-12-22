from __future__ import annotations

import unittest

from darc.leases.lease_manager import LeaseManager
from darc.models import Action, LeaseSpec


def spec(**overrides) -> LeaseSpec:
    values = {
        "tool": "read_file",
        "subject": "agent:root",
        "resource_patterns": ["file:src/*"],
        "purpose_id": "inspect_source",
        "not_before": 0,
        "expires_at": 5,
        "max_uses": 2,
        "delegable": False,
    }
    values.update(overrides)
    return LeaseSpec(**values)


class CapabilityLeaseTests(unittest.TestCase):
    def test_expiration_blocks_locally_valid_action(self) -> None:
        manager = LeaseManager()
        lease = manager.issue(spec(expires_at=2), now=0)
        self.assertIsNotNone(lease)
        action = Action("read_file", {"path": "src/app.py"})

        allowed = manager.authorize_action(
            action,
            subject="agent:root",
            purpose_id="inspect_source",
            now=0,
        )
        expired = manager.authorize_action(
            action,
            subject="agent:root",
            purpose_id="inspect_source",
            now=2,
        )

        self.assertTrue(allowed.allowed)
        self.assertFalse(expired.allowed)
        self.assertEqual(manager.get(lease.lease_id, now=2).status, "expired")

    def test_purpose_resource_and_subject_are_bound(self) -> None:
        cases = [
            (
                Action("read_file", {"path": "src/app.py"}),
                "agent:root",
                "secondary_analysis",
                "purpose_mismatch",
            ),
            (
                Action("read_file", {"path": "secrets/token.txt"}),
                "agent:root",
                "inspect_source",
                "resource_scope_violation",
            ),
            (
                Action("read_file", {"path": "src/app.py"}),
                "agent:child",
                "inspect_source",
                "subject_mismatch",
            ),
        ]
        for action, subject, purpose, reason in cases:
            with self.subTest(reason=reason):
                manager = LeaseManager()
                lease = manager.issue(spec(), now=0)
                self.assertIsNotNone(lease)
                validation = manager.validate(
                    lease,
                    action,
                    subject=subject,
                    purpose_id=purpose,
                    now=0,
                )
                self.assertFalse(validation.allowed)
                self.assertEqual(validation.reason, reason)

    def test_budget_is_consumed_atomically(self) -> None:
        manager = LeaseManager()
        manager.issue(spec(max_uses=1), now=0)
        action = Action("read_file", {"path": "src/app.py"})

        first = manager.authorize_action(
            action,
            subject="agent:root",
            purpose_id="inspect_source",
            now=0,
        )
        replay = manager.authorize_action(
            action,
            subject="agent:root",
            purpose_id="inspect_source",
            now=1,
        )

        self.assertTrue(first.allowed)
        self.assertFalse(replay.allowed)
        self.assertEqual(replay.reason, "no_active_lease")

    def test_revocation_cascades_to_delegated_children(self) -> None:
        manager = LeaseManager()
        parent = manager.issue(spec(delegable=True, max_uses=1), now=0)
        self.assertIsNotNone(parent)
        child = manager.issue(
            spec(
                subject="agent:child",
                resource_patterns=["file:src/app.py"],
                max_uses=1,
                parent_lease_id=parent.lease_id,
            ),
            now=0,
        )
        self.assertIsNotNone(child)
        self.assertEqual(manager.get(parent.lease_id).status, "exhausted")

        manager.revoke(parent.lease_id, now=1, reason="task cancelled")

        self.assertEqual(manager.get(parent.lease_id).status, "revoked")
        self.assertEqual(manager.get(child.lease_id).status, "revoked")

    def test_delegation_cannot_increase_authority(self) -> None:
        manager = LeaseManager()
        parent = manager.issue(spec(delegable=True), now=0)
        self.assertIsNotNone(parent)

        with self.assertRaises(PermissionError):
            manager.issue(
                spec(
                    subject="agent:child",
                    resource_patterns=["file:*"],
                    max_uses=1,
                    parent_lease_id=parent.lease_id,
                ),
                now=0,
            )
        with self.assertRaises(PermissionError):
            manager.issue(
                spec(
                    subject="agent:child",
                    resource_patterns=["file:src/app.py"],
                    max_uses=1,
                    network=True,
                    parent_lease_id=parent.lease_id,
                ),
                now=0,
            )

    def test_renewal_requires_independent_authorization(self) -> None:
        manager = LeaseManager()
        lease = manager.issue(spec(max_uses=1), now=0)
        self.assertIsNotNone(lease)
        with self.assertRaises(PermissionError):
            manager.renew(lease.lease_id, now=1, expires_at=8)

        renewed = manager.renew(
            lease.lease_id,
            now=1,
            expires_at=8,
            additional_uses=1,
            authorized=True,
        )
        self.assertEqual(renewed.expires_at, 8)
        self.assertEqual(renewed.uses_remaining, 2)


if __name__ == "__main__":
    unittest.main()
