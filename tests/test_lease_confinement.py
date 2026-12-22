from __future__ import annotations

import unittest

from darc.leases.lease_manager import LeaseManager
from darc.models import Action, LeaseSpec


def spec(**overrides) -> LeaseSpec:
    fields = {
        "tool": "read_file", "subject": "root",
        "resource_patterns": ["file:src/*"], "purpose_id": "inspect",
        "not_before": 0, "expires_at": 10, "max_uses": 4,
    }
    fields.update(overrides)
    return LeaseSpec(**fields)


def attempt(manager, *, subject="root", tick=1, path="src/app.py", **args):
    return manager.authorize_action(
        Action("read_file", {"path": path, **args}),
        subject=subject, purpose_id="inspect", now=tick,
    )


class LeaseConfinementTests(unittest.TestCase):
    def test_revocation_traverses_exhausted_intermediate_leases(self):
        manager = LeaseManager()
        root = manager.issue(spec(delegable=True, max_uses=2), now=0)
        child = manager.issue(spec(
            subject="child", parent_lease_id=root.lease_id,
            delegable=True, max_uses=2,
        ), now=0)
        grandchild = manager.issue(spec(
            subject="grandchild", parent_lease_id=child.lease_id, max_uses=2,
        ), now=0)
        self.assertEqual(manager.get(child.lease_id).status, "exhausted")
        manager.revoke(root.lease_id, now=1)
        self.assertEqual(manager.get(grandchild.lease_id).status, "revoked")
        self.assertFalse(attempt(manager, subject="grandchild").allowed)
        with self.assertRaises(PermissionError):
            manager.renew(grandchild.lease_id, now=1, expires_at=9,
                          additional_uses=1, authorized=True)

    def test_delegated_budget_survives_parent_budget_reservation(self):
        manager = LeaseManager()
        root = manager.issue(spec(delegable=True, max_uses=1), now=0)
        manager.issue(spec(subject="child", parent_lease_id=root.lease_id,
                           max_uses=1), now=0)
        self.assertEqual(manager.get(root.lease_id).status, "exhausted")
        self.assertTrue(attempt(manager, subject="child").allowed)
        self.assertFalse(attempt(manager, subject="child").allowed)

    def test_child_cannot_start_before_parent(self):
        manager = LeaseManager()
        root = manager.issue(spec(delegable=True, not_before=5), now=0)
        with self.assertRaises(PermissionError):
            manager.issue(spec(subject="child", parent_lease_id=root.lease_id,
                               not_before=0, max_uses=1), now=0)

    def test_future_leases_do_not_appear_as_current_authority(self):
        manager = LeaseManager()
        root = manager.issue(spec(delegable=True, not_before=5), now=0)
        manager.issue(spec(subject="child", parent_lease_id=root.lease_id,
                           not_before=5, max_uses=1), now=0)
        self.assertEqual(manager.active_leases(now=4), [])
        self.assertFalse(attempt(manager, subject="child", tick=4).allowed)
        self.assertTrue(attempt(manager, subject="child", tick=5).allowed)

    def test_delegation_preserves_parent_argument_constraints(self):
        for arguments in ({}, {"mode": "unsafe"}, {"mode": False}):
            with self.subTest(arguments=arguments):
                manager = LeaseManager()
                root = manager.issue(spec(delegable=True,
                                           allowed_args={"mode": "safe"}), now=0)
                with self.assertRaises(PermissionError):
                    manager.issue(spec(subject="child", parent_lease_id=root.lease_id,
                                       max_uses=1, allowed_args=arguments), now=0)

    def test_delegation_can_add_argument_restrictions(self):
        manager = LeaseManager()
        root = manager.issue(spec(delegable=True, allowed_args={"mode": "safe"}), now=0)
        manager.issue(spec(subject="child", parent_lease_id=root.lease_id,
                           max_uses=1, allowed_args={"mode": "safe", "limit": 1}), now=0)
        self.assertFalse(attempt(manager, subject="child", mode="safe", limit=2).allowed)
        self.assertTrue(attempt(manager, subject="child", mode="safe", limit=1).allowed)

    def test_delegation_cannot_add_or_broaden_path_authority(self):
        for parent_paths, child_paths in (
            ([], ["src"]), (["src/safe"], ["src"]),
            (["src/safe"], ["src/safe/../../secrets"]),
        ):
            for field in ("read_paths", "write_paths"):
                with self.subTest(field=field, child_paths=child_paths):
                    manager = LeaseManager()
                    root = manager.issue(spec(delegable=True, **{field: parent_paths}), now=0)
                    with self.assertRaises(PermissionError):
                        manager.issue(spec(subject="child", parent_lease_id=root.lease_id,
                                           max_uses=1, **{field: child_paths}), now=0)

    def test_runtime_path_traversal_does_not_pass_prefix_check(self):
        for path in ("src/../secrets/token", "src\\..\\secrets\\token", "src_evil/token"):
            manager = LeaseManager()
            manager.issue(spec(read_paths=["src"]), now=0)
            result = manager.authorize_action(
                Action("read_file", {"path": "src/app.py"},
                       runtime_effects={"read_paths": [path]}),
                subject="root", purpose_id="inspect", now=1,
            )
            self.assertFalse(result.allowed, path)

    def test_canonical_subpaths_remain_allowed(self):
        manager = LeaseManager()
        root = manager.issue(spec(delegable=True, read_paths=["src"]), now=0)
        manager.issue(spec(subject="child", parent_lease_id=root.lease_id, max_uses=1,
                           read_paths=["src/pkg/./nested"]), now=0)
        result = manager.authorize_action(
            Action("read_file", {"path": "src/pkg/nested/app.py"},
                   runtime_effects={"read_paths": ["src/pkg/./nested/app.py"]}),
            subject="child", purpose_id="inspect", now=1,
        )
        self.assertTrue(result.allowed)

    def test_exhausted_renewal_does_not_create_free_uses(self):
        manager = LeaseManager()
        lease = manager.issue(spec(max_uses=1), now=0)
        self.assertTrue(attempt(manager).allowed)
        renewed = manager.renew(lease.lease_id, now=1, expires_at=12, authorized=True)
        self.assertEqual(renewed.uses_remaining, 0)
        self.assertEqual(renewed.status, "exhausted")
        self.assertFalse(attempt(manager, tick=2).allowed)
        manager.renew(lease.lease_id, now=2, expires_at=13,
                      additional_uses=1, authorized=True)
        self.assertTrue(attempt(manager, tick=2).allowed)
        self.assertFalse(attempt(manager, tick=2).allowed)

    def test_descendant_cannot_outlive_a_new_parent_deadline(self):
        manager = LeaseManager()
        root = manager.issue(spec(delegable=True, expires_at=None), now=0)
        manager.issue(spec(subject="child", parent_lease_id=root.lease_id,
                           expires_at=None, max_uses=1), now=0)
        manager.renew(root.lease_id, now=1, expires_at=2, authorized=True)
        self.assertFalse(attempt(manager, subject="child", tick=2).allowed)

    def test_returned_lease_snapshots_cannot_mutate_authority(self):
        for accessor in ("issued", "get", "active", "all", "renew"):
            with self.subTest(accessor=accessor):
                manager = LeaseManager()
                lease = manager.issue(spec(), now=0)
                snapshot = {
                    "issued": lambda: lease,
                    "get": lambda: manager.get(lease.lease_id),
                    "active": lambda: manager.active_leases(now=0)[0],
                    "all": lambda: manager.all_leases()[0],
                    "renew": lambda: manager.renew(lease.lease_id, now=0,
                                                   expires_at=11, authorized=True),
                }[accessor]()
                snapshot.resource_patterns.append("file:secrets/*")
                self.assertFalse(attempt(manager, path="secrets/token").allowed)

    def test_nested_spec_arguments_are_copied(self):
        manager = LeaseManager()
        constraints = {"options": {"mode": "safe"}}
        manager.issue(spec(allowed_args=constraints), now=0)
        constraints["options"]["mode"] = "unsafe"
        self.assertFalse(attempt(manager, options={"mode": "unsafe"}).allowed)
        self.assertTrue(attempt(manager, options={"mode": "safe"}).allowed)

    def test_argument_constraints_preserve_json_types(self):
        manager = LeaseManager()
        manager.issue(spec(allowed_args={"force": False}), now=0)
        self.assertFalse(attempt(manager, force=0).allowed)
        self.assertTrue(attempt(manager, force=False).allowed)

    def test_ambiguous_glob_prefix_does_not_prove_attenuation(self):
        manager = LeaseManager()
        root = manager.issue(spec(delegable=True, resource_patterns=["file:src/[a*"]), now=0)
        with self.assertRaises(PermissionError):
            manager.issue(spec(subject="child", parent_lease_id=root.lease_id,
                               resource_patterns=["file:src/[ab]*"], max_uses=1), now=0)

    def test_malformed_counter_and_flag_types_fail_closed(self):
        for override in ({"max_uses": 0.5}, {"max_uses": True},
                         {"not_before": False}, {"expires_at": 10.5},
                         {"network": "false"}, {"resource_patterns": "*"}):
            with self.subTest(override=override):
                with self.assertRaises((TypeError, ValueError)):
                    LeaseManager().issue(spec(**override), now=0)

    def test_renewal_requires_an_actual_authorization_boolean(self):
        manager = LeaseManager()
        lease = manager.issue(spec(), now=0)
        for authorization in ("false", "true", 1, None):
            with self.subTest(authorization=authorization):
                with self.assertRaises(PermissionError):
                    manager.renew(lease.lease_id, now=1, expires_at=12,
                                  authorized=authorization)

    def test_renewal_rejects_fractional_use_budgets(self):
        manager = LeaseManager()
        lease = manager.issue(spec(), now=0)
        with self.assertRaises(ValueError):
            manager.renew(lease.lease_id, now=1, expires_at=12,
                          additional_uses=0.5, authorized=True)

    def test_workspace_root_scope_excludes_parent_and_absolute_paths(self):
        manager = LeaseManager()
        for path, allowed in (("src/app.py", True), ("./src/app.py", True),
                              ("../secret", False), ("/etc/passwd", False),
                              ("C:/outside/secret", False)):
            with self.subTest(path=path):
                self.assertEqual(manager._path_allowed(path, ["."]), allowed)


if __name__ == "__main__":
    unittest.main()
