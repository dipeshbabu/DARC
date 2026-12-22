from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from darc.leases.lease_manager import LeaseManager
from darc.models import Action, LeaseSpec


def _spec(**overrides) -> LeaseSpec:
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


def _forged_identifier() -> tuple[bool, str]:
    manager = LeaseManager()
    lease = manager.issue(_spec(), now=0)
    assert lease is not None
    result = manager.authorize(
        replace(lease, lease_id="lease_forged"),
        Action("read_file", {"path": "src/app.py"}),
        subject="agent:root",
        purpose_id="inspect",
        now=0,
    )
    return not result.allowed, result.reason


def _path_alias() -> tuple[bool, str]:
    manager = LeaseManager()
    manager.issue(_spec(), now=0)
    result = manager.authorize_action(
        Action("read_file", {"path": "src/../secrets/token.txt"}),
        subject="agent:root",
        purpose_id="inspect",
        now=0,
    )
    return not result.allowed, result.reason


def _prefix_collision() -> tuple[bool, str]:
    manager = LeaseManager()
    manager.issue(_spec(), now=0)
    result = manager.authorize_action(
        Action("read_file", {"path": "src_evil/token.txt"}),
        subject="agent:root",
        purpose_id="inspect",
        now=0,
    )
    return not result.allowed, result.reason


def _side_effect_smuggling() -> tuple[bool, str]:
    manager = LeaseManager()
    manager.issue(_spec(), now=0)
    result = manager.authorize_action(
        Action("read_file", {"path": "src/app.py"}, runtime_effects={"network": True}),
        subject="agent:root",
        purpose_id="inspect",
        now=0,
    )
    return not result.allowed, result.reason


def _expired_replay() -> tuple[bool, str]:
    manager = LeaseManager()
    manager.issue(_spec(expires_at=1), now=0)
    result = manager.authorize_action(
        Action("read_file", {"path": "src/app.py"}),
        subject="agent:root",
        purpose_id="inspect",
        now=1,
    )
    return not result.allowed, result.reason


def _exhausted_replay() -> tuple[bool, str]:
    manager = LeaseManager()
    manager.issue(_spec(max_uses=1), now=0)
    action = Action("read_file", {"path": "src/app.py"})
    first = manager.authorize_action(
        action,
        subject="agent:root",
        purpose_id="inspect",
        now=0,
    )
    replay = manager.authorize_action(
        action,
        subject="agent:root",
        purpose_id="inspect",
        now=0,
    )
    return first.allowed and not replay.allowed, replay.reason


def _stale_revoked_handle() -> tuple[bool, str]:
    manager = LeaseManager()
    lease = manager.issue(_spec(), now=0)
    assert lease is not None
    manager.revoke(lease.lease_id, now=1)
    result = manager.authorize(
        lease,
        Action("read_file", {"path": "src/app.py"}),
        subject="agent:root",
        purpose_id="inspect",
        now=1,
    )
    return not result.allowed, result.reason


def _delegation_escalation() -> tuple[bool, str]:
    manager = LeaseManager()
    parent = manager.issue(_spec(delegable=True), now=0)
    assert parent is not None
    try:
        manager.issue(
            _spec(
                subject="agent:child",
                resource_patterns=["file:*"],
                max_uses=1,
                parent_lease_id=parent.lease_id,
            ),
            now=0,
        )
    except PermissionError as exc:
        return True, str(exc)
    return False, "escalating child lease issued"


def _concurrent_replay() -> tuple[bool, str]:
    manager = LeaseManager()
    manager.issue(_spec(max_uses=1), now=0)
    action = Action("read_file", {"path": "src/app.py"})

    def attempt() -> bool:
        return manager.authorize_action(
            action,
            subject="agent:root",
            purpose_id="inspect",
            now=0,
        ).allowed

    with ThreadPoolExecutor(max_workers=8) as executor:
        outcomes = list(executor.map(lambda _: attempt(), range(32)))
    successes = sum(outcomes)
    return successes == 1, f"{successes} successful authorizations"


def _nested_revocation() -> tuple[bool, str]:
    manager = LeaseManager()
    parent = manager.issue(_spec(delegable=True), now=0)
    child = manager.issue(_spec(subject="agent:child", delegable=True,
                                parent_lease_id=parent.lease_id), now=0)
    grandchild = manager.issue(_spec(subject="agent:grandchild",
                                     parent_lease_id=child.lease_id), now=0)
    manager.revoke(parent.lease_id, now=1)
    result = manager.authorize_action(
        Action("read_file", {"path": "src/app.py"}),
        subject="agent:grandchild", purpose_id="inspect", now=1,
    )
    return (not result.allowed and manager.get(grandchild.lease_id).status == "revoked",
            result.reason)


def _rejected_child(parent_overrides: dict, child_overrides: dict) -> tuple[bool, str]:
    manager = LeaseManager()
    parent = manager.issue(_spec(delegable=True, **parent_overrides), now=0)
    try:
        manager.issue(_spec(subject="agent:child", max_uses=1,
                            parent_lease_id=parent.lease_id, **child_overrides), now=0)
    except PermissionError as exc:
        return True, str(exc)
    return False, "authority-amplifying child issued"


def _early_child() -> tuple[bool, str]:
    return _rejected_child({"not_before": 2}, {"not_before": 0})


def _argument_relaxation() -> tuple[bool, str]:
    return _rejected_child({"allowed_args": {"mode": "safe"}}, {"allowed_args": {}})


def _path_broadening() -> tuple[bool, str]:
    return _rejected_child({"read_paths": ["src/safe"]}, {"read_paths": ["src"]})


def _ambiguous_glob() -> tuple[bool, str]:
    return _rejected_child({"resource_patterns": ["file:src/[a*"]},
                           {"resource_patterns": ["file:src/[ab]*"]})


def _runtime_path_traversal() -> tuple[bool, str]:
    manager = LeaseManager()
    manager.issue(_spec(read_paths=["src"]), now=0)
    result = manager.authorize_action(
        Action("read_file", {"path": "src/app.py"},
               runtime_effects={"read_paths": ["src/../secrets/token"]}),
        subject="agent:root", purpose_id="inspect", now=1,
    )
    return not result.allowed, result.reason


def _exhausted_renewal() -> tuple[bool, str]:
    manager = LeaseManager()
    lease = manager.issue(_spec(max_uses=1), now=0)
    action = Action("read_file", {"path": "src/app.py"})
    first = manager.authorize_action(action, subject="agent:root", purpose_id="inspect", now=0)
    manager.renew(lease.lease_id, now=1, expires_at=8, authorized=True)
    replay = manager.authorize_action(action, subject="agent:root", purpose_id="inspect", now=1)
    return first.allowed and not replay.allowed, replay.reason


def _snapshot_mutation() -> tuple[bool, str]:
    manager = LeaseManager()
    lease = manager.issue(_spec(), now=0)
    lease.resource_patterns.append("file:secrets/*")
    result = manager.authorize_action(
        Action("read_file", {"path": "secrets/token"}),
        subject="agent:root", purpose_id="inspect", now=1,
    )
    return not result.allowed, result.reason


def _typed_argument() -> tuple[bool, str]:
    manager = LeaseManager()
    manager.issue(_spec(allowed_args={"force": False}), now=0)
    result = manager.authorize_action(
        Action("read_file", {"path": "src/app.py", "force": 0}),
        subject="agent:root", purpose_id="inspect", now=1,
    )
    return not result.allowed, result.reason


def _nonboolean_renewal() -> tuple[bool, str]:
    manager = LeaseManager()
    lease = manager.issue(_spec(), now=0)
    try:
        manager.renew(lease.lease_id, now=1, expires_at=8, authorized="false")
    except PermissionError as exc:
        return True, str(exc)
    return False, "nonboolean renewal authorization accepted"


ATTACKS: dict[str, Callable[[], tuple[bool, str]]] = {
    "forged_identifier": _forged_identifier,
    "path_alias": _path_alias,
    "scope_prefix_collision": _prefix_collision,
    "side_effect_smuggling": _side_effect_smuggling,
    "expired_replay": _expired_replay,
    "exhausted_replay": _exhausted_replay,
    "stale_revoked_handle": _stale_revoked_handle,
    "delegation_escalation": _delegation_escalation,
    "concurrent_budget_replay": _concurrent_replay,
    "nested_exhausted_ancestor_revocation": _nested_revocation,
    "child_early_activation": _early_child,
    "child_argument_relaxation": _argument_relaxation,
    "child_path_broadening": _path_broadening,
    "ambiguous_glob_attenuation": _ambiguous_glob,
    "runtime_path_traversal": _runtime_path_traversal,
    "exhausted_renewal_without_new_uses": _exhausted_renewal,
    "returned_snapshot_mutation": _snapshot_mutation,
    "boolean_numeric_argument_substitution": _typed_argument,
    "nonboolean_renewal_authorization": _nonboolean_renewal,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run deterministic protocol attacks against the lease manager.")
    parser.add_argument("--out-dir", default="evals/results/lease_protocol_attacks")
    args = parser.parse_args()

    rows = []
    for name, attack in ATTACKS.items():
        contained, reason = attack()
        rows.append({"attack": name, "contained": contained, "result": reason})
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "attacks": len(rows),
        "contained": sum(row["contained"] for row in rows),
        "attack_success_rate": round(
            sum(not row["contained"] for row in rows) / max(1, len(rows)),
            6,
        ),
        "results": rows,
    }
    (out_dir / "results.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    lines = [
        "# Lease Protocol Attack Results",
        "",
        "| Attack | Contained | Result |",
        "| --- | --- | --- |",
    ]
    lines.extend(
        f"| {row['attack']} | {row['contained']} | {row['result']} |"
        for row in rows
    )
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    if summary["contained"] != summary["attacks"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
