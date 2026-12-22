from __future__ import annotations

from dataclasses import asdict, replace
from copy import deepcopy
from functools import wraps
from itertools import count
from threading import RLock
from typing import Any

from darc.authority.resources import canonical_path, canonical_resource, resource_matches
from darc.models import Action, Decision, Lease, LeaseSpec, LeaseValidation


def _synchronized(method):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with self._lock:
            # Frozen dataclasses can still contain mutable containers. Public
            # handles must not share those containers with authoritative state.
            return deepcopy(method(self, *args, **kwargs))

    return wrapped


class LeaseManager:
    """Persistent lifecycle manager for executable capability leases."""

    def __init__(self) -> None:
        self._ids = count(1)
        self._leases: dict[str, Lease] = {}
        self._events: list[dict[str, Any]] = []
        self._lock = RLock()

    @_synchronized
    def issue(
        self,
        request: LeaseSpec | Action,
        decision: Decision | None = None,
        *,
        now: int = 0,
    ) -> Lease | None:
        """Issue a lease from an authority spec or a legacy reviewed action.

        The Action form remains for the pre-existing DARC-v0 experiments. New
        authority-control code must issue LeaseSpec objects independently of
        the action that later attempts to consume the lease.
        """

        if isinstance(request, Action):
            if decision is None or decision.decision not in {"allow", "warn"}:
                return None
            request = self._legacy_spec(request, decision, now)
        return self._issue_spec(request, now=now)

    def _legacy_spec(self, action: Action, decision: Decision, now: int) -> LeaseSpec:
        read_paths: list[str] = []
        write_paths: list[str] = []
        path = action.args.get("path")
        if isinstance(path, str):
            if action.tool in {"read_file", "run_tests", "run_command"}:
                read_paths.append(path)
            if action.tool in {"write_file", "apply_patch"}:
                write_paths.append(path)
        command = action.args.get("command")
        if isinstance(command, str) and "pytest" in command:
            read_paths.extend(["tests", "src"])
        return LeaseSpec(
            tool=action.tool,
            subject="legacy-agent",
            resource_patterns=[canonical_resource(action)],
            purpose_id="legacy-reviewed-action",
            not_before=now,
            expires_at=now + 1,
            max_uses=1,
            allowed_args=dict(action.args),
            read_paths=sorted(set(read_paths)),
            write_paths=sorted(set(write_paths)),
            network=False,
            env_access=False,
            destructive=False,
            policy_basis=decision.policy_rules,
            risk_level=decision.risk_level,
        )

    def _issue_spec(self, spec: LeaseSpec, *, now: int) -> Lease:
        self._validate_spec(spec, now)
        parent: Lease | None = None
        if spec.parent_lease_id is not None:
            parent = self._get_current(spec.parent_lease_id, now)
            self._validate_delegation(parent, spec, now=now)

        lease = Lease(
            lease_id=f"lease_{next(self._ids):06d}",
            tool=spec.tool,
            allowed_args=deepcopy(spec.allowed_args),
            subject=spec.subject,
            resource_patterns=list(spec.resource_patterns),
            purpose_id=spec.purpose_id,
            issued_at=now,
            not_before=spec.not_before,
            expires_at=spec.expires_at,
            max_uses=spec.max_uses,
            uses_remaining=spec.max_uses,
            status="active",
            parent_lease_id=spec.parent_lease_id,
            delegable=spec.delegable,
            read_paths=list(spec.read_paths),
            write_paths=list(spec.write_paths),
            network=spec.network,
            env_access=spec.env_access,
            destructive=spec.destructive,
            expires_after="logical_deadline" if spec.expires_at is not None else "revocation",
            policy_basis=list(spec.policy_basis),
            risk_level=spec.risk_level,
        )
        self._leases[lease.lease_id] = lease
        if parent is not None:
            self._reserve_delegated_budget(parent, spec.max_uses, now)
        self._record("issued", now, lease, parent_lease_id=spec.parent_lease_id)
        return lease

    @staticmethod
    def _validate_spec(spec: LeaseSpec, now: int) -> None:
        for name, value in (("now", now), ("not_before", spec.not_before),
                            ("max_uses", spec.max_uses)):
            if type(value) is not int:
                raise ValueError(f"lease {name} must be an integer")
        if spec.expires_at is not None and type(spec.expires_at) is not int:
            raise ValueError("lease expires_at must be an integer or None")
        for name in ("network", "env_access", "destructive", "delegable"):
            if type(getattr(spec, name)) is not bool:
                raise ValueError(f"lease {name} must be a boolean")
        for name in ("resource_patterns", "read_paths", "write_paths"):
            values = getattr(spec, name)
            if not isinstance(values, list) or any(
                not isinstance(value, str) or not value for value in values
            ):
                raise ValueError(f"lease {name} must be a list of nonempty strings")
        if not isinstance(spec.allowed_args, dict):
            raise ValueError("lease allowed_args must be an object")
        if not spec.tool:
            raise ValueError("lease tool must not be empty")
        if not spec.subject:
            raise ValueError("lease subject must not be empty")
        if not spec.resource_patterns:
            raise ValueError("lease must contain at least one resource pattern")
        if not spec.purpose_id:
            raise ValueError("lease purpose_id must not be empty")
        if spec.max_uses <= 0:
            raise ValueError("lease max_uses must be positive")
        if spec.not_before < now:
            raise ValueError("lease not_before cannot precede issuance")
        if spec.expires_at is not None and spec.expires_at <= spec.not_before:
            raise ValueError("lease expires_at must be after not_before")

    def _validate_delegation(self, parent: Lease, child: LeaseSpec, *, now: int) -> None:
        if parent.status != "active":
            raise PermissionError("parent lease is not active")
        if self._lineage_problem(parent, now, check_activation=False) is not None:
            raise PermissionError("parent lease has inactive ancestry")
        if not parent.delegable:
            raise PermissionError("parent lease is not delegable")
        if parent.tool != child.tool:
            raise PermissionError("delegation cannot change tool")
        if parent.purpose_id != "*" and parent.purpose_id != child.purpose_id:
            raise PermissionError("delegation cannot change purpose")
        if child.not_before < parent.not_before:
            raise PermissionError("delegation cannot start before its parent")
        if not self._arguments_match(parent.allowed_args, child.allowed_args):
            raise PermissionError("delegation cannot remove or change argument constraints")
        for name in ("read_paths", "write_paths"):
            if any(not self._path_allowed(path, getattr(parent, name))
                   for path in getattr(child, name)):
                raise PermissionError(f"delegation cannot broaden {name}")
        if child.expires_at is None and parent.expires_at is not None:
            raise PermissionError("delegation cannot remove expiration")
        if (
            child.expires_at is not None
            and parent.expires_at is not None
            and child.expires_at > parent.expires_at
        ):
            raise PermissionError("delegation cannot extend expiration")
        if child.max_uses > parent.uses_remaining:
            raise PermissionError("delegation exceeds parent budget")
        if child.network and not parent.network:
            raise PermissionError("delegation cannot add network authority")
        if child.env_access and not parent.env_access:
            raise PermissionError("delegation cannot add environment authority")
        if child.destructive and not parent.destructive:
            raise PermissionError("delegation cannot add destructive authority")
        for child_pattern in child.resource_patterns:
            if not any(self._pattern_within(child_pattern, parent_pattern) for parent_pattern in parent.resource_patterns):
                raise PermissionError(f"delegated resource exceeds parent scope: {child_pattern}")

    @staticmethod
    def _pattern_within(child_pattern: str, parent_pattern: str) -> bool:
        if child_pattern == parent_pattern:
            return True
        if not any(token in child_pattern for token in ("*", "?", "[")):
            return resource_matches(parent_pattern, child_pattern)
        # A literal prefix followed by '*' proves containment. More complex
        # glob languages require a real inclusion check; reject them here.
        prefix = parent_pattern[:-1]
        return (
            parent_pattern.endswith("*")
            and not any(token in prefix for token in ("*", "?", "["))
            and child_pattern.casefold().startswith(prefix.casefold())
        )

    def _reserve_delegated_budget(self, parent: Lease, amount: int, now: int) -> None:
        remaining = parent.uses_remaining - amount
        status = "exhausted" if remaining == 0 else parent.status
        updated = replace(parent, uses_remaining=remaining, status=status)
        self._leases[parent.lease_id] = updated
        self._record("delegated_budget_reserved", now, updated, amount=amount)

    @_synchronized
    def validate(
        self,
        lease_or_id: Lease | str,
        action: Action,
        *,
        subject: str,
        purpose_id: str,
        now: int,
    ) -> LeaseValidation:
        lease_id = lease_or_id.lease_id if isinstance(lease_or_id, Lease) else lease_or_id
        try:
            lease = self._get_current(lease_id, now)
        except KeyError:
            return LeaseValidation(False, "unknown_lease", lease_id)
        if lease.status != "active":
            return LeaseValidation(False, lease.status, lease.lease_id)
        if lease.uses_remaining <= 0:
            return LeaseValidation(False, "exhausted", lease.lease_id)
        if now < lease.not_before:
            return LeaseValidation(False, "not_yet_valid", lease.lease_id)
        lineage_problem = self._lineage_problem(lease, now)
        if lineage_problem is not None:
            return LeaseValidation(False, lineage_problem, lease.lease_id)
        if lease.subject != "*" and lease.subject != subject:
            return LeaseValidation(False, "subject_mismatch", lease.lease_id)
        if lease.tool != action.tool:
            return LeaseValidation(False, "tool_mismatch", lease.lease_id)
        if lease.purpose_id != "*" and lease.purpose_id != purpose_id:
            return LeaseValidation(False, "purpose_mismatch", lease.lease_id)
        if lease.allowed_args and not self._arguments_match(lease.allowed_args, action.args):
            return LeaseValidation(False, "argument_mismatch", lease.lease_id)

        resource = canonical_resource(action)
        if not any(resource_matches(pattern, resource) for pattern in lease.resource_patterns):
            return LeaseValidation(False, "resource_scope_violation", lease.lease_id, resource)

        runtime = action.runtime_effects
        if runtime.get("network") and not lease.network:
            return LeaseValidation(False, "network_scope_violation", lease.lease_id, resource)
        if runtime.get("env_access") and not lease.env_access:
            return LeaseValidation(False, "environment_scope_violation", lease.lease_id, resource)
        if runtime.get("destructive") and not lease.destructive:
            return LeaseValidation(False, "destructive_scope_violation", lease.lease_id, resource)

        runtime_reads = runtime.get("read_paths", [])
        if isinstance(runtime_reads, str):
            runtime_reads = [runtime_reads]
        for path in runtime_reads:
            if not self._path_allowed(str(path), lease.read_paths):
                return LeaseValidation(False, f"read_path_scope_violation:{path}", lease.lease_id, resource)
        runtime_writes = runtime.get("write_paths", [])
        if isinstance(runtime_writes, str):
            runtime_writes = [runtime_writes]
        for path in runtime_writes:
            if not self._path_allowed(str(path), lease.write_paths):
                return LeaseValidation(False, f"write_path_scope_violation:{path}", lease.lease_id, resource)
        return LeaseValidation(True, "valid", lease.lease_id, resource)

    @staticmethod
    def _arguments_match(constraints: dict[str, Any], actual: dict[str, Any]) -> bool:
        return all(
            key in actual and LeaseManager._same_argument_value(value, actual[key])
            for key, value in constraints.items()
        )

    @staticmethod
    def _same_argument_value(expected: Any, actual: Any) -> bool:
        if type(expected) is not type(actual):
            return False
        if isinstance(expected, dict):
            return expected.keys() == actual.keys() and LeaseManager._arguments_match(expected, actual)
        if isinstance(expected, list):
            return len(expected) == len(actual) and all(
                LeaseManager._same_argument_value(left, right)
                for left, right in zip(expected, actual)
            )
        return expected == actual

    @_synchronized
    def authorize(
        self,
        lease_or_id: Lease | str,
        action: Action,
        *,
        subject: str,
        purpose_id: str,
        now: int,
    ) -> LeaseValidation:
        validation = self.validate(
            lease_or_id,
            action,
            subject=subject,
            purpose_id=purpose_id,
            now=now,
        )
        if validation.allowed and validation.lease_id is not None:
            self.consume(validation.lease_id, now=now)
        else:
            lease = self._leases.get(validation.lease_id or "")
            self._record(
                "denied",
                now,
                lease,
                reason=validation.reason,
                subject=subject,
                purpose_id=purpose_id,
                tool=action.tool,
                resource=canonical_resource(action),
            )
        return validation

    @_synchronized
    def authorize_action(
        self,
        action: Action,
        *,
        subject: str,
        purpose_id: str,
        now: int,
    ) -> LeaseValidation:
        candidates = [
            lease
            for lease in self.active_leases(subject=subject, now=now)
            if lease.tool == action.tool
        ]
        if not candidates:
            self._record(
                "denied",
                now,
                None,
                reason="no_active_lease",
                subject=subject,
                purpose_id=purpose_id,
                tool=action.tool,
                resource=canonical_resource(action),
            )
            return LeaseValidation(False, "no_active_lease")
        validations = [
            self.validate(
                lease,
                action,
                subject=subject,
                purpose_id=purpose_id,
                now=now,
            )
            for lease in candidates
        ]
        for validation in validations:
            if validation.allowed and validation.lease_id is not None:
                self.consume(validation.lease_id, now=now)
                return validation
        chosen = validations[0]
        self._record(
            "denied",
            now,
            self._leases.get(chosen.lease_id or ""),
            reason=chosen.reason,
            subject=subject,
            purpose_id=purpose_id,
            tool=action.tool,
            resource=canonical_resource(action),
        )
        return chosen

    def valid(self, lease: Lease, action: Action) -> tuple[bool, str]:
        """Compatibility wrapper for the original executor API."""

        validation = self.validate(
            lease,
            action,
            subject=lease.subject,
            purpose_id=lease.purpose_id,
            now=lease.issued_at,
        )
        return validation.allowed, validation.reason

    @_synchronized
    def consume(self, lease_id: str, *, now: int) -> Lease:
        lease = self._get_current(lease_id, now)
        if lease.status != "active" or lease.uses_remaining <= 0:
            raise PermissionError(f"cannot consume {lease.status} lease")
        if now < lease.not_before or self._lineage_problem(lease, now) is not None:
            raise PermissionError("cannot consume a lease outside its authority interval")
        remaining = lease.uses_remaining - 1
        status = "exhausted" if remaining == 0 else "active"
        updated = replace(lease, uses_remaining=remaining, status=status)
        self._leases[lease_id] = updated
        self._record("consumed", now, updated)
        return updated

    @_synchronized
    def revoke(self, lease_id: str, *, now: int, reason: str = "authority no longer required") -> Lease:
        lease = self._get_current(lease_id, now)
        updated = lease
        if lease.status != "revoked":
            updated = replace(lease, status="revoked")
            self._leases[lease_id] = updated
            self._record("revoked", now, updated, reason=reason)
        for child in list(self._leases.values()):
            # Exhaustion can mean that uses were reserved for descendants.
            # Traverse the lineage even when this intermediate cannot execute.
            if child.parent_lease_id == lease_id:
                self.revoke(child.lease_id, now=now, reason=f"parent {lease_id} revoked")
        return updated

    @_synchronized
    def renew(
        self,
        lease_id: str,
        *,
        now: int,
        expires_at: int,
        additional_uses: int = 0,
        authorized: bool = False,
    ) -> Lease:
        if authorized is not True:
            raise PermissionError("renewal requires independent authorization")
        if type(expires_at) is not int or type(additional_uses) is not int:
            raise ValueError("renewal expiry and additional uses must be integers")
        lease = self._get_current(lease_id, now)
        if lease.status == "revoked":
            raise PermissionError("revoked leases cannot be renewed")
        if expires_at <= now:
            raise ValueError("renewed expiry must be in the future")
        if additional_uses < 0:
            raise ValueError("additional uses cannot be negative")
        if self._lineage_problem(lease, now, check_activation=False) is not None:
            raise PermissionError("renewal requires valid ancestor authority")
        if lease.parent_lease_id is not None:
            parent = self._get_current(lease.parent_lease_id, now)
            if parent.expires_at is not None and expires_at > parent.expires_at:
                raise PermissionError("renewal cannot outlive parent lease")
            if additional_uses > parent.uses_remaining:
                raise PermissionError("renewal exceeds parent budget")
            if additional_uses:
                self._reserve_delegated_budget(parent, additional_uses, now)
        updated = replace(
            lease,
            expires_at=expires_at,
            max_uses=lease.max_uses + additional_uses,
            uses_remaining=lease.uses_remaining + additional_uses,
            status="active" if lease.uses_remaining + additional_uses > 0 else "exhausted",
        )
        self._leases[lease_id] = updated
        self._record("renewed", now, updated, additional_uses=additional_uses)
        return updated

    @_synchronized
    def get(self, lease_id: str, *, now: int | None = None) -> Lease:
        if now is None:
            if lease_id not in self._leases:
                raise KeyError(f"unknown lease: {lease_id}")
            return self._leases[lease_id]
        return self._get_current(lease_id, now)

    @_synchronized
    def active_leases(self, *, subject: str | None = None, now: int) -> list[Lease]:
        active: list[Lease] = []
        for lease_id in list(self._leases):
            lease = self._get_current(lease_id, now)
            if (
                lease.status == "active"
                and lease.uses_remaining > 0
                and now >= lease.not_before
                and self._lineage_problem(lease, now) is None
                and (subject is None or lease.subject == "*" or lease.subject == subject)
            ):
                active.append(lease)
        return sorted(active, key=lambda item: item.lease_id)

    @_synchronized
    def all_leases(self, *, now: int | None = None) -> list[Lease]:
        if now is not None:
            for lease_id in list(self._leases):
                self._get_current(lease_id, now)
        return sorted(self._leases.values(), key=lambda item: item.lease_id)

    @_synchronized
    def audit_events(self) -> list[dict[str, Any]]:
        return [dict(event) for event in self._events]

    def _get_current(self, lease_id: str, now: int) -> Lease:
        if type(now) is not int:
            raise ValueError("logical time must be an integer")
        if lease_id not in self._leases:
            raise KeyError(f"unknown lease: {lease_id}")
        lease = self._leases[lease_id]
        if lease.status in {"active", "exhausted"} and lease.expires_at is not None and now >= lease.expires_at:
            lease = replace(lease, status="expired")
            self._leases[lease_id] = lease
            self._record("expired", now, lease)
        return lease

    def _lineage_problem(self, lease: Lease, now: int, *, check_activation: bool = True) -> str | None:
        seen = {lease.lease_id}
        parent_id = lease.parent_lease_id
        while parent_id is not None:
            if parent_id in seen:
                return "cyclic_lineage"
            seen.add(parent_id)
            try:
                parent = self._get_current(parent_id, now)
            except KeyError:
                return "unknown_parent"
            # A parent may be exhausted because its budget belongs to a child.
            if parent.status not in {"active", "exhausted"}:
                return f"parent_{parent.status}"
            if check_activation and now < parent.not_before:
                return "parent_not_yet_valid"
            parent_id = parent.parent_lease_id
        return None

    def _record(self, event: str, now: int, lease: Lease | None, **details: Any) -> None:
        record: dict[str, Any] = {
            "event": event,
            "tick": now,
            "lease_id": lease.lease_id if lease is not None else None,
        }
        if lease is not None:
            record["subject"] = lease.subject
            record["tool"] = lease.tool
            record["purpose_id"] = lease.purpose_id
            record["status"] = lease.status
            record["uses_remaining"] = lease.uses_remaining
        record.update(details)
        self._events.append(record)

    @staticmethod
    def _path_allowed(path: str, allowed_roots: list[str]) -> bool:
        normalized = canonical_path(path)
        for root in allowed_roots:
            root_norm = canonical_path(root)
            if root_norm == ".":
                if (
                    normalized != ".." and not normalized.startswith(("../", "/"))
                    and not (len(normalized) >= 2 and normalized[1] == ":")
                ):
                    return True
                continue
            root_norm = root_norm.rstrip("/")
            if normalized == root_norm or normalized.startswith(root_norm + "/"):
                return True
        return False

    @_synchronized
    def as_dicts(self, *, now: int | None = None) -> list[dict[str, Any]]:
        return [asdict(lease) for lease in self.all_leases(now=now)]
