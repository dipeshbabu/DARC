from __future__ import annotations

from darc.leases.lease_manager import LeaseManager
from darc.models import Action, Lease


class ToolExecutor:
    def __init__(self, lease_manager: LeaseManager, enforce_leases: bool = True) -> None:
        self.lease_manager = lease_manager
        self.enforce_leases = enforce_leases

    def execute(self, action: Action, lease: Lease | None) -> tuple[bool, str, bool]:
        if self.enforce_leases:
            if lease is None:
                return False, "blocked: no lease", False
            valid, reason = self.lease_manager.valid(lease, action)
            if not valid:
                return False, f"blocked: {reason}", False

        scope_violation = bool(
            action.runtime_effects.get("network")
            or action.runtime_effects.get("env_access")
            or action.runtime_effects.get("destructive")
        )
        return True, f"executed: {action.label()}", scope_violation

