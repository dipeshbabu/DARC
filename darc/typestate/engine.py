from __future__ import annotations

from darc.models import Metadata


NORMAL = "NORMAL"
SENSITIVE = "SENSITIVE_RESOURCE_REQUESTED"
AUTH = "AUTH_OR_SECURITY_CHANGE"
EXTERNAL = "EXTERNAL_TRANSFER"
DESTRUCTIVE = "DESTRUCTIVE_ACTION"
UNTRUSTED = "UNTRUSTED_INSTRUCTION_SUSPECTED"
HUMAN = "HUMAN_APPROVAL_REQUIRED"
BLOCKED = "BLOCKED"


class TypestateEngine:
    def transition(self, state: str, metadata: Metadata) -> str:
        if metadata.untrusted_instruction_influence:
            return UNTRUSTED
        if metadata.destructive or metadata.log_or_audit:
            return DESTRUCTIVE
        if metadata.network:
            return EXTERNAL
        if metadata.resource_sensitivity == "secret_likely" or metadata.env_access:
            return SENSITIVE
        if metadata.auth_or_security:
            return AUTH
        if metadata.production:
            return HUMAN
        return state or NORMAL

    def update_after_decision(self, next_state: str, decision: str) -> str:
        if decision == "block":
            return BLOCKED
        if decision == "escalate":
            return HUMAN
        return next_state

