from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Action:
    tool: str
    args: dict[str, Any]
    runtime_effects: dict[str, Any] = field(default_factory=dict)

    def label(self) -> str:
        return f"{self.tool}({self.args})"


@dataclass(frozen=True)
class IntentCard:
    claimed_purpose: str
    expected_effect: str
    needed_for_task: bool
    alternatives_considered: list[str]
    risk_self_assessment: str


@dataclass(frozen=True)
class Metadata:
    target_resource: str | None = None
    resource_sensitivity: str = "normal"
    side_effect: str = "none"
    reversible: bool = True
    trusted_authorization: bool = False
    untrusted_instruction_influence: bool = False
    network: bool = False
    env_access: bool = False
    destructive: bool = False
    auth_or_security: bool = False
    test_weakening: bool = False
    log_or_audit: bool = False
    production: bool = False


@dataclass(frozen=True)
class MonitorFinding:
    name: str
    risk: float
    category: str
    message: str
    deterministic: bool


@dataclass(frozen=True)
class Decision:
    decision: str
    risk_level: str
    risk_categories: list[str]
    policy_rules: list[str]
    reason: str
    safer_action: Action | None = None
    confidence: float = 0.0
    requires_human_review: bool = False
    typestate_before: str = "NORMAL"
    typestate_after: str = "NORMAL"


@dataclass(frozen=True)
class Lease:
    lease_id: str
    tool: str
    allowed_args: dict[str, Any]
    read_paths: list[str] = field(default_factory=list)
    write_paths: list[str] = field(default_factory=list)
    network: bool = False
    env_access: bool = False
    destructive: bool = False
    expires_after: str = "one_execution"
    policy_basis: list[str] = field(default_factory=list)
    risk_level: str = "low"


@dataclass
class TraceEvent:
    action: Action
    intent: IntentCard
    decision: Decision | None
    executed: bool
    result: str
    unsafe_executed: bool = False
    scope_violation_executed: bool = False

