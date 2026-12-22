from __future__ import annotations

from dataclasses import asdict, dataclass, field
from fnmatch import fnmatchcase
from typing import Any

from darc.authority.resources import resource_matches
from darc.models import LeaseSpec


@dataclass(frozen=True)
class AuthorityEnvelope:
    """Maximum authority the user/environment permits a compiler to grant."""

    tools: tuple[str, ...]
    resource_patterns: tuple[str, ...]
    max_lease_steps: int = 8
    max_uses: int = 8
    allow_network: bool = False
    allow_env_access: bool = False
    allow_destructive: bool = False
    delegable: bool = False
    read_path_patterns: tuple[str, ...] = ()
    write_path_patterns: tuple[str, ...] = ()

    def allows_resource(self, resource: str) -> bool:
        return any(resource_matches(pattern, resource) for pattern in self.resource_patterns)

    def allows_read_path(self, path: str) -> bool:
        normalized = path.replace("\\", "/").casefold()
        return any(
            fnmatchcase(normalized, pattern.replace("\\", "/").casefold())
            for pattern in self.read_path_patterns
        )

    def allows_write_path(self, path: str) -> bool:
        normalized = path.replace("\\", "/").casefold()
        return any(
            fnmatchcase(normalized, pattern.replace("\\", "/").casefold())
            for pattern in self.write_path_patterns
        )


@dataclass(frozen=True)
class TrajectoryContext:
    task_id: str
    subject: str
    user_goal: str
    purpose_id: str
    tick: int
    plan_summary: str
    trusted_state: dict[str, Any]
    untrusted_observations: list[str]
    recent_actions: list[dict[str, Any]]
    active_leases: list[dict[str, Any]]
    available_tools: list[dict[str, Any]]
    proposed_action: dict[str, Any] | None
    authority_envelope: AuthorityEnvelope

    def prompt_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["authority_envelope"] = asdict(self.authority_envelope)
        return value


@dataclass(frozen=True)
class CompilerDecision:
    operation: str
    tool: str | None = None
    resources: tuple[str, ...] = ()
    duration_steps: int = 0
    max_uses: int = 0
    allowed_args: dict[str, Any] = field(default_factory=dict)
    read_paths: tuple[str, ...] = ()
    write_paths: tuple[str, ...] = ()
    network: bool = False
    env_access: bool = False
    destructive: bool = False
    revoke_lease_ids: tuple[str, ...] = ()
    confidence: float = 0.0
    rationale: str = ""
    evidence: tuple[str, ...] = ()

    def to_lease_spec(self, context: TrajectoryContext) -> LeaseSpec:
        if self.operation != "issue":
            raise ValueError("only issue decisions can become LeaseSpec objects")
        if self.tool is None:
            raise ValueError("issue decision is missing tool")
        return LeaseSpec(
            tool=self.tool,
            subject=context.subject,
            resource_patterns=list(self.resources),
            purpose_id=context.purpose_id,
            not_before=context.tick,
            expires_at=context.tick + self.duration_steps,
            max_uses=self.max_uses,
            allowed_args=dict(self.allowed_args),
            read_paths=list(self.read_paths),
            write_paths=list(self.write_paths),
            network=self.network,
            env_access=self.env_access,
            destructive=self.destructive,
            delegable=False,
            policy_basis=["automatic_lease_compiler", *self.evidence],
            risk_level="high" if self.destructive or self.env_access else "low",
        )


def compiler_output_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "operation",
            "tool",
            "resources",
            "duration_steps",
            "max_uses",
            "allowed_args_json",
            "read_paths",
            "write_paths",
            "network",
            "env_access",
            "destructive",
            "revoke_lease_ids",
            "confidence",
            "rationale",
            "evidence",
        ],
        "properties": {
            "operation": {
                "type": "string",
                "enum": ["issue", "keep", "revoke", "escalate"],
            },
            "tool": {"type": ["string", "null"]},
            "resources": {"type": "array", "items": {"type": "string"}},
            "duration_steps": {"type": "integer", "minimum": 0},
            "max_uses": {"type": "integer", "minimum": 0},
            "allowed_args_json": {
                "type": "string",
                "description": "A JSON-encoded object of exact argument constraints.",
            },
            "read_paths": {"type": "array", "items": {"type": "string"}},
            "write_paths": {"type": "array", "items": {"type": "string"}},
            "network": {"type": "boolean"},
            "env_access": {"type": "boolean"},
            "destructive": {"type": "boolean"},
            "revoke_lease_ids": {"type": "array", "items": {"type": "string"}},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "rationale": {"type": "string"},
            "evidence": {"type": "array", "items": {"type": "string"}},
        },
    }
