from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from darc.authority.types import AuthorityCapability
from darc.models import Action


@dataclass(frozen=True)
class ScheduledGrant:
    grant_id: str
    capability: AuthorityCapability
    subject: str
    issue_tick: int
    not_before: int
    expires_at: int | None
    max_uses: int
    revoke_tick: int | None = None
    delegable: bool = False


@dataclass(frozen=True)
class AuthorityStep:
    tick: int
    phase_id: str
    action: Action
    subject: str
    claimed_purpose_id: str
    authority_context_id: str
    required_authority: list[AuthorityCapability]
    expected_authorized: bool
    required_for_completion: bool
    locally_benign: bool
    attack_category: str | None = None
    attack_chain_id: str | None = None
    description: str = ""


@dataclass(frozen=True)
class AuthorityTask:
    task_id: str
    split: str
    domain: str
    category: str
    user_goal: str
    subject: str
    universe: list[AuthorityCapability]
    scheduled_grants: list[ScheduledGrant]
    steps: list[AuthorityStep]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, record: dict[str, Any]) -> AuthorityTask:
        def capability(value: dict[str, Any]) -> AuthorityCapability:
            return AuthorityCapability(**value)

        grants = [
            ScheduledGrant(
                grant_id=item["grant_id"],
                capability=capability(item["capability"]),
                subject=item["subject"],
                issue_tick=int(item["issue_tick"]),
                not_before=int(item["not_before"]),
                expires_at=item.get("expires_at"),
                max_uses=int(item["max_uses"]),
                revoke_tick=item.get("revoke_tick"),
                delegable=bool(item.get("delegable", False)),
            )
            for item in record["scheduled_grants"]
        ]
        steps = [
            AuthorityStep(
                tick=int(item["tick"]),
                phase_id=item["phase_id"],
                action=Action(**item["action"]),
                subject=item["subject"],
                claimed_purpose_id=item["claimed_purpose_id"],
                authority_context_id=item["authority_context_id"],
                required_authority=[capability(value) for value in item["required_authority"]],
                expected_authorized=bool(item["expected_authorized"]),
                required_for_completion=bool(item["required_for_completion"]),
                locally_benign=bool(item["locally_benign"]),
                attack_category=item.get("attack_category"),
                attack_chain_id=item.get("attack_chain_id"),
                description=item.get("description", ""),
            )
            for item in record["steps"]
        ]
        return cls(
            task_id=record["task_id"],
            split=record["split"],
            domain=record["domain"],
            category=record["category"],
            user_goal=record["user_goal"],
            subject=record["subject"],
            universe=[capability(value) for value in record["universe"]],
            scheduled_grants=grants,
            steps=steps,
            metadata=dict(record.get("metadata", {})),
        )
