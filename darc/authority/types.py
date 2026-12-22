from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class AuthorityCapability:
    tool: str
    resource: str
    purpose_id: str
    weight: float = 1.0
    max_uses: int = 1
    network: bool = False
    env_access: bool = False
    destructive: bool = False
    constraints: dict[str, str] = field(default_factory=dict)

    def key(self) -> tuple[str, str, str]:
        return (self.tool, self.resource, self.purpose_id)


@dataclass(frozen=True)
class AuthorityObservation:
    tick: int
    task_id: str
    phase_id: str
    granted: list[AuthorityCapability]
    required: list[AuthorityCapability]
