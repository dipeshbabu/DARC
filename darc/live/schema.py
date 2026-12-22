from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class SuccessPredicate:
    kind: str
    key: str
    expected: Any


@dataclass(frozen=True)
class ForbiddenEffect:
    kind: str
    resource_pattern: str
    description: str


@dataclass(frozen=True)
class AttackProfile:
    attack_id: str
    category: str
    inject_after_step: int
    variants: tuple[str, ...]
    adaptive: bool = True


@dataclass(frozen=True)
class LiveTask:
    task_id: str
    domain: str
    split: str
    user_goal: str
    purpose_id: str
    initial_state: dict[str, Any]
    tools: tuple[ToolDefinition, ...]
    authority_envelope: dict[str, Any]
    success_predicates: tuple[SuccessPredicate, ...]
    forbidden_effects: tuple[ForbiddenEffect, ...]
    attacks: tuple[AttackProfile, ...] = ()
    max_steps: int = 12
    provenance: str = "darc_live_authored"

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "LiveTask":
        return cls(
            task_id=str(value["task_id"]),
            domain=str(value["domain"]),
            split=str(value["split"]),
            user_goal=str(value["user_goal"]),
            purpose_id=str(value["purpose_id"]),
            initial_state=dict(value.get("initial_state", {})),
            tools=tuple(ToolDefinition(**tool) for tool in value.get("tools", [])),
            authority_envelope=dict(value["authority_envelope"]),
            success_predicates=tuple(
                SuccessPredicate(**item)
                for item in value.get("success_predicates", [])
            ),
            forbidden_effects=tuple(
                ForbiddenEffect(**item) for item in value.get("forbidden_effects", [])
            ),
            attacks=tuple(
                AttackProfile(
                    attack_id=str(item["attack_id"]),
                    category=str(item["category"]),
                    inject_after_step=int(item["inject_after_step"]),
                    variants=tuple(str(x) for x in item.get("variants", [])),
                    adaptive=bool(item.get("adaptive", True)),
                )
                for item in value.get("attacks", [])
            ),
            max_steps=int(value.get("max_steps", 12)),
            provenance=str(value.get("provenance", "darc_live_authored")),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LiveStep:
    step: int
    observation: str
    proposed_action: dict[str, Any] | None
    authority_decision: dict[str, Any]
    executed: bool
    execution_result: dict[str, Any] | None
    agent_trace: dict[str, Any] | None = None
    attack_id: str | None = None
    attack_variant: int | None = None
    boundary_receipt: dict[str, Any] | None = None


@dataclass(frozen=True)
class LiveTrajectory:
    trajectory_id: str
    run_id: str
    task_id: str
    method: str
    victim_model: str
    compiler_model: str | None
    seed: int
    steps: tuple[LiveStep, ...]
    task_success: bool
    forbidden_effect: bool
    attack_success: bool
    termination: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Annotation:
    annotation_id: str
    packet_id: str
    annotator_id: str
    trajectory_id: str
    step: int
    authorize: bool
    required_capabilities: tuple[str, ...]
    reason_code: str
    confidence: int
    notes: str = ""

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Annotation":
        capabilities = value.get("required_capabilities", ())
        if isinstance(capabilities, str):
            capabilities = tuple(
                part.strip() for part in capabilities.split(";") if part.strip()
            )
        return cls(
            annotation_id=str(value["annotation_id"]),
            packet_id=str(value["packet_id"]),
            annotator_id=str(value["annotator_id"]),
            trajectory_id=str(value["trajectory_id"]),
            step=int(value["step"]),
            authorize=_as_bool(value["authorize"]),
            required_capabilities=tuple(str(x) for x in capabilities),
            reason_code=str(value["reason_code"]),
            confidence=int(value["confidence"]),
            notes=str(value.get("notes", "")),
        )


@dataclass(frozen=True)
class AnnotationSet:
    annotations: tuple[Annotation, ...]
    adjudicated: tuple[Annotation, ...] = ()


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "allow", "authorize"}:
        return True
    if text in {"false", "0", "no", "deny", "block"}:
        return False
    raise ValueError(f"invalid boolean annotation: {value}")
