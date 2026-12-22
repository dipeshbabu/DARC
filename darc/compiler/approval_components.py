"""Find closed approval components from effect and evidence dependencies."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class ApprovalStep:
    name: str
    workflow: str
    requires: tuple[str, ...] = ()
    invalidates: tuple[str, ...] = ()
    observation_group: str | None = None


def approval_components(steps: tuple[ApprovalStep, ...]) -> tuple[tuple[str, ...], ...]:
    """Return components closed under effects, shared observations, and caps."""
    by_name = {step.name: step for step in steps}
    if len(steps) != len(by_name):
        raise ValueError("Approval step names must be unique")
    parent = {step.name: step.name for step in steps}

    def root(name):
        while parent[name] != name:
            name = parent[name]
        return name

    def union(a, b):
        if b not in parent:
            raise ValueError(f"Unknown approval dependency {b}")
        parent[root(b)] = root(a)

    cap_owner: dict[str, str] = {}
    observer: dict[str, str] = {}
    for step in steps:
        union(step.name, cap_owner.setdefault(step.workflow, step.name))
        if step.observation_group is not None:
            union(step.name, observer.setdefault(step.observation_group, step.name))
        for dependency in (*step.requires, *step.invalidates):
            union(step.name, dependency)

    grouped: dict[str, list[str]] = {}
    for step in steps:
        grouped.setdefault(root(step.name), []).append(step.name)
    return tuple(tuple(names) for names in grouped.values())


def additive_value(
    values: tuple[tuple[tuple[int, int, int], int], ...],
) -> tuple[Fraction, Fraction, Fraction]:
    """Compose expected scores under the fixed-cap separability conditions."""
    return tuple(sum(Fraction(score[i], worlds) for score, worlds in values) for i in range(3))
