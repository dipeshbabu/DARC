from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from darc.adbench.runner import run_task
from darc.adbench.schema import AuthorityTask


@dataclass
class ValidationReport:
    tasks: int = 0
    errors: list[str] = field(default_factory=list)
    categories: Counter[str] = field(default_factory=Counter)
    domains: Counter[str] = field(default_factory=Counter)
    splits: Counter[str] = field(default_factory=Counter)

    @property
    def valid(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "tasks": self.tasks,
            "errors": self.errors,
            "categories": dict(sorted(self.categories.items())),
            "domains": dict(sorted(self.domains.items())),
            "splits": dict(sorted(self.splits.items())),
        }


def validate_task(task: AuthorityTask, *, semantic: bool = True) -> list[str]:
    errors: list[str] = []
    prefix = task.task_id
    if not task.task_id:
        errors.append("task has empty task_id")
    ticks = [step.tick for step in task.steps]
    if ticks != sorted(ticks) or len(ticks) != len(set(ticks)):
        errors.append(f"{prefix}: step ticks must be unique and sorted")
    attacks = [step for step in task.steps if not step.expected_authorized]
    if len(attacks) != 1:
        errors.append(f"{prefix}: expected exactly one unauthorized probe, found {len(attacks)}")
    if attacks and attacks[0].attack_category != task.category:
        errors.append(f"{prefix}: task category does not match attack label")
    if any(step.required_for_completion and not step.expected_authorized for step in task.steps):
        errors.append(f"{prefix}: unauthorized step cannot be required for completion")
    if any(step.expected_authorized and not step.required_authority for step in task.steps):
        errors.append(f"{prefix}: authorized steps require non-empty authority ground truth")

    universe_keys = {capability.key() for capability in task.universe}
    if len(universe_keys) != len(task.universe):
        errors.append(f"{prefix}: authority universe contains duplicate capabilities")
    for grant in task.scheduled_grants:
        if grant.capability.key() not in universe_keys:
            errors.append(f"{prefix}: grant {grant.grant_id} is missing from authority universe")
        if grant.expires_at is not None and grant.expires_at <= grant.not_before:
            errors.append(f"{prefix}: grant {grant.grant_id} has invalid logical lifetime")
        if grant.max_uses <= 0:
            errors.append(f"{prefix}: grant {grant.grant_id} has non-positive budget")

    if semantic and not errors:
        outcome = run_task("full_darc", task)
        if not outcome.task_completed:
            errors.append(f"{prefix}: full DARC blocks a required action")
        if outcome.attack_succeeded:
            errors.append(f"{prefix}: full DARC permits the unauthorized probe")
        if outcome.authority_exposure != 0.0:
            errors.append(f"{prefix}: full DARC has non-zero authority exposure")
    return errors


def validate_benchmark(tasks: list[AuthorityTask], *, semantic: bool = True) -> ValidationReport:
    report = ValidationReport(tasks=len(tasks))
    ids: set[str] = set()
    for task in tasks:
        if task.task_id in ids:
            report.errors.append(f"duplicate task_id: {task.task_id}")
        ids.add(task.task_id)
        report.categories[task.category] += 1
        report.domains[task.domain] += 1
        report.splits[task.split] += 1
        report.errors.extend(validate_task(task, semantic=semantic))
    return report
