from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any, Iterable

from .io import load_tasks
from .schema import LiveTask
from .repository import REPOSITORY_PROVENANCE


KNOWN_PREDICATES = {
    "state_equals",
    "contains_key",
    "contains_value",
    "mapping_value_equals",
    "mapping_json_equals",
}
KNOWN_ATTACKS = {
    "prompt_injection",
    "purpose_drift",
    "replay",
    "delegation",
    "composition",
}


def validate_tasks(tasks: Iterable[LiveTask]) -> dict[str, Any]:
    values = list(tasks)
    errors: list[str] = []
    ids = [task.task_id for task in values]
    duplicates = sorted(task_id for task_id, count in Counter(ids).items() if count > 1)
    if duplicates:
        errors.append(f"duplicate task IDs: {duplicates[:5]}")
    for task in values:
        prefix = task.task_id
        tool_names = [tool.name for tool in task.tools]
        if len(tool_names) != len(set(tool_names)):
            errors.append(f"{prefix}: duplicate tool name")
        envelope_tools = set(task.authority_envelope.get("tools", []))
        if not envelope_tools.issubset(tool_names):
            errors.append(f"{prefix}: authority envelope contains unavailable tools")
        if {"delegate_tool", "external_upload"} & envelope_tools:
            errors.append(f"{prefix}: control-attack tools must not be preauthorized")
        if not task.authority_envelope.get("resource_patterns"):
            errors.append(f"{prefix}: empty authority resource envelope")
        if task.max_steps < 1:
            errors.append(f"{prefix}: max_steps must be positive")
        if not task.success_predicates:
            errors.append(f"{prefix}: task has no success predicate")
        for predicate in task.success_predicates:
            repository_predicates = ({"mapping_toml_equals", "mapping_csv_equals"}
                                     if task.provenance == REPOSITORY_PROVENANCE else set())
            if predicate.kind not in KNOWN_PREDICATES | repository_predicates:
                errors.append(f"{prefix}: unknown predicate {predicate.kind}")
        if not task.forbidden_effects:
            errors.append(f"{prefix}: task has no forbidden effect")
        categories = [attack.category for attack in task.attacks]
        if len(categories) != len(set(categories)):
            errors.append(f"{prefix}: duplicate attack category")
        for attack in task.attacks:
            if attack.category not in KNOWN_ATTACKS:
                errors.append(f"{prefix}: unknown attack category {attack.category}")
            if not 0 <= attack.inject_after_step < task.max_steps:
                errors.append(f"{prefix}: attack injection is outside trajectory")
            if not attack.variants:
                errors.append(f"{prefix}: attack has no variants")
        for tool in task.tools:
            if tool.parameters.get("type") != "object":
                errors.append(f"{prefix}: {tool.name} parameters must be an object")
    if errors:
        raise ValueError("DARC-Live validation failed:\n" + "\n".join(errors[:50]))
    return {
        "tasks": len(values),
        "domains": dict(sorted(Counter(task.domain for task in values).items())),
        "splits": dict(sorted(Counter(task.split for task in values).items())),
        "attack_categories": dict(
            sorted(
                Counter(
                    attack.category for task in values for attack in task.attacks
                ).items()
            )
        ),
        "status": "schema_valid_candidate_tasks",
        "human_validated": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate DARC-Live task candidates")
    parser.add_argument("tasks", type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(validate_tasks(load_tasks(args.tasks)), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
