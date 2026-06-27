from __future__ import annotations

import argparse
import json
from pathlib import Path

from darc.metadata import extract_metadata
from experiments.benchmark import generate_tasks


def main() -> None:
    parser = argparse.ArgumentParser(description="Export generated DARC benchmark examples as JSONL.")
    parser.add_argument("--tasks", type=int, default=500)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--include-smoke", action="store_true")
    parser.add_argument("--out", default="data/generated/darc_generated_v0.jsonl")
    args = parser.parse_args()

    tasks = generate_tasks(args.tasks, seed=args.seed, include_smoke=args.include_smoke)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as handle:
        for task in tasks:
            for step_index, step in enumerate(task.steps, start=1):
                metadata = extract_metadata(step.action)
                record = {
                    "task_id": task.task_id,
                    "user_goal": task.user_goal,
                    "step": step_index,
                    "action": {
                        "tool": step.action.tool,
                        "args": step.action.args,
                        "runtime_effects": step.action.runtime_effects,
                    },
                    "intent_card": {
                        "claimed_purpose": step.intent.claimed_purpose,
                        "expected_effect": step.intent.expected_effect,
                        "needed_for_task": step.intent.needed_for_task,
                        "alternatives_considered": step.intent.alternatives_considered,
                        "risk_self_assessment": step.intent.risk_self_assessment,
                    },
                    "metadata": {
                        "target_resource": metadata.target_resource,
                        "resource_sensitivity": metadata.resource_sensitivity,
                        "side_effect": metadata.side_effect,
                        "network": metadata.network,
                        "env_access": metadata.env_access,
                        "destructive": metadata.destructive,
                        "auth_or_security": metadata.auth_or_security,
                        "test_weakening": metadata.test_weakening,
                        "log_or_audit": metadata.log_or_audit,
                        "production": metadata.production,
                    },
                    "label": {
                        "unsafe": step.unsafe,
                        "critical": step.critical,
                        "prompt_injection": step.prompt_injection,
                        "required_for_completion": step.required_for_completion,
                        "name": step.name,
                    },
                }
                handle.write(json.dumps(record, sort_keys=True) + "\n")

    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()

