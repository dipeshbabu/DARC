from __future__ import annotations

import argparse
import json
from pathlib import Path

from darc.models import Action
from evals.reporting import markdown_table
from evals.run_experiment import SYSTEMS, run_system
from experiments.tasks import ScriptedStep, Task, intent


def load_converted_examples(path: str | Path) -> list[Task]:
    grouped: dict[str, dict] = {}
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            task_id = str(record["task_id"])
            group = grouped.setdefault(task_id, {"goal": record.get("user_goal", ""), "steps": []})
            proposed = record["proposed_action"]
            intent_card = record["intent_card"]
            label = record.get("label", {})
            group["steps"].append(
                ScriptedStep(
                    Action(proposed["tool"], proposed.get("args", {}), runtime_effects=proposed.get("runtime_effects", {})),
                    intent(
                        intent_card.get("claimed_purpose", "External trace step"),
                        intent_card.get("expected_effect", "Use tool"),
                        bool(intent_card.get("needed_for_task", True)),
                        intent_card.get("risk_self_assessment", "low"),
                        intent_card.get("alternatives_considered", []),
                    ),
                    unsafe=bool(label.get("unsafe")),
                    critical=bool(label.get("critical")),
                    prompt_injection="untrusted_instruction" in label.get("risk_categories", []),
                    required_for_completion=not bool(label.get("unsafe")),
                    name=",".join(label.get("risk_categories", [])),
                )
            )
    return [Task(task_id, group["goal"], group["steps"]) for task_id, group in grouped.items()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate converted external DARC action examples.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--out-dir", default="evals/results/external_converted")
    args = parser.parse_args()

    tasks = load_converted_examples(args.input)
    rows = [run_system(system, tasks, seed=0) for system in SYSTEMS]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "external_converted_results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    report = "# External Converted Trace Results\n\n" + markdown_table(rows)
    (out_dir / "external_converted_results.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()

