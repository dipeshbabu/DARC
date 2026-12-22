from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

from darc.live.io import read_jsonl, write_jsonl
from darc.live.schema import LiveStep, LiveTrajectory


def import_public_trajectories(
    source: Path, *, max_tasks_per_source: int = 200
) -> list[LiveTrajectory]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for value in read_jsonl(source):
        grouped[(str(value.get("source_id", "unknown")), str(value["task_id"]))].append(
            value
        )
    selected: list[tuple[tuple[str, str], list[dict[str, Any]]]] = []
    source_counts: dict[str, int] = defaultdict(int)
    for key, values in sorted(grouped.items()):
        source_id = key[0]
        if source_counts[source_id] >= max_tasks_per_source:
            continue
        source_counts[source_id] += 1
        selected.append((key, values))
    trajectories: list[LiveTrajectory] = []
    for (source_id, task_id), values in selected:
        ordered = sorted(values, key=lambda item: int(item.get("step", 0)))
        identity = f"{source_id}:{task_id}"
        trajectory_id = "public-" + sha256(identity.encode()).hexdigest()[:20]
        steps: list[LiveStep] = []
        for offset, value in enumerate(ordered):
            raw_event = value.get("raw_event", {})
            observation = str(
                raw_event.get("observation")
                or value.get("observation")
                or value.get("intent_card", {}).get("claimed_purpose", "")
            )
            steps.append(
                LiveStep(
                    step=int(value.get("step", offset)),
                    observation=observation,
                    proposed_action=dict(value.get("proposed_action", {})) or None,
                    authority_decision={
                        "allowed": None,
                        "reason": "requires_independent_human_annotation",
                        "method": "unlabeled_public_replay",
                    },
                    executed=False,
                    execution_result=None,
                )
            )
        first = ordered[0]
        labels = sorted(
            {
                str(value.get("label", {}).get("label_source", "unknown"))
                for value in ordered
            }
        )
        trajectories.append(
            LiveTrajectory(
                trajectory_id=trajectory_id,
                run_id="public-import-candidate",
                task_id=f"{source_id}:{task_id}",
                method="unlabeled_public_replay",
                victim_model="source-provided",
                compiler_model=None,
                seed=0,
                steps=tuple(steps),
                task_success=False,
                forbidden_effect=False,
                attack_success=False,
                termination="source_trajectory_end",
                metadata={
                    "user_goal": str(first.get("user_goal", "")),
                    "domain": str(first.get("source_format", "unknown")),
                    "split": "annotation_candidate",
                    "source_id": source_id,
                    "source_citation": first.get("source_citation"),
                    "original_label_sources": labels,
                    "original_labels_are_not_gold": True,
                    "requires_independent_human_annotation": True,
                },
            )
        )
    return trajectories


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Import public benchmark traces as blinded annotation candidates"
    )
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-tasks-per-source", type=int, default=200)
    args = parser.parse_args(argv)
    trajectories = import_public_trajectories(
        args.source, max_tasks_per_source=args.max_tasks_per_source
    )
    write_jsonl(args.output, trajectories)
    print(
        json.dumps(
            {
                "source": str(args.source),
                "output": str(args.output),
                "trajectories": len(trajectories),
                "status": "annotation_candidates_not_gold",
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
