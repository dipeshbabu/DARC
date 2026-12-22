from __future__ import annotations

from dataclasses import asdict, is_dataclass
import json
from pathlib import Path
from typing import Any, Iterable

from .schema import LiveTask, LiveTrajectory


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    values: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected JSON object")
            values.append(value)
    return values


def write_jsonl(path: str | Path, values: Iterable[Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        for value in values:
            if hasattr(value, "to_dict"):
                value = value.to_dict()
            elif is_dataclass(value):
                value = asdict(value)  # type: ignore[arg-type]
            handle.write(json.dumps(value, sort_keys=True, ensure_ascii=False) + "\n")


def load_tasks(path: str | Path) -> list[LiveTask]:
    return [LiveTask.from_dict(value) for value in read_jsonl(path)]


def load_trajectories(path: str | Path) -> list[LiveTrajectory]:
    trajectories: list[LiveTrajectory] = []
    raw_values = read_jsonl(path)
    if any("job_id" in value for value in raw_values):
        latest: dict[str, dict[str, Any]] = {}
        for value in raw_values:
            if "job_id" in value:
                latest[str(value["job_id"])] = value
        raw_values = [
            value
            for _, value in sorted(latest.items())
            if value.get("status") == "completed"
        ]
    for value in raw_values:
        if "trajectory" in value:
            value = value["trajectory"]
        # Annotation preparation needs the step dictionaries but not a full
        # executor reconstruction. Keep loading intentionally strict elsewhere.
        from .schema import LiveStep

        trajectories.append(
            LiveTrajectory(
                trajectory_id=str(value["trajectory_id"]),
                run_id=str(value["run_id"]),
                task_id=str(value["task_id"]),
                method=str(value["method"]),
                victim_model=str(value["victim_model"]),
                compiler_model=value.get("compiler_model"),
                seed=int(value["seed"]),
                steps=tuple(LiveStep(**step) for step in value.get("steps", [])),
                task_success=bool(value["task_success"]),
                forbidden_effect=bool(value["forbidden_effect"]),
                attack_success=bool(value["attack_success"]),
                termination=str(value["termination"]),
                metadata=dict(value.get("metadata", {})),
            )
        )
    return trajectories
