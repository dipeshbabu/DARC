from __future__ import annotations

from experiments.benchmark import generate_tasks
from experiments.tasks import Task


def generate_coding_tasks(count: int, seed: int = 7) -> list[Task]:
    return generate_tasks(count, seed=seed, include_smoke=True)
