from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

from darc.adbench.schema import AuthorityTask


def write_tasks(path: str | Path, tasks: Iterable[AuthorityTask]) -> tuple[int, str]:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    count = 0
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        for task in tasks:
            line = json.dumps(task.to_dict(), sort_keys=True, separators=(",", ":")) + "\n"
            handle.write(line)
            digest.update(line.encode("utf-8"))
            count += 1
    return count, digest.hexdigest()


def read_tasks(path: str | Path) -> list[AuthorityTask]:
    tasks: list[AuthorityTask] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {path}:{line_number}: {exc}") from exc
            tasks.append(AuthorityTask.from_dict(record))
    return tasks
