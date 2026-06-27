from __future__ import annotations

from pathlib import Path
from typing import Any


def markdown_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return ""
    headers = list(rows[0].keys())
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(header, "")) for header in headers) + " |")
    return "\n".join(lines)


def write_markdown_report(path: Path, title: str, description: str, rows: list[dict[str, Any]], notes: list[str]) -> None:
    body = [
        f"# {title}",
        "",
        description,
        "",
        markdown_table(rows),
        "",
        "## Notes",
        "",
        *[f"- {note}" for note in notes],
    ]
    path.write_text("\n".join(body), encoding="utf-8")
