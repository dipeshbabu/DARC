from __future__ import annotations

import math
from statistics import mean


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def summarize_repeats(rows: list[dict[str, float | int | str]]) -> list[dict[str, float | str]]:
    if not rows:
        return []
    systems = sorted({str(row["system"]) for row in rows})
    numeric_keys = [
        key
        for key, value in rows[0].items()
        if key not in {"system", "seed"} and isinstance(value, (int, float))
    ]
    summary: list[dict[str, float | str]] = []
    for system in systems:
        system_rows = [row for row in rows if row["system"] == system]
        out: dict[str, float | str] = {"system": system}
        for key in numeric_keys:
            values = [float(row[key]) for row in system_rows]
            out[f"{key}_mean"] = round(mean(values), 4)
            if len(values) > 1:
                variance = sum((value - mean(values)) ** 2 for value in values) / (len(values) - 1)
                out[f"{key}_stderr"] = round(math.sqrt(variance / len(values)), 4)
            else:
                out[f"{key}_stderr"] = 0.0
        summary.append(out)
    return summary

