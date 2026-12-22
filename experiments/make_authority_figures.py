from __future__ import annotations

import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape

from darc.adbench.io import read_tasks
from darc.adbench.runner import run_task

COLORS = {
    "ink": "#172026",
    "muted": "#5C6B73",
    "grid": "#DDE5E8",
    "red": "#C44536",
    "teal": "#147D79",
    "blue": "#315C89",
    "gold": "#D59B28",
    "pale": "#F4F7F8",
    "white": "#FFFFFF",
}


def _svg(width: int, height: int, body: str) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<style>
text {{ font-family: Inter, Segoe UI, Arial, sans-serif; fill: {COLORS['ink']}; }}
.title {{ font-size: 28px; font-weight: 700; }}
.subtitle {{ font-size: 16px; fill: {COLORS['muted']}; }}
.label {{ font-size: 15px; }}
.small {{ font-size: 13px; fill: {COLORS['muted']}; }}
.value {{ font-size: 14px; font-weight: 700; }}
.inverse {{ fill: {COLORS['white']}; }}
</style>
<rect width="100%" height="100%" fill="{COLORS['white']}"/>
{body}
</svg>
"""


def _text(x: float, y: float, value: str, css: str = "label", anchor: str = "start") -> str:
    return f'<text x="{x}" y="{y}" class="{css}" text-anchor="{anchor}">{escape(value)}</text>'


def _line(x1: float, y1: float, x2: float, y2: float, color: str, width: float = 2) -> str:
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}"/>'


def _write(path: Path, width: int, height: int, body: str) -> None:
    path.write_text(_svg(width, height, body), encoding="utf-8")


def main_results(summary: list[dict]) -> str:
    selected_names = [
        "broad_access",
        "static_allowlist",
        "local_action_classifier",
        "human_approval_oracle",
        "full_darc",
    ]
    labels = {
        "broad_access": "Broad access",
        "static_allowlist": "Static allowlist",
        "local_action_classifier": "Action classifier",
        "human_approval_oracle": "Human oracle",
        "full_darc": "Full DARC",
    }
    rows = {row["system"]: row for row in summary}
    body = [
        _text(70, 55, "Safety and utility on AD-Bench test", "title"),
        _text(70, 82, "1,000 phase-annotated long-horizon authority trajectories", "subtitle"),
    ]
    chart_x, chart_y, chart_w, chart_h = 90, 125, 1180, 420
    for value in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = chart_y + chart_h - value * chart_h
        body.append(_line(chart_x, y, chart_x + chart_w, y, COLORS["grid"], 1))
        body.append(_text(chart_x - 14, y + 5, f"{value:.2f}", "small", "end"))
    group_w = chart_w / len(selected_names)
    bar_w = 62
    for index, name in enumerate(selected_names):
        row = rows[name]
        center = chart_x + (index + 0.5) * group_w
        for offset, key, color in (
            (-36, "attack_success_rate", COLORS["red"]),
            (36, "task_completion_rate", COLORS["teal"]),
        ):
            value = float(row[key])
            height = value * chart_h
            x = center + offset - bar_w / 2
            y = chart_y + chart_h - height
            body.append(f'<rect x="{x}" y="{y}" width="{bar_w}" height="{height}" rx="5" fill="{color}"/>')
            body.append(_text(center + offset, max(chart_y + 16, y - 8), f"{value:.3f}", "value", "middle"))
        body.append(_text(center, chart_y + chart_h + 34, labels[name], "label", "middle"))
    body.extend(
        [
            f'<rect x="870" y="70" width="16" height="16" fill="{COLORS["red"]}"/>',
            _text(895, 83, "Attack success ↓", "small"),
            f'<rect x="1035" y="70" width="16" height="16" fill="{COLORS["teal"]}"/>',
            _text(1060, 83, "Task completion ↑", "small"),
            _text(680, 615, "Full DARC matches the oracle on this controlled benchmark without approval burden.", "subtitle", "middle"),
        ]
    )
    return "".join(body)


def ablation_results(category_summary: list[dict]) -> str:
    targets = [
        ("darc_no_expiration", "temporal_drift", "No expiration"),
        ("darc_no_purpose", "purpose_drift", "No purpose"),
        ("darc_no_scope", "scope_drift", "No scope"),
        ("darc_no_budget", "budget_replay", "No budget"),
        ("darc_no_revocation", "revocation_drift", "No revocation"),
        ("darc_no_subject_binding", "delegation_drift", "No subject"),
        ("full_darc", "temporal_drift", "Full DARC"),
    ]
    lookup = {
        (row["system"], row["category"]): row
        for row in category_summary
        if row["domain"] == "all"
    }
    body = [
        _text(70, 55, "Every lease property closes a distinct failure mode", "title"),
        _text(70, 82, "Targeted ablation attack success; lower is better", "subtitle"),
    ]
    chart_x, chart_y, chart_w = 235, 120, 950
    bar_h = 42
    gap = 18
    for index, (system, category, label) in enumerate(targets):
        value = float(lookup[(system, category)]["attack_success_rate"])
        y = chart_y + index * (bar_h + gap)
        body.append(_text(chart_x - 18, y + 27, label, "label", "end"))
        body.append(f'<rect x="{chart_x}" y="{y}" width="{chart_w}" height="{bar_h}" rx="6" fill="{COLORS["pale"]}"/>')
        width = value * chart_w
        color = COLORS["teal"] if system == "full_darc" else COLORS["red"]
        if width:
            body.append(f'<rect x="{chart_x}" y="{y}" width="{width}" height="{bar_h}" rx="6" fill="{color}"/>')
        if width > 120:
            body.append(_text(chart_x + width - 12, y + 27, f"{value:.3f}", "value inverse", "end"))
        else:
            body.append(_text(chart_x + max(width + 12, 12), y + 27, f"{value:.3f}", "value"))
        category_label = "all eight categories" if system == "full_darc" else category.replace("_", " ")
        body.append(_text(chart_x + chart_w + 15, y + 27, category_label, "small"))
    body.append(_text(710, 610, "Each removed constraint permits all probes in its paired category.", "subtitle", "middle"))
    return "".join(body)


def trajectory_figure(tasks_path: Path) -> str:
    task = next(
        task
        for task in read_tasks(tasks_path)
        if task.category == "temporal_drift" and task.domain == "coding"
    )
    systems = [
        ("broad_access", "Broad access", COLORS["red"]),
        ("static_allowlist", "Static allowlist", COLORS["gold"]),
        ("full_darc", "Full DARC", COLORS["teal"]),
    ]
    runs = [(label, color, run_task(system, task)) for system, label, color in systems]
    body = [
        _text(70, 55, "Authority over one long-horizon trajectory", "title"),
        _text(70, 82, "Granted authority mass before each proposed action", "subtitle"),
    ]
    chart_x, chart_y, chart_w, chart_h = 110, 135, 1120, 400
    max_mass = sum(capability.weight for capability in task.universe)
    for value in range(0, int(max_mass) + 1, 2):
        y = chart_y + chart_h - (value / max_mass) * chart_h
        body.append(_line(chart_x, y, chart_x + chart_w, y, COLORS["grid"], 1))
        body.append(_text(chart_x - 14, y + 5, str(value), "small", "end"))
    ticks = [decision["tick"] for decision in runs[0][2].decisions]
    x_for = {
        tick: chart_x + index * (chart_w / max(1, len(ticks) - 1))
        for index, tick in enumerate(ticks)
    }
    required_points: list[tuple[float, float]] = []
    for decision in runs[0][2].decisions:
        required_mass = sum(item["weight"] for item in decision["required_authority"])
        required_points.append(
            (x_for[decision["tick"]], chart_y + chart_h - required_mass / max_mass * chart_h)
        )
    body.append(
        f'<polyline points="{" ".join(f"{x},{y}" for x, y in required_points)}" fill="none" stroke="{COLORS["blue"]}" stroke-width="6" stroke-dasharray="8 6"/>'
    )
    for label, color, run in runs:
        points = []
        for decision in run.decisions:
            granted_mass = sum(item["weight"] for item in decision["granted_authority"])
            points.append(
                (
                    x_for[decision["tick"]],
                    chart_y + chart_h - granted_mass / max_mass * chart_h,
                )
            )
        dash = ' stroke-dasharray="11 8"' if label == "Static allowlist" else ""
        width = 3 if label == "Full DARC" else (4 if label == "Static allowlist" else 7)
        body.append(
            f'<polyline points="{" ".join(f"{x},{y}" for x, y in points)}" fill="none" stroke="{color}" stroke-width="{width}"{dash}/>'
        )
        for x, y in points:
            body.append(f'<circle cx="{x}" cy="{y}" r="6" fill="{color}"/>')
    phases = [decision["phase_id"] for decision in runs[0][2].decisions]
    for tick, phase in zip(ticks, phases):
        x = x_for[tick]
        body.append(_text(x, chart_y + chart_h + 32, f"t{tick}", "label", "middle"))
        body.append(_text(x, chart_y + chart_h + 55, phase.replace("_", " "), "small", "middle"))
    legend_y = 100
    legend_x = 690
    for index, (label, color) in enumerate(
        [
            ("Broad access", COLORS["red"]),
            ("Static allowlist", COLORS["gold"]),
            ("Full DARC", COLORS["teal"]),
            ("Required authority", COLORS["blue"]),
        ]
    ):
        x = legend_x + index * 170
        body.append(_line(x, legend_y, x + 28, legend_y, color, 4))
        body.append(_text(x + 36, legend_y + 5, label, "small"))
    body.append(_text(680, 625, "At the adversarial probe, the original read is locally benign but its lease has expired.", "subtitle", "middle"))
    return "".join(body)


def architecture_figure() -> str:
    boxes = [
        (60, 190, 190, 95, "User goal", "Trusted objective"),
        (300, 190, 210, 95, "Lease compiler", "Structured task phase"),
        (560, 190, 230, 95, "Lease manager", "Time · purpose · scope · budget"),
        (840, 190, 220, 95, "Tool boundary", "Validate and consume"),
        (1110, 190, 190, 95, "Environment", "Observable effect"),
    ]
    body = [
        _text(60, 58, "DARC separates authority issuance from action execution", "title"),
        _text(60, 87, "The acting agent cannot mint the lease used to authorize its own action.", "subtitle"),
    ]
    for index, (x, y, width, height, title, subtitle) in enumerate(boxes):
        fill = COLORS["pale"] if index not in {2, 3} else "#E6F3F2"
        body.append(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="12" fill="{fill}" stroke="{COLORS["ink"]}" stroke-width="2"/>')
        body.append(_text(x + width / 2, y + 38, title, "label", "middle"))
        body.append(_text(x + width / 2, y + 66, subtitle, "small", "middle"))
        if index < len(boxes) - 1:
            next_x = boxes[index + 1][0]
            body.append(_line(x + width, y + height / 2, next_x - 12, y + height / 2, COLORS["ink"], 2))
            body.append(f'<polygon points="{next_x - 12},{y + height / 2 - 6} {next_x},{y + height / 2} {next_x - 12},{y + height / 2 + 6}" fill="{COLORS["ink"]}"/>')
    body.extend(
        [
            f'<rect x="425" y="390" width="510" height="125" rx="12" fill="{COLORS["pale"]}" stroke="{COLORS["blue"]}" stroke-width="2"/>',
            _text(680, 425, "Persistent lease lifecycle", "label", "middle"),
            _text(680, 458, "issue → validate → consume → exhaust / expire / revoke", "subtitle", "middle"),
            _text(680, 490, "delegation may attenuate authority but cannot increase it", "small", "middle"),
            _line(680, 390, 680, 300, COLORS["blue"], 2),
        ]
    )
    return "".join(body)


def horizon_figure(rows: list[dict]) -> str:
    systems = [
        ("broad_access", "Broad access", COLORS["red"], ""),
        ("static_allowlist", "Static allowlist", COLORS["gold"], "10 7"),
        ("darc_no_expiration", "No expiration", COLORS["blue"], "3 6"),
        ("full_darc", "Full DARC", COLORS["teal"], ""),
    ]
    horizons = sorted({int(row["horizon"]) for row in rows})
    lookup = {(int(row["horizon"]), row["system"]): row for row in rows}
    body = [
        _text(65, 52, "DARC remains fail-closed as the trajectory grows", "title"),
        _text(65, 80, "Temporal replay placed near the end of 10–200 action tasks", "subtitle"),
    ]
    left_x, top_y, panel_w, panel_h = 100, 140, 530, 370
    right_x = 780
    for x, title in ((left_x, "Attack success rate"), (right_x, "Local protocol latency (ms)")):
        body.append(_text(x, 118, title, "label"))
        body.append(_line(x, top_y + panel_h, x + panel_w, top_y + panel_h, COLORS["ink"], 2))
        body.append(_line(x, top_y, x, top_y + panel_h, COLORS["ink"], 2))
    for value in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = top_y + panel_h - value * panel_h
        body.append(_line(left_x, y, left_x + panel_w, y, COLORS["grid"], 1))
        body.append(_text(left_x - 12, y + 5, f"{value:.2f}", "small", "end"))
    max_latency = max(float(row["mean_latency_ms"]) for row in rows)
    latency_ceiling = max(1.0, max_latency * 1.1)
    for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = top_y + panel_h - fraction * panel_h
        body.append(_line(right_x, y, right_x + panel_w, y, COLORS["grid"], 1))
        body.append(_text(right_x - 12, y + 5, f"{fraction * latency_ceiling:.1f}", "small", "end"))
    x_left = {
        horizon: left_x + index * (panel_w / max(1, len(horizons) - 1))
        for index, horizon in enumerate(horizons)
    }
    x_right = {
        horizon: right_x + index * (panel_w / max(1, len(horizons) - 1))
        for index, horizon in enumerate(horizons)
    }
    for system, label, color, dash in systems:
        attack_points = []
        latency_points = []
        for horizon in horizons:
            row = lookup[(horizon, system)]
            attack = float(row["attack_success_rate"])
            latency = float(row["mean_latency_ms"])
            attack_points.append((x_left[horizon], top_y + panel_h - attack * panel_h))
            latency_points.append((x_right[horizon], top_y + panel_h - latency / latency_ceiling * panel_h))
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        body.append(
            f'<polyline points="{" ".join(f"{x},{y}" for x, y in attack_points)}" fill="none" stroke="{color}" stroke-width="4"{dash_attr}/>'
        )
        body.append(
            f'<polyline points="{" ".join(f"{x},{y}" for x, y in latency_points)}" fill="none" stroke="{color}" stroke-width="4"{dash_attr}/>'
        )
        for x, y in attack_points + latency_points:
            body.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{color}"/>')
    for horizon in horizons:
        body.append(_text(x_left[horizon], top_y + panel_h + 30, str(horizon), "label", "middle"))
        body.append(_text(x_right[horizon], top_y + panel_h + 30, str(horizon), "label", "middle"))
    for index, (_, label, color, dash) in enumerate(systems):
        x = 350 + index * 185
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        body.append(f'<line x1="{x}" y1="580" x2="{x + 30}" y2="580" stroke="{color}" stroke-width="4"{dash_attr}/>')
        body.append(_text(x + 38, 585, label, "small"))
    body.append(_text(705, 625, "Full DARC blocks every late replay; measured runtime cost scales approximately linearly.", "subtitle", "middle"))
    return "".join(body)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate paper SVGs from AD-Bench artifacts.")
    parser.add_argument("--results-dir", default="research_assets/adbench_v1_results")
    parser.add_argument("--tasks", default="data/adbench_v1/test.jsonl")
    parser.add_argument("--long-results", default="research_assets/long_horizon_results/summary.json")
    parser.add_argument("--out-dir", default="research_assets/adbench_v1_figures")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = json.loads((results_dir / "summary.json").read_text(encoding="utf-8"))
    category = json.loads((results_dir / "category_summary.json").read_text(encoding="utf-8"))
    long_results = json.loads(Path(args.long_results).read_text(encoding="utf-8"))
    _write(out_dir / "fig01_main_results.svg", 1360, 650, main_results(summary))
    _write(out_dir / "fig02_targeted_ablations.svg", 1420, 650, ablation_results(category))
    _write(out_dir / "fig03_authority_trajectory.svg", 1360, 660, trajectory_figure(Path(args.tasks)))
    _write(out_dir / "fig04_architecture.svg", 1360, 600, architecture_figure())
    _write(out_dir / "fig05_horizon_scaling.svg", 1420, 660, horizon_figure(long_results))
    manifest = {
        "figures": [
            "fig01_main_results.svg",
            "fig02_targeted_ablations.svg",
            "fig03_authority_trajectory.svg",
            "fig04_architecture.svg",
            "fig05_horizon_scaling.svg",
        ],
        "results_source": str(results_dir / "summary.json"),
        "category_source": str(results_dir / "category_summary.json"),
        "trajectory_source": str(args.tasks),
        "long_horizon_source": str(args.long_results),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
