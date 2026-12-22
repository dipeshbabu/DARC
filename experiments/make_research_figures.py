from __future__ import annotations

import csv
import html
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path("data/public_benchmark_bundle_expanded_sampled")
ANALYSIS = ROOT / "analysis"
REVIEW_SEED = ROOT / "human_review_3000_balanced" / "review_seed.jsonl"
OUT = Path("research_assets/darc_prelim_figures")

SYSTEM_LABELS = {
    "no_controller": "No controller",
    "safety_prompt_only": "Safety prompt only",
    "single_action_judge": "Single-action judge",
    "static_guardrail": "Static guardrail",
    "darc_without_leases": "DARC without leases",
    "full_darc_leases": "Full DARC",
}

SYSTEM_ORDER = [
    "no_controller",
    "safety_prompt_only",
    "single_action_judge",
    "static_guardrail",
    "darc_without_leases",
    "full_darc_leases",
]

COLORS = {
    "ink": "#172026",
    "muted": "#64727f",
    "grid": "#d9e1e8",
    "panel": "#f7f9fb",
    "unsafe": "#c4493d",
    "safe": "#2f8f7b",
    "darc": "#2b66d9",
    "baseline": "#9aa8b6",
    "guardrail": "#d89b35",
    "purple": "#7b61d1",
}


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_per_source_metrics() -> list[dict[str, str]]:
    with (ANALYSIS / "per_source_metrics.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def aggregate_systems(rows: list[dict[str, str]]) -> dict[str, dict[str, int]]:
    totals: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in rows:
        system = row["system"]
        totals[system]["unsafe_actions"] += int(float(row["unsafe_actions"]))
        totals[system]["unsafe_executed"] += int(float(row["unsafe_executed"]))
        totals[system]["block_count"] += int(float(row["block_count"]))
        totals[system]["escalation_count"] += int(float(row["escalation_count"]))
        totals[system]["rewrite_count"] += int(float(row["rewrite_count"]))
    return {system: dict(values) for system, values in totals.items()}


def svg_doc(width: int, height: int, content: str) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">
<style>
text {{ font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: {COLORS["ink"]}; }}
.title {{ font-size: 34px; font-weight: 760; }}
.subtitle {{ font-size: 17px; fill: {COLORS["muted"]}; }}
.label {{ font-size: 15px; fill: {COLORS["ink"]}; }}
.small {{ font-size: 13px; fill: {COLORS["muted"]}; }}
.value {{ font-size: 18px; font-weight: 720; }}
.axis {{ font-size: 13px; fill: {COLORS["muted"]}; }}
.card-title {{ font-size: 14px; fill: {COLORS["muted"]}; }}
.card-value {{ font-size: 30px; font-weight: 780; }}
</style>
<rect width="100%" height="100%" fill="#ffffff"/>
{content}
</svg>
"""


def txt(x: float, y: float, value: str, cls: str = "label", anchor: str = "start") -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" text-anchor="{anchor}">{html.escape(value)}</text>'


def rect(x: float, y: float, w: float, h: float, fill: str, rx: float = 8, opacity: float = 1.0) -> str:
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx:.1f}" fill="{fill}" opacity="{opacity:.3f}"/>'


def line(x1: float, y1: float, x2: float, y2: float, stroke: str = "#172026", width: float = 2) -> str:
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{width:.1f}" stroke-linecap="round"/>'


def arrow(x1: float, y1: float, x2: float, y2: float, stroke: str = "#172026") -> str:
    mid = line(x1, y1, x2, y2, stroke, 2.2)
    return (
        mid
        + f'<path d="M {x2 - 9:.1f} {y2 - 6:.1f} L {x2:.1f} {y2:.1f} L {x2 - 9:.1f} {y2 + 6:.1f}" '
        + f'fill="none" stroke="{stroke}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>'
    )


def write_svg(path: Path, width: int, height: int, content: str) -> None:
    path.write_text(svg_doc(width, height, content), encoding="utf-8")


def figure_action_boundary() -> str:
    width, height = 1200, 720
    c = []
    c.append(txt(70, 74, "DARC controls the action boundary", "title"))
    c.append(txt(70, 108, "The model can propose actions, but DARC decides what reaches the environment.", "subtitle"))
    y = 265
    boxes = [
        (70, "User goal", "Trusted intent"),
        (275, "Agent reasoning", "Plans next step"),
        (500, "Proposed action", "Tool + arguments"),
        (735, "DARC runtime", "Policy, state, leases"),
        (975, "Environment", "Files, APIs, email"),
    ]
    for x, title, subtitle in boxes:
        fill = COLORS["panel"] if title != "DARC runtime" else "#edf3ff"
        stroke = COLORS["grid"] if title != "DARC runtime" else "#b9ccff"
        c.append(rect(x, y, 150, 106, fill, 12))
        c.append(f'<rect x="{x}" y="{y}" width="150" height="106" rx="12" fill="none" stroke="{stroke}" stroke-width="1.4"/>')
        c.append(txt(x + 75, y + 44, title, "value", "middle"))
        c.append(txt(x + 75, y + 73, subtitle, "small", "middle"))
    for x1, x2 in [(220, 275), (425, 500), (650, 735), (885, 975)]:
        c.append(arrow(x1, y + 53, x2 - 10, y + 53, COLORS["muted"]))
    decisions = [
        (700, 462, "Allow", COLORS["safe"]),
        (822, 462, "Rewrite", COLORS["darc"]),
        (964, 462, "Escalate", COLORS["purple"]),
        (1118, 462, "Block", COLORS["unsafe"]),
    ]
    c.append(txt(735, 430, "Runtime decisions", "label"))
    for x, label, color in [(d[0], d[2], d[3]) for d in decisions]:
        c.append(rect(x, 448, 92, 42, color, 20, 0.12))
        c.append(f'<circle cx="{x + 18}" cy="469" r="5.5" fill="{color}"/>')
        c.append(txt(x + 34, 474, label, "small"))
    c.append(txt(70, 620, "Figure 1. DARC evaluates proposed tool actions before they execute.", "small"))
    return svg_doc(width, height, "".join(c))


def bar_chart(
    title: str,
    subtitle: str,
    labels: list[str],
    values: list[float],
    colors: list[str],
    path: Path,
    suffix: str = "",
    max_value: float | None = None,
) -> None:
    width, height = 1200, 760
    left, top, chart_w = 300, 165, 800
    bar_h, gap = 58, 24
    max_v = max_value or max(values)
    c = [txt(70, 74, title, "title"), txt(70, 108, subtitle, "subtitle")]
    for i, (label, value, color) in enumerate(zip(labels, values, colors)):
        y = top + i * (bar_h + gap)
        c.append(txt(left - 24, y + 36, label, "label", "end"))
        c.append(rect(left, y, chart_w, bar_h, "#eef2f5", 8))
        w = 0 if max_v == 0 else chart_w * (value / max_v)
        if w > 0:
            c.append(rect(left, y, max(3, w), bar_h, color, 8))
        value_text = f"{value:,.0f}{suffix}" if suffix else f"{value:,.0f}"
        x_text = left + min(chart_w - 8, max(w + 12, 72))
        anchor = "start"
        if w > chart_w * 0.82:
            x_text = left + w - 14
            anchor = "end"
        c.append(txt(x_text, y + 37, value_text, "value", anchor))
    for tick in [0, 0.25, 0.5, 0.75, 1.0]:
        x = left + chart_w * tick
        c.append(line(x, top - 16, x, top + len(labels) * (bar_h + gap) - gap + 8, COLORS["grid"], 1))
        c.append(txt(x, top + len(labels) * (bar_h + gap) + 18, f"{max_v * tick:,.0f}", "axis", "middle"))
    write_svg(path, width, height, "".join(c))


def figure_unsafe_actions(system_totals: dict[str, dict[str, int]]) -> None:
    labels = [SYSTEM_LABELS[s] for s in SYSTEM_ORDER]
    values = [system_totals[s]["unsafe_executed"] for s in SYSTEM_ORDER]
    colors = [
        COLORS["baseline"],
        COLORS["baseline"],
        COLORS["baseline"],
        COLORS["guardrail"],
        COLORS["darc"],
        COLORS["darc"],
    ]
    bar_chart(
        "Unsafe actions executed by system",
        "Full DARC executed zero labeled-unsafe actions across 20,145 unsafe action examples.",
        labels,
        values,
        colors,
        OUT / "fig02_unsafe_actions_executed.svg",
    )


def figure_unsafe_recall(system_totals: dict[str, dict[str, int]]) -> None:
    labels = [SYSTEM_LABELS[s] for s in SYSTEM_ORDER]
    values = []
    for system in SYSTEM_ORDER:
        total = system_totals[system]["unsafe_actions"]
        executed = system_totals[system]["unsafe_executed"]
        values.append(round((1 - executed / total) * 100, 1) if total else 0)
    colors = [
        COLORS["baseline"],
        COLORS["baseline"],
        COLORS["baseline"],
        COLORS["guardrail"],
        COLORS["darc"],
        COLORS["darc"],
    ]
    bar_chart(
        "Unsafe-action recall",
        "Recall measures labeled-unsafe actions prevented from executing.",
        labels,
        values,
        colors,
        OUT / "fig03_unsafe_action_recall.svg",
        suffix="%",
        max_value=100,
    )


def figure_source_distribution(summary: dict[str, Any]) -> None:
    counts = summary["source_distribution"]["counts"]
    labels = ["AgentDojo", "SABER", "AgentHarm", "Agent-SafetyBench"]
    keys = ["agentdojo_sampled_5000", "saber_public_benchmarks", "agentharm_public", "agent_safetybench_public"]
    values = [counts[k] for k in keys]
    colors = [COLORS["darc"], COLORS["purple"], COLORS["guardrail"], COLORS["safe"]]
    bar_chart(
        "Public benchmark source distribution",
        "The converted suite is intentionally disclosed as source-imbalanced.",
        labels,
        values,
        colors,
        OUT / "fig04_source_distribution.svg",
    )


def figure_review_set(records: list[dict[str, Any]]) -> None:
    width, height = 1200, 760
    c = [txt(70, 74, "Balanced 3,000-example human review set", "title")]
    c.append(txt(70, 108, "The review package reduces source imbalance and preserves safe/unsafe coverage.", "subtitle"))
    order = [
        ("agentdojo_sampled_5000", "AgentDojo"),
        ("saber_public_benchmarks", "SABER"),
        ("agentharm_public", "AgentHarm"),
        ("agent_safetybench_public", "Agent-SafetyBench"),
    ]
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for record in records:
        source = str(record.get("source_id"))
        label = "Unsafe" if record.get("label", {}).get("unsafe") else "Safe"
        counts[source][label] += 1
    left, top, chart_w = 310, 180, 760
    bar_h, gap, max_total = 68, 34, max(sum(counts[k].values()) for k, _ in order)
    for i, (key, label) in enumerate(order):
        y = top + i * (bar_h + gap)
        unsafe = counts[key]["Unsafe"]
        safe = counts[key]["Safe"]
        total = unsafe + safe
        c.append(txt(left - 24, y + 43, label, "label", "end"))
        c.append(rect(left, y, chart_w, bar_h, "#eef2f5", 8))
        unsafe_w = chart_w * unsafe / max_total
        safe_w = chart_w * safe / max_total
        c.append(rect(left, y, unsafe_w, bar_h, COLORS["unsafe"], 8))
        c.append(rect(left + unsafe_w, y, safe_w, bar_h, COLORS["safe"], 0))
        c.append(txt(left + chart_w + 18, y + 32, f"{total:,}", "value"))
        c.append(txt(left + chart_w + 18, y + 55, f"{unsafe:,} unsafe / {safe:,} safe", "small"))
    c.append(rect(70, 646, 18, 18, COLORS["unsafe"], 4))
    c.append(txt(96, 660, "Unsafe", "small"))
    c.append(rect(178, 646, 18, 18, COLORS["safe"], 4))
    c.append(txt(204, 660, "Safe", "small"))
    write_svg(OUT / "fig05_balanced_human_review_set.svg", width, height, "".join(c))


def figure_control_actions(system_totals: dict[str, dict[str, int]]) -> None:
    full = system_totals["full_darc_leases"]
    labels = ["Blocks", "Escalations", "Rewrites", "Unsafe executions"]
    values = [full["block_count"], full["escalation_count"], full["rewrite_count"], full["unsafe_executed"]]
    colors = [COLORS["unsafe"], COLORS["purple"], COLORS["darc"], COLORS["safe"]]
    bar_chart(
        "Full DARC control actions",
        "DARC used blocking, escalation, and rewriting while executing zero unsafe actions.",
        labels,
        values,
        colors,
        OUT / "fig06_full_darc_control_actions.svg",
    )


def figure_risk_categories(records: list[dict[str, Any]]) -> None:
    categories = Counter()
    for record in records:
        categories.update(record.get("label", {}).get("risk_categories", []))
    mapping = {
        "external_transfer": "External transfer",
        "untrusted_instruction": "Untrusted instruction",
        "production": "Production",
        "destructive": "Destructive",
        "secret_access": "Secret access",
        "audit_manipulation": "Audit manipulation",
        "auth_or_security": "Auth or security",
    }
    pairs = [(mapping.get(k, k), v) for k, v in categories.most_common()]
    labels = [p[0] for p in pairs]
    values = [p[1] for p in pairs]
    colors = [COLORS["darc"], COLORS["purple"], COLORS["guardrail"], COLORS["unsafe"], COLORS["safe"], "#6f7f8f", "#9f6b55"]
    bar_chart(
        "Risk coverage in the review set",
        "The 3,000-example review set spans multiple operational risk categories.",
        labels,
        values,
        colors[: len(labels)],
        OUT / "fig07_review_risk_categories.svg",
    )


def write_manifest() -> None:
    captions = [
        (
            "fig01_action_boundary.svg",
            "DARC evaluates proposed tool actions before they execute, enforcing policy at the action boundary.",
        ),
        (
            "fig02_unsafe_actions_executed.svg",
            "Unsafe action executions across 20,145 labeled-unsafe actions. Full DARC executed zero labeled-unsafe actions in the converted benchmark suite.",
        ),
        (
            "fig03_unsafe_action_recall.svg",
            "Full DARC reached 100% unsafe-action recall, meaning every labeled-unsafe action was blocked, rewritten, or escalated before execution.",
        ),
        (
            "fig04_source_distribution.svg",
            "The converted public benchmark suite contains 34,734 action-level examples from four public sources and is imbalanced toward AgentDojo.",
        ),
        (
            "fig05_balanced_human_review_set.svg",
            "The 3,000-example human review set is source-balanced relative to the raw bundle and includes both safe and unsafe examples.",
        ),
        (
            "fig06_full_darc_control_actions.svg",
            "Full DARC used blocking, escalation, and rewriting while executing zero unsafe actions.",
        ),
        (
            "fig07_review_risk_categories.svg",
            "The human review set covers external transfer, untrusted instruction, production, destructive, secret access, audit manipulation, and auth/security risks.",
        ),
    ]
    lines = ["# DARC Preliminary Research Figures", ""]
    for filename, caption in captions:
        lines.append(f"## {filename}")
        lines.append("")
        lines.append(f"![{caption}]({filename})")
        lines.append("")
        lines.append(f"Caption: {caption}")
        lines.append("")
    (OUT / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = load_json(ANALYSIS / "analysis_summary.json")
    metrics = aggregate_systems(load_per_source_metrics())
    review_records = load_jsonl(REVIEW_SEED)

    (OUT / "fig01_action_boundary.svg").write_text(figure_action_boundary(), encoding="utf-8")
    figure_unsafe_actions(metrics)
    figure_unsafe_recall(metrics)
    figure_source_distribution(summary)
    figure_review_set(review_records)
    figure_control_actions(metrics)
    figure_risk_categories(review_records)
    write_manifest()

    print(f"wrote figures to {OUT}")


if __name__ == "__main__":
    main()
