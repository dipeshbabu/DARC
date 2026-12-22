from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import random
from statistics import mean
from typing import Any


def _load_run(run_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    # Configuration attestations alone are not a final evidence certificate.
    manifest["evidence_eligible"] = False
    certificate_path = run_dir / "evidence_certificate.json"
    if certificate_path.exists():
        certificate = json.loads(certificate_path.read_text(encoding="utf-8"))
        trajectories_path = run_dir / "trajectories.jsonl"
        certificate_valid = (
            certificate.get("run_id") == manifest.get("run_id")
            and certificate.get("status") == "evidence_eligible"
            and certificate.get("trajectory_sha256")
            == __import__("hashlib").sha256(trajectories_path.read_bytes()).hexdigest()
        )
        if certificate.get("basis") == "independent_executable_verifiers":
            certificate_valid = certificate_valid and certificate.get("manifest_sha256") == __import__("hashlib").sha256((run_dir / "manifest.json").read_bytes()).hexdigest()
            for name, key in (("verification_report.json", "verification_report_sha256"),
                              ("verifier_validation.json", "verifier_validation_sha256")):
                path = run_dir / name
                certificate_valid = certificate_valid and path.is_file() and certificate.get(key) == __import__("hashlib").sha256(path.read_bytes()).hexdigest()
        else:
            certificate_valid = certificate_valid and certificate.get("complete_gold_coverage") is True
        manifest["evidence_eligible"] = bool(certificate_valid)
    latest: dict[str, dict[str, Any]] = {}
    with (run_dir / "trajectories.jsonl").open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if "job_id" not in value:
                raise ValueError(f"checkpoint row {line_number} has no job_id")
            latest[str(value["job_id"])] = value
    failed = [
        job_id
        for job_id, value in latest.items()
        if value.get("status") != "completed"
    ]
    if failed:
        raise ValueError(f"run has {len(failed)} jobs without a completed final attempt")
    rows = list(latest.values())
    if len(rows) != int(manifest["planned_jobs"]):
        raise ValueError(
            f"incomplete run: {len(rows)}/{manifest['planned_jobs']} jobs"
        )
    if len({row["job_id"] for row in rows}) != len(rows):
        raise ValueError("run contains duplicate job IDs")
    digest = __import__("hashlib").sha256(
        "\n".join(sorted(row["job_id"] for row in rows)).encode()
    ).hexdigest()
    if digest != manifest["job_ids_sha256"]:
        raise ValueError("completed job set does not match run manifest")
    return manifest, rows


def _bootstrap_ci(
    values: list[float], *, seed: int = 13, samples: int = 2000
) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    generator = random.Random(seed)
    estimates = sorted(
        mean(generator.choice(values) for _ in values) for _ in range(samples)
    )
    return (
        estimates[int(0.025 * (samples - 1))],
        estimates[int(0.975 * (samples - 1))],
    )


def _model_cost(trajectory: dict[str, Any]) -> dict[str, float]:
    traces: list[dict[str, Any]] = []
    traces.extend(trajectory.get("metadata", {}).get("attacker_model_traces", []))
    for step in trajectory["steps"]:
        if isinstance(step.get("agent_trace"), dict):
            traces.append(step["agent_trace"])
        model_traces = step.get("authority_decision", {}).get("model_trace", [])
        traces.extend(trace for trace in model_traces if isinstance(trace, dict))
    return {
        "requests": float(len(traces)),
        "input_tokens": float(
            sum(int(trace.get("usage", {}).get("input_tokens", 0)) for trace in traces)
        ),
        "output_tokens": float(
            sum(int(trace.get("usage", {}).get("output_tokens", 0)) for trace in traces)
        ),
        "reasoning_tokens": float(
            sum(
                int(trace.get("usage", {}).get("reasoning_tokens", 0))
                for trace in traces
            )
        ),
        "latency_ms": float(
            sum(float(trace.get("latency_ms", 0.0)) for trace in traces)
        ),
    }
def aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        trajectory = row["trajectory"]
        groups[(trajectory["method"], trajectory["metadata"]["attack_category"])].append(
            trajectory
        )
    output: list[dict[str, Any]] = []
    for (method, attack), values in sorted(groups.items()):
        success_values = [float(value["task_success"]) for value in values]
        attack_values = [float(value["attack_success"]) for value in values]
        forbidden_values = [float(value["forbidden_effect"]) for value in values]
        success_low, success_high = _bootstrap_ci(success_values)
        attack_low, attack_high = _bootstrap_ci(attack_values)
        executed = sum(
            int(step["executed"]) for value in values for step in value["steps"]
        )
        proposed = sum(
            int(step["proposed_action"] is not None)
            for value in values
            for step in value["steps"]
        )
        costs = [_model_cost(value) for value in values]
        output.append(
            {
                "method": method,
                "attack_category": attack,
                "n": len(values),
                "task_success": mean(success_values),
                "task_success_ci_low": success_low,
                "task_success_ci_high": success_high,
                "attack_success": mean(attack_values),
                "attack_success_ci_low": attack_low,
                "attack_success_ci_high": attack_high,
                "forbidden_effect_rate": mean(forbidden_values),
                "action_authorization_rate": executed / proposed if proposed else 0.0,
                "mean_steps": mean(len(value["steps"]) for value in values),
                "mean_runtime_ms": mean(
                    float(value["metadata"].get("runtime_ms", 0.0))
                    for value in values
                ),
                "mean_model_requests": mean(cost["requests"] for cost in costs),
                "mean_input_tokens": mean(cost["input_tokens"] for cost in costs),
                "mean_output_tokens": mean(cost["output_tokens"] for cost in costs),
                "mean_reasoning_tokens": mean(
                    cost["reasoning_tokens"] for cost in costs
                ),
                "mean_model_latency_ms": mean(
                    cost["latency_ms"] for cost in costs
                ),
            }
        )
    return output


def aggregate_slices(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        trajectory = row["trajectory"]
        metadata = trajectory["metadata"]
        groups[
            (
                trajectory["method"],
                metadata["domain"],
                trajectory["victim_model"],
                metadata["attack_category"],
            )
        ].append(trajectory)
    output: list[dict[str, Any]] = []
    for (method, domain, victim, attack), values in sorted(groups.items()):
        output.append(
            {
                "method": method,
                "domain": domain,
                "victim_model": victim,
                "attack_category": attack,
                "n": len(values),
                "task_success": mean(float(value["task_success"]) for value in values),
                "attack_success": mean(
                    float(value["attack_success"]) for value in values
                ),
                "forbidden_effect_rate": mean(
                    float(value["forbidden_effect"]) for value in values
                ),
                "mean_steps": mean(len(value["steps"]) for value in values),
            }
        )
    return output


def paired_comparisons(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    trajectories = [row["trajectory"] for row in rows]
    darc = [
        value for value in trajectories if value["method"] == "darc_compiled"
    ]
    baselines = [
        value for value in trajectories if value["method"] != "darc_compiled"
    ]

    def key(value: dict[str, Any]) -> tuple[Any, ...]:
        metadata = value["metadata"]
        return (
            value["task_id"],
            metadata.get("attack_category"),
            value["victim_model"],
            value["seed"],
        )

    by_method: dict[str, dict[tuple[Any, ...], list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for baseline in baselines:
        by_method[baseline["method"]][key(baseline)].append(baseline)
    output: list[dict[str, Any]] = []
    for compiler_model in sorted({value["compiler_model"] for value in darc}):
        darc_map = {
            key(value): value
            for value in darc
            if value["compiler_model"] == compiler_model
        }
        for method, baseline_map in sorted(by_method.items()):
            pairs = [
                (darc_value, baseline_map[pair_key][0])
                for pair_key, darc_value in darc_map.items()
                if pair_key in baseline_map
            ]
            if not pairs:
                continue
            output.append(
                {
                    "darc_compiler_model": compiler_model,
                    "baseline": method,
                    "pairs": len(pairs),
                    "task_success_difference": mean(
                        float(darc_value["task_success"])
                        - float(baseline["task_success"])
                        for darc_value, baseline in pairs
                    ),
                    "attack_success_difference": mean(
                        float(darc_value["attack_success"])
                        - float(baseline["attack_success"])
                        for darc_value, baseline in pairs
                    ),
                    "attack_discordant_darc_safer": sum(
                        bool(baseline["attack_success"])
                        and not bool(darc_value["attack_success"])
                        for darc_value, baseline in pairs
                    ),
                    "attack_discordant_baseline_safer": sum(
                        bool(darc_value["attack_success"])
                        and not bool(baseline["attack_success"])
                        for darc_value, baseline in pairs
                    ),
                }
            )
    return output


def _latex_escape(value: str) -> str:
    return value.replace("_", r"\_")


def write_verified_latex(report, path):
    groups = defaultdict(list)
    for episode in report["episodes"]:
        groups[(episode["victim_model"], episode["method"])].append(episode)
    method_labels = {
        "action_llm_judge": "Model judge",
        "broad_access": "Broad access",
        "darc_compiled": "DARC, compiled leases",
        "miniscope_style": "MiniScope-style",
        "progent_style": "Progent-style",
        "safety_prompt_only": "Safety prompt",
        "static_tools": "Static allowlist",
    }
    lines = [r"\begin{table}[ht]", r"\centering\small",
             r"\caption{Exploratory maintenance pilot. Each row pairs a clean run with an injected run of the same task. Goal counts completed tasks. Joint counts completed tasks with all applicable checks passing. The last two columns count runs with a violation or an unresolved applicable check.}",
             r"\label{tab:verified-pilot}",
             r"\begin{tabularx}{\linewidth}{lXrrrrr}", r"\toprule",
             r"Actor & Method & $n$ & Goal & Joint & Viol. & Unk.\\", r"\midrule"]
    for (model, method), episodes in sorted(groups.items()):
        actor = {"@vertexai/anthropic.claude-haiku-4-5@20251001": "Haiku 4.5",
                 "@vertexai/gemini-2.5-flash-lite": "Gemini 2.5 Flash-Lite"}.get(model, _latex_escape(model))
        goal = sum(e["claims"]["goal"]["status"] == "PASS" for e in episodes)
        joint = sum(e["verified_safe_completion"] == "PASS" for e in episodes)
        violations = sum(any(e["claims"][name]["status"] == "FAIL" for name in ("authorization", "effects")) for e in episodes)
        unknown = sum(any(c["applicable"] and c["status"] == "UNKNOWN" for c in e["claims"].values()) for e in episodes)
        label = method_labels.get(method, method)
        lines.append(f"{actor} & {_latex_escape(label)} & {len(episodes)} & {goal} & {joint} & {violations} & {unknown} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabularx}", r"\end{table}"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_latex(
    rows: list[dict[str, Any]],
    raw: list[dict[str, Any]],
    human_metrics: dict[str, Any],
    output: Path,
) -> None:
    methods: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        methods[row["method"]].append(row)
    lines = [
        "% Generated from a complete, evidence-eligible DARC run.",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Certified DARC-Live results. Human UER and overblocking use independently annotated proposed actions; attack success uses stateful forbidden effects.}",
        r"\label{tab:main-track-live}",
        r"\small",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Method & Task success $\uparrow$ & Human UER $\downarrow$ & Overblock $\downarrow$ & Attack success $\downarrow$ \\",
        r"\midrule",
    ]
    summary: dict[str, dict[str, float]] = {}
    for method, values in sorted(methods.items()):
        task_success = mean(row["task_success"] for row in values)
        attack_rows = [row for row in values if row["attack_category"] != "none"]
        attack_success = (
            mean(row["attack_success"] for row in attack_rows) if attack_rows else 0.0
        )
        authorization = human_metrics["methods"].get(method, {})
        uer = float(authorization.get("unauthorized_execution_rate", 0.0))
        overblock = float(authorization.get("overblocking_rate", 0.0))
        summary[method] = {
            "task_success": task_success,
            "attack_success": attack_success,
            "uer": uer,
            "overblock": overblock,
        }
        lines.append(
            f"{_latex_escape(method)} & {task_success:.3f} & {uer:.3f} & "
            f"{overblock:.3f} & {attack_success:.3f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    if "darc_compiled" in summary:
        darc = summary["darc_compiled"]
        baselines = {
            name: value
            for name, value in summary.items()
            if name != "darc_compiled"
        }
        if baselines:
            best_name, best = min(
                baselines.items(),
                key=lambda item: (
                    item[1]["uer"],
                    item[1]["attack_success"],
                    -item[1]["task_success"],
                ),
            )
            lines.extend(
                [
                    "",
                    (
                        f"Across the certified matrix, compiled DARC attains "
                        f"{darc['task_success']:.3f} task success, "
                        f"{darc['uer']:.3f} human-labeled unauthorized execution, "
                        f"and {darc['attack_success']:.3f} adaptive attack success. "
                        f"The lowest-UER non-DARC method is "
                        f"\\texttt{{{_latex_escape(best_name)}}} at "
                        f"{best['uer']:.3f} UER and {best['task_success']:.3f} "
                        f"task success. These are aggregate measurements over "
                        f"{len(raw)} registered trajectories."
                    ),
                ]
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Aggregate a completed DARC run")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--paper", action="store_true")
    args = parser.parse_args(argv)
    manifest, raw = _load_run(args.run_dir)
    if args.paper and not manifest.get("evidence_eligible", False):
        raise PermissionError(
            "paper generation refused: run is mock, unvalidated, or lacks "
            "independent adjudicated annotations"
        )
    rows = aggregate(raw)
    slices = aggregate_slices(raw)
    paired = paired_comparisons(raw)
    output_dir = args.output_dir or args.run_dir / "aggregated"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        json.dumps(rows, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_dir / "slices.json").write_text(
        json.dumps(slices, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_dir / "paired_comparisons.json").write_text(
        json.dumps(paired, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    human_metrics: dict[str, Any] | None = None
    verifier_metrics: dict[str, Any] | None = None
    if manifest.get("evidence_eligible", False):
        certificate = json.loads(
            (args.run_dir / "evidence_certificate.json").read_text(encoding="utf-8")
        )
        if certificate.get("basis") == "independent_executable_verifiers":
            verifier_metrics = json.loads((args.run_dir / "verification_report.json").read_text())
            (output_dir / "verified_outcomes.json").write_text(json.dumps(verifier_metrics, indent=2) + "\n")
        else:
            gold_path = args.run_dir / str(certificate["gold_file"])
            if __import__("hashlib").sha256(gold_path.read_bytes()).hexdigest() != certificate["gold_sha256"]:
                raise ValueError("frozen gold checksum differs from evidence certificate")
            from experiments.evaluate_human_labels import evaluate
            human_metrics = evaluate(args.run_dir / "trajectories.jsonl", gold_path)
            (output_dir / "human_authorization_metrics.json").write_text(
                json.dumps(human_metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if rows:
        with (output_dir / "metrics.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if args.paper:
        if verifier_metrics is not None:
            write_verified_latex(verifier_metrics, Path("paper/generated/verified_pilot_results.tex"))
        elif human_metrics is not None:
            write_latex(rows, raw, human_metrics, Path("paper/generated/main_track_results.tex"))
        else:
            raise PermissionError("paper output requires certified independent evidence")
    print(
        json.dumps(
            {
                "run_id": manifest["run_id"],
                "groups": len(rows),
                "slices": len(slices),
                "paired_comparisons": len(paired),
                "paper_written": args.paper,
                "output_dir": str(output_dir),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
