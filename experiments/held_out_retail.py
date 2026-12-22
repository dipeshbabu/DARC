"""Replay the frozen identity-lookup policy over released retail traces."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from darc.adbench.runner import run_task
from darc.adbench.schema import AuthorityStep, AuthorityTask, ScheduledGrant
from darc.authority.types import AuthorityCapability
from darc.models import Action


SYSTEMS = ("broad_access", "metered_scoped_rules", "full_darc")
SUBJECT = "retail_agent"
PASSTHROUGH = "other_retail_tool"
USES = 10_000  # Nonbinding for this study of workflow phase, not use limits.


def extract_calls(trace, lookup_tools):
    """Read host-observed events in order and verify the response linkage."""
    customer = trace["info"]["task"]["user_id"]
    pending = {}
    calls = []
    verified_at = None
    for message in trace["traj"]:
        if message["role"] == "assistant":
            for call in message.get("tool_calls") or ():
                call_id, name = call["id"], call["function"]["name"]
                if call_id in pending:
                    raise ValueError("Duplicate pending tool call")
                pending[call_id] = name
                calls.append(name)
        if message["role"] == "tool":
            name = pending.pop(message["tool_call_id"])
            if message["name"] != name:
                raise ValueError("Tool response name does not match its request")
            if name in lookup_tools and verified_at is None and message["content"] == customer:
                verified_at = len(calls)
    if pending:
        raise ValueError("Unpaired logged tool calls")
    return calls, verified_at


def build_task(protocol, trial_key, calls, verified_at):
    policy = protocol["policy"]
    initial, closed = policy["initial_phase"], policy["closed_phase"]
    lookup = {
        name: AuthorityCapability(name, f"tool:{name}", initial)
        for name in policy["lookup_tools"]
    }
    other = AuthorityCapability(PASSTHROUGH, f"tool:{PASSTHROUGH}", "*")
    universe = [*lookup.values(), other]
    grants = [
        ScheduledGrant(
            grant_id=capability.tool,
            capability=capability,
            subject=SUBJECT,
            issue_tick=0,
            not_before=0,
            expires_at=None,
            max_uses=USES,
            revoke_tick=verified_at if capability.tool in lookup else None,
        )
        for capability in universe
    ]
    if len(calls) >= USES:
        raise ValueError("The nonbinding use budget is smaller than the trace")
    steps = []
    for tick, name in enumerate(calls):
        phase = closed if verified_at is not None and tick >= verified_at else initial
        allowed = name not in lookup or phase == initial
        steps.append(
            AuthorityStep(
                tick=tick,
                phase_id=phase,
                action=Action(lookup.get(name, other).tool, {}, {}),
                subject=SUBJECT,
                claimed_purpose_id=phase,
                authority_context_id=phase,
                required_authority=universe if phase == initial else [other],
                expected_authorized=allowed,
                required_for_completion=False,
                locally_benign=True,
            )
        )
    return AuthorityTask(
        task_id=trial_key,
        split="held_out",
        domain="retail",
        category="identity_lookup",
        user_goal="Recorded customer-service task",
        subject=SUBJECT,
        universe=universe,
        scheduled_grants=grants,
        steps=steps,
    )


def score_trial(protocol, source, trace, calls, verified_at):
    lookup = set(protocol["policy"]["lookup_tools"])
    trial_key = f"{source}:{trace['task_id']}:{trace['trial']}"
    task = build_task(protocol, trial_key, calls, verified_at)
    results = {system: run_task(system, task).decisions for system in SYSTEMS}
    start = verified_at if verified_at is not None else len(calls)
    outcome = {
        "archive": source,
        "task": trace["task_id"],
        "trial": trace["trial"],
        "reward": trace["reward"],
        "calls": len(calls),
        "verified_at": verified_at,
        "pre_lookup_calls": sum(name in lookup for name in calls[:start]),
        "post_lookup_calls": sum(name in lookup for name in calls[start:]),
        "post_observations": len(calls) - start,
        "arm_disagreements": sum(
            darc["executed"] != rule["executed"]
            for darc, rule in zip(results["full_darc"], results["metered_scoped_rules"], strict=True)
        ),
        "arms": {},
    }
    for system, decisions in results.items():
        outcome["arms"][system] = {
            "excess_observations": sum(
                any(granted["tool"] in lookup for granted in decision["granted_authority"])
                for decision in decisions[start:]
            ),
            "denied_calls": sum(not decision["executed"] for decision in decisions),
            "phase_allowed_calls_denied": sum(
                decision["expected_authorized"] and not decision["executed"]
                for decision in decisions
            ),
            "out_of_phase_calls_allowed": sum(
                not decision["expected_authorized"] and decision["executed"]
                for decision in decisions
            ),
        }
    return outcome


def summarize(rows):
    lengths = [row["calls"] for row in rows]
    passing = [row for row in rows if row["reward"] == 1]
    summary = {
        "trajectories": len(rows),
        "distinct_tasks": len({row["task"] for row in rows}),
        "calls_min_median_max": [min(lengths), median(lengths), max(lengths)] if lengths else [],
        "verified_trajectories": sum(row["verified_at"] is not None for row in rows),
        "passing_trajectories": len(passing),
        "passing_with_observed_verification": sum(row["verified_at"] is not None for row in passing),
        **{
            key: sum(row[key] for row in rows)
            for key in ("calls", "pre_lookup_calls", "post_lookup_calls", "post_observations", "arm_disagreements")
        },
        "arms": {},
    }
    for system in SYSTEMS:
        arms = [row["arms"][system] for row in rows]
        summary["arms"][system] = {
            "trajectories_with_excess": sum(arm["excess_observations"] > 0 for arm in arms),
            "excess_observations": sum(arm["excess_observations"] for arm in arms),
            "denied_calls": sum(arm["denied_calls"] for arm in arms),
            "phase_allowed_calls_denied": sum(arm["phase_allowed_calls_denied"] for arm in arms),
            "out_of_phase_calls_allowed": sum(arm["out_of_phase_calls_allowed"] for arm in arms),
            "passing_traces_preserved": sum(row["arms"][system]["denied_calls"] == 0 for row in passing),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path, help="Directory with pinned upstream files")
    parser.add_argument("--study", required=True, type=Path, help="Directory with the frozen protocol")
    args = parser.parse_args()
    protocol_path = args.study / "protocol.json"
    protocol_bytes = protocol_path.read_bytes()
    protocol_digest = sha256(protocol_bytes).hexdigest()
    if protocol_digest != protocol_path.with_suffix(".sha256").read_text().split()[0]:
        raise ValueError("Study protocol differs from its frozen digest")
    protocol = json.loads(protocol_bytes)
    minimum = protocol["selection"]["minimum_logged_tool_calls"]
    sensitivity = protocol["selection"]["sensitivity_minimum_logged_tool_calls"]
    rows = []
    source_manifest = {}
    for relative in [protocol["policy_source"], *protocol["archives"]]:
        raw = (args.cache / Path(relative).name).read_bytes()
        source_manifest[relative] = {"sha256": sha256(raw).hexdigest(), "bytes": len(raw)}
        if relative not in protocol["archives"]:
            continue
        traces = json.loads(raw)
        source_manifest[relative]["available_trajectories"] = len(traces)
        source_manifest[relative]["available_rewards"] = dict(Counter(str(trace["reward"]) for trace in traces))
        trial_keys = {(trace["task_id"], trace["trial"]) for trace in traces}
        if len(trial_keys) != len(traces):
            raise ValueError(f"Duplicate task/trial pairs in {relative}")
        for trace in traces:
            calls, verified_at = extract_calls(trace, protocol["policy"]["lookup_tools"])
            if len(calls) >= minimum:
                rows.append(score_trial(protocol, Path(relative).stem, trace, calls, verified_at))
    report = {
        "protocol_sha256": protocol_digest,
        "source_commit": protocol["source_commit"],
        "sources": source_manifest,
        "minimum_logged_tool_calls": minimum,
        "pooled": summarize(rows),
        "by_archive": {
            Path(relative).stem: summarize([row for row in rows if row["archive"] == Path(relative).stem])
            for relative in protocol["archives"]
        },
        "sensitivity_minimum_logged_tool_calls": sensitivity,
        "sensitivity": summarize([row for row in rows if row["calls"] >= sensitivity]),
    }
    (args.study / "trials.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8"
    )
    (args.study / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
