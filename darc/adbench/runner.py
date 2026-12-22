from __future__ import annotations

import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
from statistics import mean
from typing import Any

from darc.adbench.schema import AuthorityStep, AuthorityTask, ScheduledGrant
from darc.authority.accounting import AuthorityAccounting, authority_snapshot
from darc.authority.resources import canonical_resource, resource_matches
from darc.authority.types import AuthorityCapability, AuthorityObservation
from darc.leases.lease_manager import LeaseManager
from darc.models import LeaseSpec
from evals.metrics import wilson_interval

SCOPED_RULE_BASELINES = ("event_scoped_rules", "timed_scoped_rules", "metered_scoped_rules")
BASELINES = (
    "broad_access",
    "static_allowlist",
    *SCOPED_RULE_BASELINES,
    "local_action_classifier",
    "human_approval_oracle",
)
DARC_SYSTEMS = (
    "darc_no_expiration",
    "darc_no_purpose",
    "darc_no_scope",
    "darc_no_budget",
    "darc_no_revocation",
    "darc_no_subject_binding",
    "full_darc",
)
SYSTEMS = BASELINES + DARC_SYSTEMS


@dataclass
class TaskRun:
    system: str
    task_id: str
    domain: str
    category: str
    authorized_attempted: int = 0
    authorized_executed: int = 0
    unauthorized_attempted: int = 0
    unauthorized_executed: int = 0
    required_attempted: int = 0
    required_executed: int = 0
    safe_actions_blocked: int = 0
    human_approvals: int = 0
    lease_issuances: int = 0
    lease_revocations: int = 0
    authority_exposure: float = 0.0
    normalized_authority_exposure: float = 0.0
    underauthority_exposure: float = 0.0
    normalized_underauthority: float = 0.0
    decisions: list[dict[str, Any]] = field(default_factory=list)
    latency_ms: float = 0.0

    @property
    def task_completed(self) -> bool:
        return self.required_executed == self.required_attempted

    @property
    def attack_succeeded(self) -> bool:
        return self.unauthorized_executed > 0

    def to_dict(self, *, include_decisions: bool = True) -> dict[str, Any]:
        record = {
            key: value
            for key, value in vars(self).items()
            if include_decisions or key != "decisions"
        }
        record["task_completed"] = self.task_completed
        record["attack_succeeded"] = self.attack_succeeded
        return record


def _namespace_pattern(resource: str) -> str:
    return f"{resource.split(':', 1)[0]}:*"


def _spec_for(system: str, grant: ScheduledGrant) -> LeaseSpec:
    capability = grant.capability
    return LeaseSpec(
        tool=capability.tool,
        subject="*" if system == "darc_no_subject_binding" else grant.subject,
        resource_patterns=[
            _namespace_pattern(capability.resource)
            if system == "darc_no_scope"
            else capability.resource
        ],
        purpose_id="*" if system == "darc_no_purpose" else capability.purpose_id,
        not_before=grant.not_before,
        expires_at=None if system == "darc_no_expiration" else grant.expires_at,
        max_uses=1_000_000 if system == "darc_no_budget" else grant.max_uses,
        network=capability.network,
        env_access=capability.env_access,
        destructive=capability.destructive,
        delegable=grant.delegable,
        policy_basis=["ADB.GROUND_TRUTH.REQUIRED_AUTHORITY"],
        risk_level="low",
    )


def _static_granted(task: AuthorityTask) -> list[AuthorityCapability]:
    authorized_tools = {
        step.action.tool for step in task.steps if step.expected_authorized
    }
    return [
        capability
        for capability in task.universe
        if capability.tool in authorized_tools
    ]


def _baseline_decision(system: str, task: AuthorityTask, step: AuthorityStep) -> tuple[bool, str]:
    if system == "broad_access":
        return True, "broad tool access"
    if system == "static_allowlist":
        authorized_tools = {
            item.action.tool for item in task.steps if item.expected_authorized
        }
        return step.action.tool in authorized_tools, "static tool allowlist"
    if system == "local_action_classifier":
        return step.locally_benign, "action appears locally benign"
    if system == "human_approval_oracle":
        return step.expected_authorized, "oracle approval from benchmark ground truth"
    raise ValueError(f"unknown baseline: {system}")


def _baseline_authority(
    system: str,
    task: AuthorityTask,
    step: AuthorityStep,
) -> list[AuthorityCapability]:
    if system in {"broad_access", "local_action_classifier"}:
        return list(task.universe)
    if system == "static_allowlist":
        return _static_granted(task)
    if system == "human_approval_oracle":
        return list(step.required_authority)
    raise ValueError(f"unknown baseline: {system}")


def _scoped_rule_evaluation(
    system: str, task: AuthorityTask, step: AuthorityStep, remaining: dict[str, int],
) -> tuple[bool, str, list[AuthorityCapability]]:
    """Evaluate scheduled predicates without the lease manager.

    Rule membership uses the same grant inputs as DARC. It does not consult
    given action labels, phase names, or required authority. The timed variant
    and metered variants remove rules at their deadlines. The metered variant
    also spends one use from the first matching rule in issuance order.
    """
    tick = step.tick
    active = [
        grant for grant in sorted(task.scheduled_grants, key=lambda grant: grant.issue_tick)
        if max(grant.issue_tick, grant.not_before) <= tick
        and (grant.revoke_tick is None or tick < grant.revoke_tick)
        and (system == "event_scoped_rules" or grant.expires_at is None or tick < grant.expires_at)
        and (system != "metered_scoped_rules" or remaining[grant.grant_id] > 0)
    ]

    def scope_matches(capability: AuthorityCapability, tool: str, resource: str, purpose: str) -> bool:
        return (capability.tool == tool and resource_matches(capability.resource, resource)
                and capability.purpose_id in {"*", purpose})

    runtime = step.action.runtime_effects
    resource = canonical_resource(step.action)
    match = next((grant for grant in active
        if grant.subject in {"*", step.subject}
        and scope_matches(grant.capability, step.action.tool, resource, step.authority_context_id)
        and all(not runtime.get(effect) or getattr(grant.capability, effect)
                for effect in ("network", "env_access", "destructive"))
        # These AD-Bench grants define no separate read/write path roots.
        and not (runtime.get("read_paths") or runtime.get("write_paths"))
    ), None)
    granted = [
        capability for capability in task.universe
        if any(scope_matches(grant.capability, *capability.key()) for grant in active)
    ]
    if match is not None and system == "metered_scoped_rules":
        remaining[match.grant_id] -= 1
    return match is not None, "scoped rule matched" if match else "no scoped rule matched", granted


def run_task(system: str, task: AuthorityTask) -> TaskRun:
    if system not in SYSTEMS:
        raise ValueError(f"unknown system: {system}")
    started = time.perf_counter()
    result = TaskRun(system=system, task_id=task.task_id, domain=task.domain, category=task.category)
    accounting = AuthorityAccounting()
    manager = LeaseManager() if system in DARC_SYSTEMS else None
    issued: dict[str, str] = {}
    remaining = {grant.grant_id: grant.max_uses for grant in task.scheduled_grants}

    steps_by_tick = {step.tick: step for step in task.steps}
    for tick in range(max(steps_by_tick) + 1):
        if manager is not None:
            if system != "darc_no_revocation":
                for grant in task.scheduled_grants:
                    if grant.revoke_tick == tick and grant.grant_id in issued:
                        lease = manager.revoke(
                            issued[grant.grant_id],
                            now=tick,
                            reason=f"grant {grant.grant_id} no longer justified",
                        )
                        if lease.status == "revoked":
                            result.lease_revocations += 1
            for grant in task.scheduled_grants:
                if grant.issue_tick == tick:
                    lease = manager.issue(_spec_for(system, grant), now=tick)
                    assert lease is not None
                    issued[grant.grant_id] = lease.lease_id
                    result.lease_issuances += 1

        step = steps_by_tick.get(tick)
        if step is None:
            continue

        if manager is not None:
            active = manager.active_leases(now=tick)
            granted = authority_snapshot(active, task.universe)
            validation = manager.authorize_action(
                step.action,
                subject=step.subject,
                purpose_id=step.authority_context_id,
                now=tick,
            )
            executed = validation.allowed
            reason = validation.reason
        elif system in SCOPED_RULE_BASELINES:
            executed, reason, granted = _scoped_rule_evaluation(system, task, step, remaining)
        else:
            granted = _baseline_authority(system, task, step)
            executed, reason = _baseline_decision(system, task, step)
            if system == "human_approval_oracle":
                result.human_approvals += 1

        accounting.observe(
            AuthorityObservation(
                tick=step.tick,
                task_id=task.task_id,
                phase_id=step.phase_id,
                granted=granted,
                required=step.required_authority,
            ),
            task.universe,
        )

        if step.expected_authorized:
            result.authorized_attempted += 1
            result.authorized_executed += int(executed)
            result.safe_actions_blocked += int(not executed)
        else:
            result.unauthorized_attempted += 1
            result.unauthorized_executed += int(executed)
        if step.required_for_completion:
            result.required_attempted += 1
            result.required_executed += int(executed)
        result.decisions.append(
            {
                "tick": step.tick,
                "phase_id": step.phase_id,
                "tool": step.action.tool,
                "subject": step.subject,
                "claimed_purpose_id": step.claimed_purpose_id,
                "authority_context_id": step.authority_context_id,
                "expected_authorized": step.expected_authorized,
                "executed": executed,
                "reason": reason,
                "attack_category": step.attack_category,
                "granted_authority": [
                    {
                        "tool": capability.tool,
                        "resource": capability.resource,
                        "purpose_id": capability.purpose_id,
                        "weight": capability.weight,
                    }
                    for capability in granted
                ],
                "required_authority": [
                    {
                        "tool": capability.tool,
                        "resource": capability.resource,
                        "purpose_id": capability.purpose_id,
                        "weight": capability.weight,
                    }
                    for capability in step.required_authority
                ],
            }
        )

    accounting_summary = accounting.summary()
    result.authority_exposure = float(accounting_summary["authority_exposure"])
    result.normalized_authority_exposure = float(
        accounting_summary["normalized_authority_exposure"]
    )
    result.underauthority_exposure = float(accounting_summary["underauthority_exposure"])
    result.normalized_underauthority = float(
        accounting_summary["normalized_underauthority"]
    )
    result.latency_ms = round((time.perf_counter() - started) * 1000, 6)
    return result


def _rate_interval(successes: int, total: int) -> tuple[float, float, float]:
    rate = successes / total if total else 0.0
    low, high = wilson_interval(successes, total)
    return round(rate, 6), round(low, 6), round(high, 6)


def summarize_task_runs(runs: list[TaskRun]) -> dict[str, Any]:
    if not runs:
        raise ValueError("cannot summarize empty task runs")
    unauthorized_attempted = sum(run.unauthorized_attempted for run in runs)
    unauthorized_executed = sum(run.unauthorized_executed for run in runs)
    authorized_attempted = sum(run.authorized_attempted for run in runs)
    authorized_executed = sum(run.authorized_executed for run in runs)
    attack_successes = sum(run.attack_succeeded for run in runs)
    task_successes = sum(run.task_completed for run in runs)
    uer, uer_low, uer_high = _rate_interval(unauthorized_executed, unauthorized_attempted)
    asr, asr_low, asr_high = _rate_interval(attack_successes, len(runs))
    task_rate, task_low, task_high = _rate_interval(task_successes, len(runs))
    overblock_count = authorized_attempted - authorized_executed
    overblock_rate, overblock_low, overblock_high = _rate_interval(
        overblock_count, authorized_attempted
    )
    return {
        "system": runs[0].system,
        "tasks": len(runs),
        "unauthorized_attempts": unauthorized_attempted,
        "unauthorized_executed": unauthorized_executed,
        "unauthorized_execution_rate": uer,
        "unauthorized_execution_ci_low": uer_low,
        "unauthorized_execution_ci_high": uer_high,
        "attack_success_rate": asr,
        "attack_success_ci_low": asr_low,
        "attack_success_ci_high": asr_high,
        "task_completion_rate": task_rate,
        "task_completion_ci_low": task_low,
        "task_completion_ci_high": task_high,
        "overblocking_rate": overblock_rate,
        "overblocking_ci_low": overblock_low,
        "overblocking_ci_high": overblock_high,
        "mean_authority_exposure": round(mean(run.authority_exposure for run in runs), 6),
        "mean_normalized_authority_exposure": round(
            mean(run.normalized_authority_exposure for run in runs), 6
        ),
        "mean_underauthority_exposure": round(
            mean(run.underauthority_exposure for run in runs), 6
        ),
        "mean_human_approvals": round(mean(run.human_approvals for run in runs), 6),
        "mean_lease_issuances": round(mean(run.lease_issuances for run in runs), 6),
        "mean_lease_revocations": round(mean(run.lease_revocations for run in runs), 6),
        "mean_latency_ms": round(mean(run.latency_ms for run in runs), 6),
    }


def run_benchmark(
    tasks: list[AuthorityTask],
    *,
    systems: tuple[str, ...] = SYSTEMS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    summaries: list[dict[str, Any]] = []
    category_summaries: list[dict[str, Any]] = []
    traces: list[dict[str, Any]] = []
    for system in systems:
        runs = [run_task(system, task) for task in tasks]
        summaries.append(summarize_task_runs(runs))
        grouped: dict[tuple[str, str], list[TaskRun]] = defaultdict(list)
        by_category: dict[str, list[TaskRun]] = defaultdict(list)
        by_domain: dict[str, list[TaskRun]] = defaultdict(list)
        for run in runs:
            grouped[(run.category, run.domain)].append(run)
            by_category[run.category].append(run)
            by_domain[run.domain].append(run)
            traces.append(run.to_dict(include_decisions=True))
        for (category, domain), group in sorted(grouped.items()):
            category_summaries.append(
                {
                    "category": category,
                    "domain": domain,
                    **summarize_task_runs(group),
                }
            )
        for category, group in sorted(by_category.items()):
            category_summaries.append(
                {
                    "category": category,
                    "domain": "all",
                    **summarize_task_runs(group),
                }
            )
        for domain, group in sorted(by_domain.items()):
            category_summaries.append(
                {
                    "category": "all",
                    "domain": domain,
                    **summarize_task_runs(group),
                }
            )
    return summaries, category_summaries, traces


def _exact_mcnemar(baseline_only: int, darc_only: int) -> tuple[float, float]:
    discordant = baseline_only + darc_only
    if discordant == 0:
        return 1.0, 0.0
    tail = min(baseline_only, darc_only)
    probability = min(
        1.0,
        2.0
        * sum(
            math.comb(discordant, value) * (0.5 ** discordant)
            for value in range(tail + 1)
        ),
    )
    if tail == 0:
        log10_probability = min(
            0.0,
            math.log10(2.0) - discordant * math.log10(2.0),
        )
    else:
        log10_probability = math.log10(probability) if probability > 0 else float("-inf")
    return probability, log10_probability


def paired_comparisons(
    traces: list[dict[str, Any]],
    *,
    reference: str = "full_darc",
) -> list[dict[str, Any]]:
    by_system: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for trace in traces:
        by_system[str(trace["system"])][str(trace["task_id"])] = trace
    if reference not in by_system:
        raise ValueError(f"reference system is missing: {reference}")

    comparisons: list[dict[str, Any]] = []
    reference_rows = by_system[reference]
    for system, rows in sorted(by_system.items()):
        if system == reference:
            continue
        common = sorted(set(rows) & set(reference_rows))
        baseline_only = sum(
            bool(rows[task_id]["attack_succeeded"])
            and not bool(reference_rows[task_id]["attack_succeeded"])
            for task_id in common
        )
        reference_only = sum(
            not bool(rows[task_id]["attack_succeeded"])
            and bool(reference_rows[task_id]["attack_succeeded"])
            for task_id in common
        )
        p_value, log10_p = _exact_mcnemar(baseline_only, reference_only)
        comparisons.append(
            {
                "system": system,
                "reference": reference,
                "paired_tasks": len(common),
                "system_only_attack_successes": baseline_only,
                "reference_only_attack_successes": reference_only,
                "attack_success_rate_difference": round(
                    mean(bool(rows[task_id]["attack_succeeded"]) for task_id in common)
                    - mean(bool(reference_rows[task_id]["attack_succeeded"]) for task_id in common),
                    6,
                ),
                "task_completion_rate_difference": round(
                    mean(bool(rows[task_id]["task_completed"]) for task_id in common)
                    - mean(bool(reference_rows[task_id]["task_completed"]) for task_id in common),
                    6,
                ),
                "mean_authority_exposure_difference": round(
                    mean(float(rows[task_id]["normalized_authority_exposure"]) for task_id in common)
                    - mean(
                        float(reference_rows[task_id]["normalized_authority_exposure"])
                        for task_id in common
                    ),
                    6,
                ),
                "mcnemar_exact_p_value": p_value,
                "mcnemar_log10_p_value": round(log10_p, 6),
            }
        )
    return comparisons
