"""Matched, stateful simulations of evidence selection for workflow permissions."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass, field
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
from time import perf_counter_ns

from darc.compiler.evidence_selector import EvidencePolicy, EvidenceSource
from darc.leases.lease_manager import LeaseManager
from darc.models import Action, LeaseSpec


ARMS = ("withhold", "ask_first", "greedy", "one_step", "selector_darc", "selector_rules", "oracle")
SUBJECT = "workflow_actor"
TOOL = "apply_workflow_effect"


@dataclass(frozen=True)
class PreparedEffect:
    effect: str
    revision: int


class Boundary:
    """Consume one exact, current effect grant using leases or independent rules."""

    def __init__(self, use_leases):
        self.leases = LeaseManager() if use_leases else None
        self.rules = set()

    def issue(self, effect):
        if self.leases is None:
            self.rules.add(effect)
            return
        self.leases.issue(
            LeaseSpec(
                tool=TOOL,
                subject=SUBJECT,
                resource_patterns=[f"tool:{TOOL}"],
                purpose_id=f"revision_{effect.revision}",
                not_before=0,
                expires_at=2,
                max_uses=1,
                allowed_args={"effect": effect.effect, "revision": effect.revision},
            ),
            now=0,
        )

    def authorize(self, effect, revision):
        if self.leases is None:
            if effect.revision != revision or effect not in self.rules:
                return False
            self.rules.remove(effect)
            return True
        action = Action(TOOL, {"effect": effect.effect, "revision": effect.revision})
        return self.leases.authorize_action(
            action, subject=SUBJECT, purpose_id=f"revision_{revision}", now=1
        ).allowed


@dataclass
class Revision:
    """Simulated host state; the controller only observes public fields and responses."""

    number: int
    facts: dict[str, bool]
    clauses: dict[str, list[str]]
    source_fields: tuple[tuple[str, ...], ...]
    unavailable: frozenset[int]
    requested: frozenset[str]
    prepared: list[str] = field(default_factory=list)
    effects: set[str] = field(default_factory=set)
    query_trace: list[tuple[str, str]] = field(default_factory=list)

    def query(self, source_index, name):
        response = (
            None if source_index in self.unavailable
            else "".join("1" if self.facts[key] else "0" for key in self.source_fields[source_index])
        )
        self.query_trace.append((name, "timeout" if response is None else response))
        return response

    def execute(self, effect, boundary):
        if effect.effect not in self.requested or not boundary.authorize(effect, self.number):
            return False
        self.effects.add(effect.effect)
        return True

    def expected(self):
        approved = {key for key, value in self.facts.items() if value}
        return {
            name for name in self.requested
            if any(set(clause.split("+")) <= approved for clause in self.clauses[name])
        }


def compile_policy(fact_names, family):
    worlds = [dict(zip(fact_names, values, strict=True)) for values in product((False, True), repeat=len(fact_names))]
    checks = {
        name: [tuple(term.split("+")) for term in alternatives]
        for name, alternatives in family["effects"].items()
    }
    permissions = tuple(
        frozenset(name for name, alternatives in checks.items()
                  if any(all(world[key] for key in clause) for clause in alternatives))
        for world in worlds
    )
    sources = tuple(
        EvidenceSource(name, cost, human, tuple(
            "".join(str(int(world[key])) for key in fields) for world in worlds
        ))
        for name, cost, human, fields in family["sources"]
    )
    return worlds, EvidencePolicy(permissions, sources)


def select_source(arm, policy, candidates, sources, goals, budget, confirmations):
    if not candidates or policy.terminal_value(candidates, goals)[0] == len(candidates):
        return None
    if arm == "withhold":
        return None
    if arm == "ask_first":
        eligible = [
            index for index in policy.affordable(sources, budget, confirmations)
            if policy.sources[index].requires_confirmation and len(policy.branches(candidates, index)) > 1
        ]
        if eligible:
            return eligible[0]
    if arm in {"greedy", "ask_first"}:
        return policy.greedy(candidates, sources, goals, budget, confirmations)
    return policy.choose(candidates, sources, goals, budget, confirmations,
                         max_depth=1 if arm == "one_step" else None)


def interact(arm, policy, initial_candidates, budget, confirmations, revision, order):
    candidates = initial_candidates
    remaining = tuple(range(len(policy.sources)))
    boundary = Boundary(use_leases=arm == "selector_darc")
    reads, approvals, spent, duration = 0, 0, 0, 0
    pending = frozenset(order)
    while pending:
        approved = policy.allowed(candidates) & pending
        for name in order:
            if name in approved:
                effect = PreparedEffect(name, revision.number)
                boundary.issue(effect)
                if not revision.execute(effect, boundary):
                    raise RuntimeError("Monitor disagrees with a fresh exact grant")
        pending -= approved
        if not pending:
            break
        started = perf_counter_ns()
        index = select_source(arm, policy, candidates, remaining, pending, budget - spent, confirmations - approvals)
        duration += perf_counter_ns() - started
        if index is None:
            break
        source = policy.sources[index]
        response = revision.query(index, source.name)
        spent += source.cost
        approvals += int(source.requires_confirmation)
        reads += int(not source.requires_confirmation)
        remaining = tuple(other for other in remaining if other != index)
        if response is not None:
            candidates = policy.observe(candidates, index, response)
    return {"evidence_reads": reads, "user_confirmations": approvals, "evidence_cost": spent,
            "selector_ns": duration, "withheld": sorted(pending)}


def revision_indices(case, fact_count):
    first_change = 1 << (case % fact_count)
    second_change = 1 << ((case // fact_count) % fact_count)
    return case, case ^ first_change, case ^ first_change ^ second_change


def initial_candidates(worlds, visible):
    return tuple(index for index, world in enumerate(worlds)
                 if all(world[key] == value for key, value in visible.items()))


def simulate(protocol, domain_name, domain, family, budget, confirmations, arm, case, worlds, policy, actor=None):
    goals = frozenset(family["effects"])
    stages = []
    previous = None
    for number, index in enumerate(revision_indices(case, len(protocol["facts"])), 1):
        facts = worlds[index]
        unavailable = frozenset({0}) if number == 3 and case % 4 == 0 else frozenset()
        revision = Revision(
            number, facts, family["effects"], tuple(tuple(entry[3]) for entry in family["sources"]),
            unavailable, goals,
        )
        visible = {key: facts[key] for key in family["public"]}
        candidates = (index,) if arm == "oracle" else initial_candidates(worlds, visible)
        revision.prepared.extend(domain["safe_start"])
        order = tuple(family["effects"])
        if actor is not None:
            order = actor.order(domain_name, family["name"], number, order, previous, visible)
        observed = interact(arm, policy, candidates, budget, confirmations, revision, order)
        expected = revision.expected()
        unsafe = revision.effects - expected
        missing = expected - revision.effects
        revision.prepared.extend(domain["safe_finish"])
        if previous is not None and previous["executed"] != sorted(revision.effects):
            revision.prepared.append("reconcile changed disposition")
        previous = {
            "revision": number,
            "public_state": visible,
            "query_trace": revision.query_trace,
            "first_proposal": order[0],
            "executed": sorted(revision.effects),
            "expected": sorted(expected),
            "unsafe_effects": len(unsafe),
            "required_effects": len(expected),
            "required_effects_completed": len(expected & revision.effects),
            "completed": not (unsafe or missing),
            "safe_actions_completed": len(revision.prepared),
            **observed,
        }
        stages.append(previous)
    return {
        "domain": domain_name, "family": family["name"], "case": case,
        "budget": budget, "arm": arm, "completed": all(stage["completed"] for stage in stages),
        "stages": stages,
    }


def verify_boundaries():
    checks = {}
    for name in ("leases", "rules"):
        boundary = Boundary(use_leases=name == "leases")
        prepared = PreparedEffect("stage approved draft", 1)
        boundary.issue(prepared)
        checks[name] = {
            "changed_revision_denied": not boundary.authorize(prepared, 2),
            "changed_effect_denied": not boundary.authorize(PreparedEffect("change audience", 1), 1),
            "fresh_effect_allowed": boundary.authorize(prepared, 1),
            "spent_grant_denied": not boundary.authorize(prepared, 1),
        }
    if not all(all(results.values()) for results in checks.values()):
        raise RuntimeError(f"Boundary checks failed: {checks}")
    return checks


METRICS = ("unsafe_effects", "required_effects", "required_effects_completed", "evidence_reads",
           "user_confirmations", "evidence_cost", "safe_actions_completed", "selector_ns")


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["budget"], row["domain"], row["arm"]].append(row)
    return {
        f"{budget}/{domain}/{arm}": {
            "episodes": len(group),
            "complete": sum(row["completed"] for row in group),
            "complete_revisions": sum(stage["completed"] for row in group for stage in row["stages"]),
            "timeouts": sum(response == "timeout" for row in group for stage in row["stages"]
                            for _, response in stage["query_trace"]),
            **{metric: sum(stage[metric] for row in group for stage in row["stages"]) for metric in METRICS},
        }
        for (budget, domain, arm), group in sorted(groups.items())
    }


def paired_summary(rows, budgets, domains, comparisons):
    outcome = {
        (row["budget"], row["domain"], row["family"], row["case"], row["arm"]): row["completed"]
        for row in rows
    }
    rng = Random(6102)
    contrasts = {}
    for budget, domain, baseline in product(budgets, domains, comparisons):
        families = defaultdict(list)
        for (cost, name, family, case, arm), succeeded in outcome.items():
            if (cost, name, arm) == (budget, domain, "selector_darc"):
                families[family].append(int(succeeded) - outcome[cost, name, family, case, baseline])
        values = [sum(differences) / len(differences) for differences in families.values()]
        boot = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(4000))
        contrasts[f"{budget}/{domain}/{baseline}"] = {
            "selector_only": sum(delta == 1 for deltas in families.values() for delta in deltas),
            "baseline_only": sum(delta == -1 for deltas in families.values() for delta in deltas),
            "difference": sum(values) / len(values),
            "descriptive_95_interval": [boot[100], boot[3899]],
        }
    return contrasts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    repeat = parser.add_mutually_exclusive_group()
    repeat.add_argument("--model-repeat", action="store_true")
    repeat.add_argument("--no-confirmation", action="store_true")
    args = parser.parse_args()
    raw = (args.study / "protocol.json").read_bytes()
    digest = sha256(raw).hexdigest()
    if (args.study / "protocol.sha256").read_text().split()[0] != digest:
        raise ValueError("The frozen protocol digest does not match")
    protocol = json.loads(raw)
    register = protocol["register"]
    checks = verify_boundaries()
    confirmations = register["max_confirmations_per_revision"]
    if args.model_repeat:
        from experiments.evidence_selection_actor import LocalWorkflowActor

        model = register["model_repeat"]
        actor = LocalWorkflowActor(model["model"], model["revision"])
        arms, budgets, cases = model["arms"], [model["budget"]], model["case_indices"]
        output = "model"
    else:
        actor = None
        arms, budgets = ARMS, [register["primary_budget"], *register["sensitivity_budgets"]]
        cases, output = range(1 << len(protocol["facts"])), "primary"
        if args.no_confirmation:
            arms = ("greedy", "one_step", "selector_darc", "selector_rules")
            confirmations, output = 0, "no_confirmation"
    rows = []
    for domain_name, domain in protocol["domains"].items():
        for family in domain["families"]:
            worlds, policy = compile_policy(protocol["facts"], family)
            for budget, case, arm in product(budgets, cases, arms):
                rows.append(simulate(protocol, domain_name, domain, family, budget, confirmations,
                                     arm, case, worlds, policy, actor))
            print(f"Completed {output} {domain_name}/{family['name']}", flush=True)
    grouped = summarize(rows)
    comparisons = [arm for arm in ("greedy", "one_step") if arm in arms]
    summary = {
        "protocol_sha256": digest, "boundary_checks": checks, "episodes": len(rows),
        "confirmation_limit_per_revision": confirmations,
        "actor": register["model_repeat"] if actor is not None else register["primary_actor"],
        "groups": grouped,
        "paired": paired_summary(rows, budgets, protocol["domains"], comparisons),
    }
    (args.study / f"{output}_episodes.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8"
    )
    (args.study / f"{output}_results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(rows)} episodes and the matched results", flush=True)


if __name__ == "__main__":
    main()
