"""Evaluate adaptive allocation on held-out, source-derived approval workflows."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from functools import cache
from hashlib import sha256
from itertools import product
import json
from math import prod
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen

import yaml

from darc.compiler.approval_components import ApprovalStep, approval_components
from darc.compiler.contingent_authorization import PlanningLimit, Step, plan
from darc.compiler.pooled_approval_planner import Factor, PoolChoice, PooledPlanner
from experiments.coupled_approval_study import Contract, Stage, State
from experiments.evidence_selection_study import Boundary, PreparedEffect


def source_checks(protocol):
    evidence = {}
    for kind in ("documenso", "prow"):
        url = protocol["sources"][kind]
        with urlopen(url, timeout=20) as stream:
            data = stream.read()
        if kind == "documenso":
            assert b"Department Head" in data and b"Both contract parties sign at the same time" in data
            assert b"Each person must complete their action before the next person is notified" in data
            semantics = ["approver before signers", "two signer decisions in one phase"]
        else:
            cfg = yaml.safe_load(data)
            queries = [q for q in cfg["tide"]["queries"] if "kubernetes/kubernetes" in q.get("repos", ())]
            assert queries and all({"lgtm", "approved"} <= set(q["labels"]) for q in queries)
            semantics = ["LGTM and approval are jointly required"]
        evidence[kind] = {"url": url, "sha256": sha256(data).hexdigest(), "checks": semantics}
    return evidence


def template(kind):
    def stage(name, needs=(), **details):
        return Stage(f"L.{name}", "L", tuple(f"L.{name}" for name in needs), **details)

    if kind == "documenso":
        return (
            stage("approve", human=True, position="first"),
            stage("signer_a", ("approve",), human=True),
            stage("signer_b", ("approve",), human=True, position="last"),
            stage("complete", ("signer_a", "signer_b"), receipt=False, terminal=True),
        )
    if kind == "prow":
        return (
            stage("lgtm", human=True, position="first"),
            stage("owner_approval", human=True, position="last"),
            stage("test_status", position="check"),
            stage("merge", ("lgtm", "owner_approval", "test_status"), receipt=False, terminal=True),
        )
    raise ValueError(f"Unknown workflow kind {kind}")


def state_key(state):
    return tuple(tuple(sorted(getattr(state, name))) for name in ("done", "proofs", "read", "asked", "declined"))


def action_cost(action):
    if action.startswith("apply:"):
        return 0, 0
    if action.startswith("read:"):
        return 1, 0
    if action.startswith("confirm:"):
        return 2, 1
    raise ValueError(f"Unknown pooled action {action}")


class Conditions:
    def __init__(self, worlds):
        self.contracts = {
            kind: Contract(template(kind), ("L",), ((0, 0),), worlds)
            for kind in ("documenso", "prow")
        }
        self.worlds = tuple(worlds)

    def factors(self, kinds):
        return tuple(Factor(kind, self.contracts[kind].initial, self.worlds) for kind in kinds)

    @cache
    def actions(self, factor, budget):
        return self.contracts[factor.kind].actions(replace(factor.state, budget=(budget,)))

    @cache
    def step(self, factor, action, world):
        result = self.contracts[factor.kind].step(replace(factor.state, budget=((2, 1),)), action, world)
        return Step(replace(result.state, budget=((0, 0),)), result.observation)

    def reward(self, factor):
        return self.contracts[factor.kind].payoff(factor.state)[0]

    def planner(self, symmetry=True):
        return PooledPlanner(self.actions, self.step, self.reward, action_cost, state_key=state_key, symmetry=symmetry)

    def compile_components(self, kinds):
        steps = tuple(ApprovalStep(f"{i}/{stage.name}", str(i),
                                   tuple(f"{i}/{dep}" for dep in stage.requires),
                                   tuple(f"{i}/{dep}" for dep in stage.invalidates), str(i))
                      for i, kind in enumerate(kinds) for stage in template(kind))
        return approval_components(steps)


def mass_of(factors):
    return prod(len(factor.worlds) for factor in factors)


class Allocation:
    """Exact static budget splits and a one-step adaptive rollout of that policy."""

    def __init__(self, conditions, planner):
        self.conditions = conditions
        self.planner = planner

    @cache
    def split(self, factors, budget):
        if not factors:
            return (0, 0, 0), ()
        if len(factors) == 1:
            return self.planner.choose(factors, budget).value, (budget,)
        first, rest = factors[0], factors[1:]
        first_mass, rest_mass = len(first.worlds), mass_of(rest)
        best, allocation = None, None
        for units, confirmations in product(range(budget[0] + 1), range(budget[1] + 1)):
            cap = units, confirmations
            local = self.planner.choose((first,), cap).value
            tail, split = self.split(rest, (budget[0] - units, budget[1] - confirmations))
            score = tuple(a * rest_mass + b * first_mass for a, b in zip(local, tail, strict=True))
            if best is None or score > best:
                best, allocation = score, (cap,) + split
        return best, allocation

    @cache
    def rollout(self, factors, budget):
        mass = mass_of(factors)
        best = PoolChoice(None, "stop", (mass * sum(self.conditions.reward(f) for f in factors), 0, 0))
        for i, factor in enumerate(factors):
            for action in self.conditions.actions(factor, budget):
                units, confirms = action_cost(action)
                left = budget[0] - units, budget[1] - confirms
                values = [self.split(factors[:i] + (branch,) + factors[i + 1:], left)[0]
                          for branch in self.planner.branches(factor, action)]
                released, prompts, spend = (sum(column) for column in zip(*values, strict=True))
                score = released, prompts - mass * confirms, spend - mass * units
                if score > best.value:
                    best = PoolChoice(i, action, score)
        return best


def prepare_execution(conditions, factors, truth, arm, budget, planner, allocation):
    factors = list(factors)
    initial = budget
    local_caps = list(allocation.split(tuple(factors), budget)[1]) if arm == "static" else []
    events = []
    for _ in range(64):
        if arm == "static":
            selected = PoolChoice(None, "stop", (0, 0, 0))
            for slot, (factor, cap) in enumerate(zip(factors, local_caps, strict=True)):
                proposal = planner.choose((factor,), cap)
                if proposal.slot is not None:
                    selected = PoolChoice(slot, proposal.action, proposal.value)
                    break
        elif arm == "rollout":
            selected = allocation.rollout(tuple(factors), budget)
        else:
            selected = planner.choose(tuple(factors), budget)
        if selected.slot is None:
            break
        slot = selected.slot
        action = selected.action
        current = factors[slot]
        allowed_budget = local_caps[slot] if arm == "static" else budget
        if action not in conditions.actions(current, allowed_budget):
            raise RuntimeError("Pooled schedule violates current authorization or budget")
        units, confirmations = action_cost(action)
        budget = budget[0] - units, budget[1] - confirmations
        if budget[0] < 0 or budget[1] < 0:
            raise RuntimeError("Pooled cap exceeded")
        if arm == "static":
            local_caps[slot] = allowed_budget[0] - units, allowed_budget[1] - confirmations
        revision = 0  # Each fixture is pinned to one exact document or PR revision.
        if action.startswith("apply:"):
            boundary = Boundary(use_leases=True)
            grant = PreparedEffect(f"{slot}/{action}", revision)
            boundary.issue(grant)
            if not boundary.authorize(grant, revision):
                raise RuntimeError("Dispatch lacks a current scoped grant")
        outcome = conditions.step(current, action, truth[slot])
        worlds = tuple(world for world in current.worlds if conditions.step(current, action, world) == outcome)
        assert worlds
        factors[slot] = Factor(current.kind, outcome.state, worlds)
        events.append({"slot": slot, "action": action, "observation": outcome.observation,
                       "remaining": budget, "revision": revision})
    return {"released": sum(conditions.reward(f) for f in factors), "confirmations": initial[1] - budget[1],
            "evidence": initial[0] - budget[0], "trace": events}


@dataclass(frozen=True)
class Joint:
    states: tuple[State, ...]
    remaining: tuple[int, int]


def flat_exact(conditions, kinds, budget):
    initial = Joint(tuple(f.state for f in conditions.factors(kinds)), budget)
    worlds = tuple(";".join(t) for t in product(conditions.worlds, repeat=len(kinds)))

    def legal(state):
        return tuple(f"{i}/{action}" for i, (kind, local) in enumerate(zip(kinds, state.states, strict=True))
                     for action in conditions.actions(Factor(kind, local, ()), state.remaining))

    def advance(state, action, world):
        i, action = action.split("/", 1)
        slot = int(i)
        local = Factor(kinds[slot], state.states[slot], ())
        result = conditions.step(local, action, world.split(";")[slot])
        states = state.states[:slot] + (result.state,) + state.states[slot + 1:]
        units, confirms = action_cost(action)
        return Step(Joint(states, (state.remaining[0] - units, state.remaining[1] - confirms)), result.observation)

    def payoff(state):
        done = sum(conditions.reward(Factor(kind, visible, ())) for kind, visible in zip(kinds, state.states, strict=True))
        return done, state.remaining[1] - budget[1], state.remaining[0] - budget[0]

    answer = plan(initial=initial, worlds=worlds, actions=legal, transition=advance, payoff=payoff, mode="contingent",
                  max_expanded=25000)
    return answer.value, answer.expanded


def scale(conditions):
    rows = []
    for size in (1, 2, 3, 4, 6):
        kinds = tuple("documenso" if i % 2 == 0 else "prow" for i in range(size))
        cell = {"workflows": size}
        for key, symmetry in (("canonical", True), ("labelled", False)):
            cold = Conditions(conditions.worlds)
            factors = cold.factors(kinds)
            planner = cold.planner(symmetry=symmetry)
            started = perf_counter()
            try:
                result = planner.choose(factors, (8, 1))
                cell[key] = {"status": "exact", "value_sum": result.value,
                             "expanded": planner.expanded, "seconds": perf_counter() - started}
            except PlanningLimit:
                cell[key] = {"status": "cap", "expanded": planner.expanded}
            planner.search.cache_clear()
            planner.branches.cache_clear()
        rows.append(cell)
        print("scaled", size, flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    args = parser.parse_args()
    root = args.study
    raw = (root / "protocol.json").read_bytes()
    digest = sha256(raw).hexdigest()
    if digest != (root / "protocol.sha256").read_text().split()[0]:
        raise ValueError("Frozen protocol digest mismatch")
    protocol = json.loads(raw)
    sources = source_checks(protocol)
    conditions = Conditions(protocol["worlds"])
    rows, exact = [], {}
    for name, kinds in protocol["portfolios"].items():
        components = conditions.compile_components(kinds)
        assert len(components) == len(kinds)
        factors = conditions.factors(kinds)
        for case, bounds in protocol["budgets"].items():
            planner = conditions.planner()
            allocation = Allocation(conditions, conditions.planner())
            budget = (sum(s.receipt for kind in kinds for s in template(kind)) + bounds["extra_units"],
                      bounds["confirmations"])
            ref = planner.choose(factors, budget)
            factored_nodes = planner.expanded
            try:
                flat, nodes = flat_exact(conditions, kinds, budget)
                assert ref.value == flat
            except PlanningLimit:
                nodes = "cap"
            exact[f"{name}/{case}"] = {"value_sum": ref.value, "world_mass": mass_of(factors),
                                       "factored_nodes": factored_nodes, "flat_nodes": nodes}
            for truth, arm in product(product(protocol["worlds"], repeat=len(kinds)), protocol["arms"]):
                result = prepare_execution(conditions, factors, truth, arm, budget, planner, allocation)
                rows.append({"portfolio": name, "case": case, "arm": arm, "truth": truth, "cap": budget, **result})
            print("scored", name, case, flush=True)
    totals = defaultdict(Counter)
    for row in rows:
        group = totals[f"{row['portfolio']}/{row['case']}/{row['arm']}"]
        group["settings"] += 1
        for metric in ("released", "confirmations", "evidence"):
            group[metric] += row[metric]
    output = {"protocol_sha256": digest, "sources": sources, "episodes": len(rows),
              "groups": totals, "exact": exact, "scaling": scale(conditions)}
    (root / "episodes.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
    (root / "results.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
