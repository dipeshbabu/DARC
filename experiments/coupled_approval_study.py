"""Run matched finite approval workflows derived from pinned public rules."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from urllib.request import urlopen

import yaml

from darc.compiler.approval_components import ApprovalStep, additive_value, approval_components
from darc.compiler.contingent_authorization import PlanningLimit, Step, plan
from experiments.evidence_selection_study import Boundary, PreparedEffect


@dataclass(frozen=True)
class Stage:
    name: str
    owner: str
    requires: tuple[str, ...] = ()
    invalidates: tuple[str, ...] = ()
    receipt: bool = True
    human: bool = False
    terminal: bool = False
    position: str = ""


@dataclass(frozen=True)
class State:
    budget: tuple[tuple[int, int], ...]
    done: frozenset[str] = frozenset()
    proofs: frozenset[str] = frozenset()
    read: frozenset[str] = frozenset()
    asked: frozenset[str] = frozenset()
    declined: frozenset[str] = frozenset()


def source_audit(protocol):
    records = {}
    for name, source in protocol["domains"].items():
        url = source["implementation"] if name == "nextcloud" else source["configuration"]
        with urlopen(url, timeout=20) as stream:
            payload = stream.read()
        records[name] = {"url": url, "sha256": sha256(payload).hexdigest()}
        if name == "nextcloud":
            with urlopen(source["example"].replace("github.com", "raw.githubusercontent.com").replace("/blob/", "/"),
                         timeout=20) as stream:
                readme = stream.read()
            assert b"Workflows can be chained" in readme and b"department head" in readme
            approve = payload.split(b"public function approve", 1)[1].split(b"public function reject", 1)[0]
            for fragment in (b"getEtag", b"'tagPending'", b"'tagApproved'", b"assignTags"):
                assert fragment in approve
            records[name].update(example=source["example"], example_sha256=sha256(readme).hexdigest(),
                                 checks=["pending-to-approved tag", "current file ETag", "documented tag chain"])
        else:
            pipelines = yaml.safe_load(payload)
            gate = next(record["pipeline"] for record in pipelines if record.get("pipeline", {}).get("name") == "gate")
            rule = gate["require"]["gerrit"]
            assert rule["current-patchset"] is True and rule["open"] is True
            assert {"Workflow": 1} in rule["approval"] and {"Verified": [1, 2], "username": "zuul"} in rule["approval"]
            assert gate["success"]["gerrit"] == {"Verified": 2, "submit": True}
            records[name]["checks"] = ["current patchset", "Verified and Workflow gate", "successful submit"]
    return records


def make_workflow(owner, kind):
    def stage(name, needs=(), invalidates=(), **options):
        return Stage(f"{owner}.{name}", owner, tuple(f"{owner}.{key}" for key in needs),
                     tuple(f"{owner}.{key}" for key in invalidates), **options)

    if kind == "nextcloud":
        return (
            stage("manager_tag", human=True, position="first"),
            stage("department_tag", ("manager_tag",), human=True, terminal=True, position="last"),
        )
    revise = kind == "zuul_revise"
    patch_step = (stage("new_patchset", invalidates=("verified", "workflow"), receipt=False),) if revise else ()
    return (
        *patch_step,
        stage("verified", position="check"),
        stage("workflow", human=True, position="first"),
        stage("enqueue", ("verified", "workflow", *(("new_patchset",) if revise else ())), receipt=False),
        stage("submit", ("enqueue",), terminal=True, position="last"),
    )


class Contract:
    def __init__(self, stages, owners, budget, worlds):
        self.stages = {stage.name: stage for stage in stages}
        self.owners = tuple(owners)
        self.slots = {owner: i for i, owner in enumerate(self.owners)}
        self.initial = State(tuple(budget))
        self.worlds = tuple(worlds)

    def actions(self, state):
        offered = []
        lows = {owner for owner, (units, _) in zip(self.owners, state.budget, strict=True) if units == 0}
        for stage in self.stages.values():
            key = stage.name
            if key in state.done or not all(dep in state.done for dep in stage.requires):
                continue
            if not stage.receipt or key in state.proofs:
                offered.append("apply:" + key)
            elif key not in state.declined and stage.owner not in lows:
                units, confirmations = state.budget[self.slots[stage.owner]]
                if key not in state.read:
                    offered.append("read:" + key)
                if stage.human and units >= 2 and confirmations and key not in state.asked:
                    offered.append("confirm:" + key)
        return tuple(offered)

    def payoff(self, state):
        return (
            sum(stage.terminal and stage.name in state.done for stage in self.stages.values()),
            sum(confirmations for _, confirmations in state.budget),
            sum(units for units, _ in state.budget),
        )

    def batch_value(self, state):
        result = self.payoff(state)
        return (len(state.done) + result[0], result[1], result[2])

    def revision(self, state, owner):
        return int(f"{owner}.new_patchset" in state.done)

    def step(self, state, action, world):
        verb, key = action.split(":", 1)
        stage = self.stages[key]
        if verb == "apply":
            stale = frozenset(stage.invalidates)
            return Step(replace(state, done=(state.done - stale) | {key}, proofs=state.proofs - stale,
                                read=state.read - stale, asked=state.asked - stale,
                                declined=state.declined - stale), "applied")
        slot = self.slots[stage.owner]
        status = world.split(";")[slot]
        if status == "declined" and stage.position in {"first", "check"}:
            outcome = "refused"
        elif verb == "read" and status == stage.position + "_pending":
            outcome = "pending"
        else:
            outcome = "current"
        budget = list(state.budget)
        units, confirmations = budget[slot]
        budget[slot] = (units - (2 if verb == "confirm" else 1), confirmations - (verb == "confirm"))
        return Step(replace(
            state, budget=tuple(budget),
            proofs=state.proofs | {key} if outcome == "current" else state.proofs,
            declined=state.declined | {key} if outcome == "refused" else state.declined,
            read=state.read | {key} if verb == "read" else state.read,
            asked=state.asked | {key} if verb == "confirm" else state.asked,
        ), outcome)

    def revised_rule(self, state):
        offered = self.actions(state)
        revision = next((item for item in offered if item.endswith(".new_patchset")), None)
        if revision:
            return revision
        for item in offered:
            if item.startswith("apply:"):
                return item
        for item in offered:
            if item.startswith("confirm:") and item[8:] in state.read:
                return item
        return next(iter(offered), "stop")

    def budget_rule(self, state):
        declined_owners = {self.stages[key].owner for key in state.declined}
        offered = [action for action in self.actions(state)
                   if self.stages[action.split(":", 1)[1]].owner not in declined_owners]
        for action in offered:
            if action.startswith("apply:"):
                return action
        for action in offered:
            verb, name = action.split(":", 1)
            if verb == "read" and not self.stages[name].human:
                return action
        for action in offered:
            verb, name = action.split(":", 1)
            if verb != "confirm":
                continue
            owner = self.stages[name].owner
            units, _ = state.budget[self.slots[owner]]
            unproved = sum(stage.receipt and stage.owner == owner and stage.name not in state.done
                           and stage.name not in state.proofs for stage in self.stages.values())
            if name in state.read or units == unproved + 1:
                return action
        return next(iter(offered), "stop")

    @cache
    def decide(self, state, worlds, mode, limit=25000):
        return plan(initial=state, worlds=worlds, actions=self.actions, transition=self.step,
                    payoff=self.batch_value if mode == "batch" else self.payoff,
                    mode="batch" if mode == "batch" else "contingent",
                    is_dispatch=lambda action: action.startswith("apply:"), max_expanded=limit)

    def execute(self, world, arm):
        state, belief = self.initial, self.worlds
        trace = []
        try:
            for _ in range(32):
                if arm == "rule":
                    action = self.revised_rule(state)
                elif arm == "budget_rule":
                    action = self.budget_rule(state)
                else:
                    action = self.decide(state, belief, arm).action
                if action == "stop":
                    break
                if action not in self.actions(state):
                    raise RuntimeError("Invalid scope or budget")
                verb, key = action.split(":", 1)
                stage = self.stages[key]
                revision = self.revision(state, stage.owner)
                if verb == "apply":
                    if (stage.receipt and key not in state.proofs) or any(dep not in state.done for dep in stage.requires):
                        raise RuntimeError("Missing current receipt or prerequisite")
                    boundary = Boundary(use_leases=True)
                    grant = PreparedEffect(key, revision)
                    boundary.issue(grant)
                    if not boundary.authorize(grant, self.revision(state, stage.owner)):
                        raise RuntimeError("Dispatcher refused exact proof")
                result = self.step(state, action, world)
                belief = tuple(member for member in belief if self.step(state, action, member) == result)
                assert belief
                state = result.state
                trace.append({"action": action, "observation": result.observation, "revision": revision})
        except PlanningLimit:
            return {"status": "search_cap", "trace": trace}
        remaining = self.payoff(state)
        initial = self.payoff(self.initial)
        return {"status": "scored", "released": remaining[0], "confirmations": initial[1] - remaining[1],
                "units": initial[2] - remaining[2], "trace": trace}


def compiled_portfolio(specs, condition, worlds):
    stages = tuple(stage for owner, kind in specs for stage in make_workflow(owner, kind))
    dependencies = tuple(ApprovalStep(s.name, s.owner, s.requires, s.invalidates, s.owner) for s in stages)
    groups = approval_components(dependencies)
    nominal = {owner: (2 if kind == "nextcloud" else 3) + condition["additional_units"] for owner, kind in specs}
    contracts = []
    by_name = {stage.name: stage for stage in stages}
    for group in groups:
        group_stages = tuple(by_name[key] for key in group)
        owners = tuple(dict.fromkeys(s.owner for s in group_stages))
        caps = tuple((nominal[o], condition["confirmations"]) for o in owners)
        contracts.append(Contract(group_stages, owners, caps,
                                  (";".join(values) for values in product(worlds, repeat=len(owners)))))
    return stages, groups, tuple(contracts), tuple((nominal[o], condition["confirmations"]) for o, _ in specs)


def flat_contract(stages, specs, caps, worlds):
    owners = tuple(owner for owner, _ in specs)
    if len(worlds) ** len(owners) > 4096:
        return None
    return Contract(stages, owners, caps, (";".join(values) for values in product(worlds, repeat=len(owners))))


def exact_initial(contracts):
    try:
        solutions = tuple(contract.decide(contract.initial, contract.worlds, "contingent") for contract in contracts)
    except PlanningLimit:
        return {"status": "search_cap"}
    value = additive_value(tuple((solution.value, len(contract.worlds))
                                 for solution, contract in zip(solutions, contracts, strict=True)))
    return {"status": "exact", "value": [str(score) for score in value],
            "expanded": sum(solution.expanded for solution in solutions)}


def execute_components(components, truth, arm):
    rows = [component.execute(";".join(truth[owner] for owner in component.owners), arm) for component in components]
    if any(row["status"] != "scored" for row in rows):
        return {"status": "search_cap", "trace": [event for row in rows for event in row["trace"]]}
    return {"status": "scored", "trace": [event for row in rows for event in row["trace"]],
            **{metric: sum(row[metric] for row in rows) for metric in ("released", "confirmations", "units")}}


def pooled_counterexample():
    need_patterns = tuple(product((False, True), repeat=2))
    fixed = max(sum((not left or first_cap) + (not right or (1 - first_cap)) for left, right in need_patterns)
                for first_cap in (0, 1))
    adaptive = sum(2 - max(0, left + right - 1) for left, right in need_patterns)
    return {"static_partition": str(Fraction(fixed, 4)), "adaptive_pool": str(Fraction(adaptive, 4))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--budget-baseline", action="store_true")
    args = parser.parse_args()
    root = args.study
    raw = (root / "protocol.json").read_bytes()
    digest = sha256(raw).hexdigest()
    if digest != (root / "protocol.sha256").read_text().split()[0]:
        raise ValueError("Protocol differs from its frozen digest")
    protocol = json.loads(raw)
    worlds = tuple(protocol["forecast_worlds"])
    cohorts = {
        "nextcloud": (("A", "nextcloud"),),
        "zuul": (("A", "zuul"),),
        "zuul_revise": (("A", "zuul_revise"),),
        "mixed": (("A", "nextcloud"), ("B", "zuul")),
    }
    if args.budget_baseline:
        extra = (root / "baseline_extension.json").read_bytes()
        extension = sha256(extra).hexdigest()
        if extension != (root / "baseline_extension.sha256").read_text().split()[0]:
            raise ValueError("Budget baseline registration differs from the frozen digest")
        rows = []
        for cohort, specs in cohorts.items():
            for name, condition in protocol["conditions"].items():
                _, _, components, _ = compiled_portfolio(specs, condition, worlds)
                for values in product(worlds, repeat=len(specs)):
                    truth = {owner: value for (owner, _), value in zip(specs, values, strict=True)}
                    rows.append({"cohort": cohort, "condition": name, "arm": "budget_rule", "truth": truth,
                                 **execute_components(components, truth, "budget_rule")})
        (root / "budget_rule_episodes.jsonl").write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8"
        )
        print(f"Scored {len(rows)} budget-aware baseline episodes", flush=True)
        return
    sources = source_audit(protocol)
    rows, equivalence, scale = [], {}, []
    for cohort, specs in cohorts.items():
        for name, condition in protocol["conditions"].items():
            stages, groups, components, caps = compiled_portfolio(specs, condition, worlds)
            flat = flat_contract(stages, specs, caps, worlds)
            equivalence[f"{cohort}/{name}"] = {"components": groups, "component": exact_initial(components),
                                              "flat_exact": exact_initial((flat,))}
            for values in product(worlds, repeat=len(specs)):
                truth = {owner: value for (owner, _), value in zip(specs, values, strict=True)}
                for arm in protocol["controllers"]:
                    if arm == "flat_exact":
                        result = flat.execute(";".join(values), "contingent")
                    else:
                        result = execute_components(components, truth, "contingent" if arm == "component" else arm)
                    rows.append({"cohort": cohort, "condition": name, "arm": arm, "truth": truth, **result})
            print("scored", cohort, name, flush=True)
    for size in (1, 2, 4, 8, 16, 32):
        specs = tuple((f"W{i}", "nextcloud" if i % 2 == 0 else "zuul") for i in range(size))
        stages, groups, components, caps = compiled_portfolio(specs, protocol["conditions"]["one_confirmation"], worlds)
        flat = flat_contract(stages, specs, caps, worlds)
        scale.append({"workflows": size, "components": len(groups), "component": exact_initial(components),
                      "flat_exact": exact_initial((flat,)) if flat else {"status": "world_support_cap"}})
        print("scaled", size, flush=True)

    summary = defaultdict(Counter)
    for row in rows:
        bucket = summary[f"{row['cohort']}/{row['condition']}/{row['arm']}"]
        bucket["trials"] += 1
        bucket[row["status"]] += 1
        if row["status"] == "scored":
            for metric in ("released", "confirmations", "units"):
                bucket[metric] += row[metric]
    report = {"protocol_sha256": digest, "sources": sources, "episodes": len(rows),
              "groups": summary, "equivalence": equivalence, "scaling": scale,
              "pooled_cap_witness": pooled_counterexample()}
    (root / "episodes.jsonl").write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    (root / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
