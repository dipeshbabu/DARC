"""Bound rollout's completion gap without expanding the full policy tree."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from functools import cache
from hashlib import sha256
from itertools import product
from pathlib import Path
from time import perf_counter

from darc.compiler.contingent_authorization import PlanningLimit
from experiments.pooled_approval_study import Allocation, Conditions, action_cost, mass_of, template


def rollout_value(allocation, factors, budget):
    """Integrate the observations of the selected policy only."""
    @cache
    def evaluate(state, left):
        selected = allocation.rollout(state, left)
        if selected.slot is None:
            return mass_of(state) * sum(allocation.conditions.reward(factor) for factor in state)

        slot = selected.slot
        units, confirmations = action_cost(selected.action)
        remaining = left[0] - units, left[1] - confirmations
        return sum(
            evaluate(state[:slot] + (child,) + state[slot + 1:], remaining)
            for child in allocation.planner.branches(state[slot], selected.action)
        )

    return evaluate(factors, budget), evaluate.cache_info().currsize


def revealed_value(allocation, factors, budget):
    """Reveal response conditions, while keeping all receipt and budget checks."""
    total = 0
    for worlds in product(*(factor.worlds for factor in factors)):
        revealed = tuple(
            replace(factor, worlds=(world,))
            for factor, world in zip(factors, worlds, strict=True)
        )
        ordered = tuple(factor for _, factor in allocation.planner.order(revealed))
        total += allocation.split(ordered, budget)[0][0]
    return total


def bounds(conditions, kinds, budget):
    factors = conditions.factors(kinds)
    allocation = Allocation(conditions, conditions.planner())
    row = {"world_mass": mass_of(factors)}
    for name, measure in (("rollout", rollout_value), ("revealed", revealed_value)):
        started = perf_counter()
        try:
            row[name] = measure(allocation, factors, budget)
        except PlanningLimit:
            row[name] = "cap"
        row[name + "_seconds"] = perf_counter() - started

    rollout = row["rollout"]
    upper = row["revealed"]
    if isinstance(rollout, tuple):
        lower, row["rollout_policy_states"] = rollout
        row["rollout"] = lower
        if isinstance(upper, int):
            assert lower <= upper
            row["completion_gap_sum"] = upper - lower

    allocation.split.cache_clear()
    allocation.rollout.cache_clear()
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    root = parser.parse_args().study
    registration = root / "completion_bound_protocol.json"
    protocol_raw = registration.read_bytes()
    digest = sha256(protocol_raw).hexdigest()
    assert digest == registration.with_suffix(".sha256").read_text().strip()
    parent_raw = (root / "protocol.json").read_bytes()
    assert sha256(parent_raw).hexdigest() == json.loads(protocol_raw)["parent_protocol_sha256"]
    protocol = json.loads(parent_raw)
    prior = json.loads((root / "results.json").read_bytes())
    conditions = Conditions(protocol["worlds"])
    rows = {}
    for name, exact in prior["exact"].items():
        portfolio, case = name.split("/")
        kinds = tuple(protocol["portfolios"][portfolio])
        caps = protocol["budgets"][case]
        receipts = sum(stage.receipt for kind in kinds for stage in template(kind))
        budget = receipts + caps["extra_units"], caps["confirmations"]
        row = bounds(conditions, kinds, budget)
        if isinstance(row["rollout"], int) and isinstance(row["revealed"], int):
            assert row["rollout"] == prior["groups"][f"{name}/rollout"]["released"]
            assert row["rollout"] <= exact["value_sum"][0] <= row["revealed"]
        rows[name] = row
        print(name, row, flush=True)

    for previous in prior["scaling"]:
        size = previous["workflows"]
        kinds = tuple("documenso" if slot % 2 == 0 else "prow" for slot in range(size))
        row = bounds(conditions, kinds, (8, 1))
        if previous["canonical"]["status"] == "exact":
            assert row["rollout"] <= previous["canonical"]["value_sum"][0] <= row["revealed"]
        rows[f"scaling/{size}"] = row
        print(f"scaling/{size}", row, flush=True)
    (root / "completion_bounds.json").write_text(
        json.dumps({"protocol_sha256": digest, "cases": rows}, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
