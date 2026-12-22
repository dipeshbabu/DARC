"""Exact pooled-budget search with local beliefs and symmetric state reuse."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import cache
from math import prod
from typing import Callable, Generic, Hashable, TypeVar

from darc.compiler.contingent_authorization import PlanningLimit, Step


Local = TypeVar("Local", bound=Hashable)
Budget = tuple[int, int]
Score = tuple[int, int, int]


@dataclass(frozen=True)
class Factor(Generic[Local]):
    kind: str
    state: Local
    worlds: tuple[str, ...]


@dataclass(frozen=True)
class PoolChoice:
    slot: int | None
    action: str
    value: Score


class PooledPlanner(Generic[Local]):
    """Search the public product state without materializing joint worlds.

    A factor must have independent hidden variables and a local transition
    and observation model. Equal kinds must have interchangeable normalized
    state and action semantics. Scope remains attached to the original slot
    at execution, never to a representative of a symmetry class.
    """

    def __init__(
        self,
        actions: Callable[[Factor[Local], Budget], tuple[str, ...]],
        step: Callable[[Factor[Local], str, str], Step[Local]],
        reward: Callable[[Factor[Local]], int],
        cost: Callable[[str], Budget],
        *,
        state_key: Callable[[Local], object] = repr,
        symmetry: bool = True,
        limit: int = 25000,
    ):
        self.actions = actions
        self.step = step
        self.reward = reward
        self.cost = cost
        self.state_key = state_key
        self.symmetry = symmetry
        self.limit = limit
        self.expanded = 0
        self.branches = cache(self._branches)
        self.search = cache(self._search)

    def _branches(self, factor, action):
        groups: dict[Step[Local], list[str]] = defaultdict(list)
        for world in factor.worlds:
            groups[self.step(factor, action, world)].append(world)
        return tuple(Factor(factor.kind, result.state, tuple(worlds)) for result, worlds in groups.items())

    def order(self, factors):
        indexed = tuple(enumerate(factors))
        if not self.symmetry:
            return indexed
        return tuple(sorted(indexed, key=lambda row: (row[1].kind, self.state_key(row[1].state), row[1].worlds)))

    def _search(self, factors, budget):
        if self.expanded >= self.limit:
            raise PlanningLimit(f"No pooled result within {self.limit} expanded states")
        self.expanded += 1
        mass = prod(len(factor.worlds) for factor in factors)
        best = PoolChoice(None, "stop", (mass * sum(self.reward(factor) for factor in factors), 0, 0))
        considered = set()
        for i, factor in enumerate(factors):
            if self.symmetry and factor in considered:
                continue
            considered.add(factor)
            for action in self.actions(factor, budget):
                units, confirmations = self.cost(action)
                left, prompts = budget[0] - units, budget[1] - confirmations
                if left < 0 or prompts < 0:
                    raise ValueError("Action exceeds its pooled budget")
                branches = [
                    self.choose(factors[:i] + (child,) + factors[i + 1:], (left, prompts)).value
                    for child in self.branches(factor, action)
                ]
                goals, user, spend = (sum(column) for column in zip(*branches, strict=True))
                score = goals, user - mass * confirmations, spend - mass * units
                if score > best.value:
                    best = PoolChoice(i, action, score)
        return best

    def choose(self, factors, budget):
        ordered = self.order(factors)
        decision = self.search(tuple(factor for _, factor in ordered), budget)
        slot = None if decision.slot is None else ordered[decision.slot][0]
        return PoolChoice(slot, decision.action, decision.value)
