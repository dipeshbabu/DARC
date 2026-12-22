"""Finite contingent search over observed, revision-bound authorization states."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import cache
from typing import Callable, Generic, Hashable, TypeVar


State = TypeVar("State", bound=Hashable)
Score = tuple[int, int, int]


@dataclass(frozen=True)
class Step(Generic[State]):
    state: State
    observation: str


@dataclass(frozen=True)
class ContingentDecision:
    action: str
    value: Score
    expanded: int


class PlanningLimit(RuntimeError):
    """The registered search limit was reached before an exact result."""


def plan(
    *,
    initial: State,
    worlds: tuple[str, ...],
    actions: Callable[[State], tuple[str, ...]],
    transition: Callable[[State, str, str], Step[State]],
    payoff: Callable[[State], Score],
    mode: str = "handoff",
    is_dispatch: Callable[[str], bool] = lambda action: False,
    dispatch_payoff: Callable[[State], Score] | None = None,
    dominated: Callable[[State, Step[State]], bool] | None = None,
    max_expanded: int | None = None,
) -> ContingentDecision:
    """Optimize joint completion and evidence cost over equally weighted worlds.

    The same transition interface serves the standard contingent baseline.
    Handoff search prunes a move only when its single outcome gives no
    information and the caller supplies an identical, cheaper public state.
    Runtime execution must separately check the selected action.
    """
    if not worlds:
        raise ValueError("No compatible worlds")
    if mode not in {"handoff", "contingent", "batch"}:
        raise ValueError(f"Unknown planning mode {mode}")
    expanded = 0

    def total(state, count, *, at_dispatch=False):
        score = dispatch_payoff(state) if at_dispatch and dispatch_payoff else payoff(state)
        return tuple(component * count for component in score)

    @cache
    def search(state, compatible):
        nonlocal expanded
        if max_expanded is not None and expanded >= max_expanded:
            raise PlanningLimit(f"No exact result within {max_expanded} expanded states")
        expanded += 1
        best, selected = total(state, len(compatible)), "stop"
        for action in actions(state):
            successors: dict[Step[State], list[str]] = defaultdict(list)
            for world in compatible:
                successors[transition(state, action, world)].append(world)
            if mode == "handoff" and len(successors) == 1:
                sole = next(iter(successors))
                if sole.state == state or (dominated is not None and dominated(state, sole)):
                    continue
            values = []
            for outcome, partition in successors.items():
                if outcome.state == state:
                    if len(partition) == len(compatible):
                        values.append(total(state, len(partition)))
                    else:
                        values.append(search(state, tuple(partition))[0])
                elif mode == "batch" and is_dispatch(action):
                    values.append(total(outcome.state, len(partition), at_dispatch=True))
                else:
                    values.append(search(outcome.state, tuple(partition))[0])
            value = tuple(sum(components) for components in zip(*values, strict=True))
            if value > best:
                best, selected = value, action
        return best, selected

    value, action = search(initial, worlds)
    return ContingentDecision(action, value, expanded)
