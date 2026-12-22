"""Select trusted observations before granting effects under partial state."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import cache
from itertools import combinations


@dataclass(frozen=True)
class EvidenceSource:
    """Response contract for one read or confirmation in the current revision."""

    name: str
    cost: int
    requires_confirmation: bool
    responses: tuple[str, ...]


@dataclass(frozen=True)
class EvidencePolicy:
    """Finite authorized-effect sets and evidence responses, indexed by state."""

    permissions: tuple[frozenset[str], ...]
    sources: tuple[EvidenceSource, ...]

    def __post_init__(self) -> None:
        if not self.permissions:
            raise ValueError("At least one feasible state is required")
        if len({source.name for source in self.sources}) != len(self.sources):
            raise ValueError("Evidence source names must be unique")
        if any(
            type(source.cost) is not int or source.cost < 1
            or len(source.responses) != len(self.permissions)
            for source in self.sources
        ):
            raise ValueError("Each evidence source needs a positive cost and one response per state")

    def allowed(self, candidates: tuple[int, ...]) -> frozenset[str]:
        if not candidates:
            return frozenset()
        return frozenset.intersection(*(self.permissions[state] for state in candidates))

    def observe(self, candidates: tuple[int, ...], source: int, response: str) -> tuple[int, ...]:
        answers = self.sources[source].responses
        return tuple(state for state in candidates if answers[state] == response)

    def branches(self, candidates: tuple[int, ...], source: int) -> tuple[tuple[int, ...], ...]:
        groups: dict[str, list[int]] = defaultdict(list)
        answers = self.sources[source].responses
        for state in candidates:
            groups[answers[state]].append(state)
        return tuple(tuple(group) for group in groups.values())

    def affordable(self, remaining: tuple[int, ...], budget: int, confirmations: int) -> tuple[int, ...]:
        return tuple(index for index in remaining if self.sources[index].cost <= budget
                     and self.sources[index].requires_confirmation <= confirmations)

    def terminal_value(self, candidates: tuple[int, ...], requested: frozenset[str]) -> tuple[int, ...]:
        """Sum success and permitted requested effects over equal-weight states."""
        allowed = self.allowed(candidates) & requested
        complete = sum(self.permissions[state] & requested <= allowed for state in candidates)
        return complete, len(allowed) * len(candidates), 0, 0

    def choose(
        self,
        candidates: tuple[int, ...],
        remaining: tuple[int, ...],
        requested: frozenset[str],
        budget: int,
        confirmations: int,
        *,
        max_depth: int | None = None,
    ) -> int | None:
        """Optimize success, then completed effects, then evidence burden."""
        depth = len(remaining) if max_depth is None else max_depth

        @cache
        def search(states, sources, funds, approvals, steps):
            best = self.terminal_value(states, requested)
            selected = None
            if steps == 0 or best[0] == len(states):
                return best, selected
            for index in self.affordable(sources, funds, approvals):
                branches = self.branches(states, index)
                if len(branches) < 2:
                    continue
                source = self.sources[index]
                next_sources = tuple(other for other in sources if other != index)
                values = [
                    search(group, next_sources, funds - source.cost,
                           approvals - source.requires_confirmation, steps - 1)[0]
                    for group in branches
                ]
                complete, effects, human, cost = map(sum, zip(*values, strict=True))
                score = (
                    complete,
                    effects,
                    human - len(states) * source.requires_confirmation,
                    cost - len(states) * source.cost,
                )
                if score > best:
                    best, selected = score, index
            return best, selected

        return search(candidates, remaining, budget, confirmations, depth)[1]

    def greedy(
        self,
        candidates: tuple[int, ...],
        remaining: tuple[int, ...],
        requested: frozenset[str],
        budget: int,
        confirmations: int,
    ) -> int | None:
        """Baseline that splits conflicting authorization states per unit cost."""
        decisions = {index: self.permissions[index] & requested for index in candidates}
        conflicting = [
            (left, right) for left, right in combinations(candidates, 2)
            if decisions[left] != decisions[right]
        ]
        best = (0.0, 0, 0)
        selected = None
        for index in self.affordable(remaining, budget, confirmations):
            source = self.sources[index]
            resolved_pairs = sum(source.responses[left] != source.responses[right]
                                 for left, right in conflicting)
            value = (resolved_pairs / source.cost, -source.requires_confirmation, -source.cost)
            if value > best:
                best, selected = value, index
        return selected
