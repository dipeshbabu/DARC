"""Plan evidence requests and exact dispatches across declared workflow handoffs."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache


def indices(mask: int):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


@dataclass(frozen=True)
class Move:
    kind: str
    effects: int
    cost: int = 0
    confirmations: int = 0


@dataclass(frozen=True)
class HandoffPolicy:
    """An effect graph with a declared, revision-specific evidence catalog.

    Query results are treated as successful inside the forecast. Observed
    failures must be passed back to the planner, and dispatch always requires
    affirmative evidence for the exact current revision.
    """

    prerequisites: tuple[int, ...]
    ledger_by_phase: tuple[int, ...]

    @property
    def universe(self) -> int:
        return (1 << len(self.prerequisites)) - 1

    def ready(self, pending: int) -> int:
        return sum(1 << i for i in indices(pending) if not self.prerequisites[i] & pending)

    def queries(self, phase: int, eligible: int, checked: int, approved: int) -> list[Move]:
        catalog = self.ledger_by_phase[min(phase, len(self.ledger_by_phase) - 1)]
        unchecked = eligible & ~checked
        unapproved = eligible & ~approved
        ledger = unapproved & catalog
        queries = [
            *(Move("verify", 1 << i, 1) for i in indices(unchecked)),
            *(Move("ledger", 1 << i, 1) for i in indices(ledger)),
        ]
        if unchecked.bit_count() > 1:
            queries.append(Move("verify", unchecked, 2))
        if ledger.bit_count() > 1:
            queries.append(Move("ledger", ledger, 2))
        if unapproved:
            queries.append(Move("confirm", unapproved, 3, 1))
        return queries

    def choose(
        self,
        *,
        phase: int,
        pending: int,
        proposed: int,
        checked: int,
        approved: int,
        blocked: int,
        budget: int,
        confirmations: int,
        across_handoffs: bool = True,
    ) -> Move | None:
        """Maximize covered effects, then minimize prompts, spend and dispatches."""

        @cache
        def solve(epoch, remaining, eligible, verified, consent, unavailable, funds, approvals):
            best_score, best_move = (0, 0, 0, 0), None
            eligible &= self.ready(remaining) & ~unavailable
            if not eligible:
                return best_score, best_move
            proven = eligible & verified & consent
            subset = proven
            while subset:
                if across_handoffs:
                    rest = remaining & ~subset
                    future = solve(epoch + 1, rest, rest, 0, 0, 0, funds, approvals)[0]
                else:
                    future = (0, 0, 0, 0)
                score = (subset.bit_count() + future[0], future[1], future[2], future[3] - 1)
                if score > best_score:
                    best_score, best_move = score, Move("dispatch", subset)
                subset = (subset - 1) & proven

            for query in self.queries(epoch, eligible, verified, consent):
                if query.cost > funds or query.confirmations > approvals:
                    continue
                observed = solve(
                    epoch, remaining, eligible,
                    verified | query.effects if query.kind == "verify" else verified,
                    consent if query.kind == "verify" else consent | query.effects,
                    unavailable, funds - query.cost, approvals - query.confirmations,
                )[0]
                score = (observed[0], observed[1] - query.confirmations,
                         observed[2] - query.cost, observed[3])
                if score > best_score:
                    best_score, best_move = score, query
            return best_score, best_move

        return solve(phase, pending, proposed, checked, approved, blocked, budget, confirmations)[1]
