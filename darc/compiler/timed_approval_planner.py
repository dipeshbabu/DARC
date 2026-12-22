"""Plan one reviewer request against independently forecast approval arrivals."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from math import prod

from darc.compiler.contingent_authorization import PlanningLimit


@dataclass(frozen=True)
class ReviewArrival:
    workflow: str
    reviewer: str
    hours_left: float
    organic_per_hour: float
    requested_per_hour: float
    can_request: bool


def choose_request(reviews, *, tick_hours, next_tick_hours=None, one_step=False, limit=25000):
    """Return the review to request now, or None to wait for the next update.

    A request changes one review's arrival rate until the next checkpoint.
    All remaining approvals arrive independently in this planning model.
    Receipts and execution eligibility are established separately by the host.
    """
    if not reviews or not any(review.can_request for review in reviews):
        return None
    horizon = max(review.hours_left for review in reviews)
    if tick_hours <= 0 or horizon <= 0:
        return None
    first = tick_hours if next_tick_hours is None else min(tick_hours, next_tick_hours)
    if first <= 0:
        return None
    checkpoints = [0.0, min(horizon, first)]
    while checkpoints[-1] < horizon:
        checkpoints.append(min(horizon, checkpoints[-1] + tick_hours))
        if len(checkpoints) > 97:
            raise PlanningLimit("Approval forecast exceeds 96 intervals")
    groups = {}
    for slot, review in enumerate(reviews):
        groups.setdefault(review.workflow, []).append(slot)

    def chance(rate, hours):
        return 1 - (1 - rate) ** max(0.0, hours)

    @cache
    def natural(phase, mask):
        return tuple(1.0 if mask & (1 << i) else chance(review.organic_per_hour,
                      review.hours_left - checkpoints[phase]) for i, review in enumerate(reviews))

    @cache
    def immediate(phase, mask):
        if phase == len(checkpoints) - 1:
            return 0.0, None
        baseline = natural(phase, mask)
        current, following = checkpoints[phase:phase + 2]
        best = (0.0, None)
        for slot, item in enumerate(reviews):
            if not item.can_request or mask & (1 << slot) or item.hours_left <= current:
                continue
            interval = min(following, item.hours_left) - current
            remaining = item.hours_left - current - interval
            boost = (chance(item.requested_per_hour, interval) - chance(item.organic_per_hour, interval))
            gain = boost * (1 - item.organic_per_hour) ** max(0.0, remaining)
            gain *= prod(baseline[other] for other in groups[item.workflow] if other != slot)
            if gain > best[0] + 1e-12:
                best = gain, slot
        return best

    expanded = 0

    def wait_gain(phase, mask, continuation):
        nonlocal expanded
        start, end = checkpoints[phase:phase + 2]
        branches = {mask: 1.0}
        for slot, item in enumerate(reviews):
            if mask & (1 << slot):
                continue
            probability = chance(item.organic_per_hour, min(end, item.hours_left) - start)
            if probability:
                bit = 1 << slot
                branches = {
                    state: weight
                    for prior, mass in branches.items()
                    for state, weight in ((prior, mass * (1 - probability)), (prior | bit, mass * probability))
                    if weight > 0
                }
                if expanded + len(branches) > limit:
                    raise PlanningLimit("Approval forecast reached the branch limit")
        expanded += len(branches)
        if expanded > limit:
            raise PlanningLimit("Approval forecast reached the branch limit")
        return sum(mass * continuation(phase + 1, state)[0] for state, mass in branches.items())

    @cache
    def exact(phase, mask):
        ask = immediate(phase, mask)
        if phase >= len(checkpoints) - 2:
            return ask
        later = wait_gain(phase, mask, exact)
        return (later, None) if later > ask[0] + 1e-12 else ask

    if not one_step:
        slot = exact(0, 0)[1]
    else:
        ask = immediate(0, 0)
        later = wait_gain(0, 0, immediate)
        slot = None if later > ask[0] + 1e-12 else ask[1]
    return None if slot is None else reviews[slot]
