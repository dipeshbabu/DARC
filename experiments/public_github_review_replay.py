"""Replay verification choices using archived GitHub reviews and frozen commit scopes."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import timedelta
from fractions import Fraction
from functools import cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from experiments.evidence_selection_study import Boundary, PreparedEffect
from experiments.fetch_observed_approvals import save, utc
from experiments.observed_approval_study import STOP, WAIT, ZERO, add


REVIEW_ROLES = {"OWNER", "MEMBER", "COLLABORATOR"}


def is_project_approval(event):
    return event["state"] == "APPROVED" and event["human"] and event["association"] in REVIEW_ROLES


def project_case(scope, history, origin, hours):
    marks = [origin + timedelta(hours=hour) for hour in hours]
    by_time = sorted(history["events"], key=lambda event: (utc(event["submitted_at"]), event["review_id"]))
    in_window = [event for event in by_time if utc(event["submitted_at"]) <= marks[-1]]
    first_notice = in_window[0]["submitted_at"] if in_window else None
    matching = [event for event in in_window if is_project_approval(event)
                and event["revision"] == scope["revision"]]
    foreign = [event for event in in_window if is_project_approval(event)
               and event["revision"] and event["revision"] != scope["revision"]]
    proof = matching[0] if matching else None

    def bucket(stamp):
        if stamp is None:
            return len(hours)
        return next((i for i, time in enumerate(marks) if utc(stamp) <= time), len(hours))

    return {**scope, "notice_bin": bucket(first_notice), "receipt_bin": bucket(proof["submitted_at"] if proof else None),
            "first_notice": first_notice, "receipt": proof, "mismatched_approvals": len(foreign)}


def load_cases(root, protocol):
    raw = (root / "scopes.json").read_bytes()
    assert sha256(raw).hexdigest() == (root / "scopes.sha256").read_text().strip()
    manifest = json.loads(raw)
    assert manifest["protocol_sha256"] == (root / "protocol.sha256").read_text().strip()
    reviews_raw = (root / "reviews.json").read_bytes()
    history = {(row["domain"], row["id"]): row for row in json.loads(reviews_raw)}
    groups = defaultdict(list)
    for scope in manifest["scopes"]:
        groups[scope["domain"], scope["split"], scope["pair"]].append(scope)
    pairs, excluded = [], []
    for (domain, split, pair), members in sorted(groups.items()):
        if len(members) != 2 or any("events" not in history.get((domain, case["id"]), {}) for case in members):
            excluded.append({"domain": domain, "split": split, "pair": pair,
                             "objects": [case["id"] for case in members]})
            continue
        assert [case["slot"] for case in members] == [0, 1]
        origin = max(utc(case["created_at"]) for case in members)
        cases = [project_case(case, history[domain, case["id"]], origin, protocol["checkpoint_hours"])
                 for case in members]
        pairs.append({"domain": domain, "split": split, "pair": pair, "origin": origin.isoformat(), "cases": cases})
    return pairs, excluded, sha256(reviews_raw).hexdigest()


class NotificationPlanner:
    """Finite-horizon policy with independently fitted notice and receipt states."""

    def __init__(self, hours, observed):
        self.hours = tuple(hours)
        self.worlds = tuple((notice, receipt) for notice in range(len(hours) + 1)
                            for receipt in range(notice, len(hours) + 1))
        self.weights = tuple(len(self.worlds) * observed[world] + 1 for world in self.worlds)
        self.full = (1 << len(self.worlds)) - 1
        self.noticed = tuple(sum(1 << i for i, world in enumerate(self.worlds) if world[0] <= epoch)
                             for epoch in range(len(hours)))
        self.verified = tuple(sum(1 << i for i, world in enumerate(self.worlds) if world[1] <= epoch)
                              for epoch in range(len(hours)))
        self.mass = cache(self.mass)
        self.single = cache(self.single)
        self.fixed = cache(self.fixed)
        self.exact = cache(self.exact)
        self.one_step = cache(self.one_step)

    def mass(self, mask):
        return sum(weight for i, weight in enumerate(self.weights) if mask & (1 << i))

    def partition(self, mask, visible):
        if not mask:
            return ((0, Fraction(1)),)
        return tuple((part, Fraction(self.mass(part), self.mass(mask)))
                     for part in (mask & visible, mask & ~visible) if part)

    def wait(self, epoch, state, cap, continuation):
        if epoch + 1 == len(self.hours):
            return ZERO
        future = self.noticed[epoch + 1]
        value = ZERO
        for updates in product(*(self.partition(mask, future) for mask in state)):
            beliefs, probabilities = zip(*updates, strict=True)
            weight = Fraction(1)
            for probability in probabilities:
                weight *= probability
            value = add(value, tuple(weight * item for item in continuation(epoch + 1, beliefs, cap)[0]))
        return value

    def poll(self, epoch, state, cap, slot, continuation):
        value = (Fraction(0), Fraction(0), Fraction(-1))
        for branch, weight in self.partition(state[slot], self.verified[epoch]):
            passed = bool(branch & self.verified[epoch])
            update = state[:slot] + (0 if passed else branch,) + state[slot + 1:]
            payoff = continuation(epoch, update, cap - 1)[0]
            if passed:
                payoff = add(payoff, (Fraction(1), Fraction(-self.hours[epoch]), Fraction(0)))
            value = add(value, tuple(weight * metric for metric in payoff))
        return value

    def choose(self, epoch, state, cap, continuation):
        if not cap or not any(state):
            return ZERO, STOP
        options = [(ZERO, STOP), (self.wait(epoch, state, cap, continuation), WAIT)]
        for slot, mask in enumerate(state):
            if mask and mask & self.verified[epoch]:
                options.append((self.poll(epoch, state, cap, slot, continuation), slot))
        return max(options, key=lambda option: option[0])

    def single(self, epoch, state, cap):
        return self.choose(epoch, state, cap, self.single)

    def fixed(self, epoch, state, cap):
        best = ZERO
        for left in range(cap + 1):
            values = [self.single(epoch, (mask,), amount)[0] for mask, amount in zip(state, (left, cap-left), strict=True)]
            best = max(best, add(*values))
        return best, STOP

    def exact(self, epoch, state, cap):
        return self.choose(epoch, state, cap, self.exact)

    def one_step(self, epoch, state, cap):
        return self.choose(epoch, state, cap, self.fixed)


def execute(pair, planner, mode, arm, cap):
    state = [planner.full, planner.full]
    read_before = {}
    rows = []
    boundary = Boundary(use_leases=True)
    for epoch, hours in enumerate(planner.hours):
        for slot, case in enumerate(pair["cases"]):
            known = planner.noticed[epoch]
            state[slot] &= known if case["notice_bin"] <= epoch else ~known
        attempted = set()
        while len(rows) < cap:
            notified = [i for i, case in enumerate(pair["cases"])
                        if state[i] and case["notice_bin"] <= epoch and i not in attempted]
            if mode == "scoped_status":
                choices = [i for i in notified if pair["cases"][i]["receipt_bin"] <= epoch]
                selected = min(choices, default=STOP)
            elif arm == "event_driven":
                selected = min(notified, key=lambda i: (i in read_before, read_before.get(i, -1), i),
                               default=STOP)
            else:
                solver = planner.exact if arm == "darc" else planner.one_step
                selected = solver(epoch, tuple(state), cap - len(rows))[1]
            if selected < 0:
                break
            assert selected in notified
            case = pair["cases"][selected]
            passed = case["receipt_bin"] <= epoch
            event = {"hour": hours, "object": case["id"], "passed": passed}
            attempted.add(selected)
            read_before[selected] = epoch
            if passed:
                proof = case["receipt"]
                assert proof["revision"] == case["revision"] and is_project_approval(proof)
                revision = int(case["revision"], 16)
                effect = PreparedEffect(f"{case['repo']}#{case['id']}/review/{proof['review_id']}", revision)
                boundary.issue(effect)
                assert boundary.authorize(effect, revision)
                event["review_id"] = proof["review_id"]
                event["scope"] = effect.effect
                state[selected] = 0
            else:
                state[selected] &= ~planner.verified[epoch]
            rows.append(event)
    return {"domain": pair["domain"], "pair": pair["pair"], "mode": mode, "arm": arm, "cap": cap, "checks": rows}


def summarize(pairs, rows, hours):
    availability = defaultdict(Counter)
    for pair in pairs:
        cell = availability[f"{pair['domain']}/{pair['split']}"]
        for case in pair["cases"]:
            cell.update(workflows=1, notified=case["first_notice"] is not None,
                        available=case["receipt"] is not None, mismatched_approvals=case["mismatched_approvals"],
                        mismatched_workflows=bool(case["mismatched_approvals"]))
    scores, outcomes = defaultdict(Counter), defaultdict(dict)
    for row in rows:
        events = row["checks"]
        completed = [event for event in events if event["passed"]]
        key = f"{row['domain']}/{row['mode']}/{row['cap']}/{row['arm']}"
        scores[key].update(cases=1, verified=len(completed), checks=len(events),
                           hours=sum(event["hour"] for event in completed),
                           early=sum(event["hour"] <= hours[1] for event in completed))
        outcomes[row["domain"], row["mode"], row["cap"], row["pair"]][row["arm"]] = len(completed)
    comparisons = defaultdict(Counter)
    for (domain, mode, cap, _), values in outcomes.items():
        for arm in ("one_step", "event_driven"):
            delta = values["darc"] - values[arm]
            comparisons[f"{domain}/{mode}/{cap}/{arm}"].update(wins=delta > 0, ties=delta == 0, losses=delta < 0)
    return {"availability": availability, "scores": scores, "paired_completion": comparisons}


def deadline_only(pairs, caps):
    """Descriptive control added after observing that the planners defer checks."""
    totals = defaultdict(Counter)
    for pair in pairs:
        if pair["split"] != "test":
            continue
        candidates = [case for case in pair["cases"] if case["first_notice"] is not None]
        for cap in caps:
            selected = candidates[:cap]
            totals[f"{pair['domain']}/{cap}"].update(
                pairs=1, checks=len(selected), verified=sum(case["receipt"] is not None for case in selected))
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    root = parser.parse_args().study
    raw = (root / "protocol.json").read_bytes()
    digest = sha256(raw).hexdigest()
    assert digest == (root / "protocol.sha256").read_text().strip()
    protocol = json.loads(raw)
    hours = protocol["checkpoint_hours"]
    pairs, excluded, history_digest = load_cases(root, protocol)
    episodes = []
    for domain in protocol["projects"]:
        observed = Counter((case["notice_bin"], case["receipt_bin"])
                           for pair in pairs if pair["domain"] == domain and pair["split"] == "prior"
                           for case in pair["cases"])
        assert observed, f"No prior cases for {domain}"
        prior = NotificationPlanner(hours, observed)
        test = [pair for pair in pairs if pair["domain"] == domain and pair["split"] == "test"]
        assert test, f"No evaluation cases for {domain}"
        episodes.extend(execute(pair, prior, mode, arm, cap) for pair, mode, arm, cap in product(
            test, protocol["notification_modes"], protocol["arms"], protocol["read_caps"]))
    save(root / "pairs.json", pairs)
    (root / "episodes.jsonl").write_text("".join(json.dumps(row) + "\n" for row in episodes), encoding="utf-8")
    data = {"protocol_sha256": digest, "review_history_sha256": history_digest, "excluded_pairs": excluded,
            "episodes": len(episodes), "post_hoc_deadline_only": deadline_only(pairs, protocol["read_caps"]),
            **summarize(pairs, episodes, hours)}
    save(root / "results.json", data)
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
