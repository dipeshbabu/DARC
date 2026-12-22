"""Compare permission-preserving planning policies on historical approval events."""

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
from statistics import median

from experiments.evidence_selection_study import Boundary, PreparedEffect
from experiments.fetch_observed_approvals import save, utc


STOP, WAIT = -2, -1
ZERO = (Fraction(0), Fraction(0), Fraction(0))


def add(a, b):
    return tuple(left + right for left, right in zip(a, b, strict=True))


def earliest(scope, events):
    """Identify the first conjunction within a PR or current Gerrit patch set."""
    labels, votes = {}, {}
    current_patch = 0
    for event in events:
        kind = event["kind"]
        if scope["source"] == "website":
            assert event["label"] in scope["receipts"]
            if kind == "labeled":
                labels[event["label"]] = event
            else:
                assert kind == "unlabeled"
                labels.pop(event["label"], None)
            receipts = [labels[label] for label in scope["receipts"] if label in labels]
        else:
            if kind == "patch":
                current_patch = event["patch"]
                votes.clear()
            elif current_patch and event["patch"] == current_patch:
                if kind == "clear":
                    votes = {key: value for key, value in votes.items() if key[0] != event["label"]}
                else:
                    assert kind == "vote"
                    votes[event["label"], event["actor"]] = event
            receipts = [
                next((vote for (name, _), vote in votes.items() if name == label and vote["value"] in values), None)
                for label, values in (("Verified", (1, 2)), ("Workflow", (1,)))
            ]
        if len(receipts) == 2 and all(receipts):
            return {"at": event["at"], "patch": current_patch, "receipts": receipts}
    return None


class Planner:
    def __init__(self, hours, mass):
        self.hours = tuple(hours)
        self.mass = tuple(mass)
        self.done = len(hours) + 1
        self.local = cache(self.local)
        self.fixed = cache(self.fixed)
        self.exact = cache(self.exact)
        self.rollout = cache(self.rollout)

    def probability(self, lower, epoch):
        return Fraction(sum(self.mass[lower:epoch + 1]), sum(self.mass[lower:]))

    def poll_value(self, lower, epoch, passed, failed):
        p = self.probability(lower, epoch)
        reward = (p, -self.hours[epoch] * p, Fraction(-1))
        continuation = tuple(p * yes + (1 - p) * no for yes, no in zip(passed, failed, strict=True))
        return add(reward, continuation)

    def local(self, epoch, lower, budget):
        if lower == self.done or not budget or epoch == len(self.hours):
            return ZERO, STOP
        wait = self.local(epoch + 1, lower, budget)[0], WAIT
        if lower > epoch:
            return wait if wait[0] > ZERO else (ZERO, STOP)
        failed = self.local(epoch + 1, epoch + 1, budget - 1)[0]
        poll = self.poll_value(lower, epoch, ZERO, failed), 0
        return max(((ZERO, STOP), wait, poll), key=lambda item: item[0])

    def fixed(self, epoch, state, budget):
        values = []
        for split in range(budget + 1):
            caps = (split, budget - split)
            values.append((add(*(self.local(epoch, lower, cap)[0]
                                 for lower, cap in zip(state, caps, strict=True))), caps))
        return max(values, key=lambda item: item[0])

    def choices(self, epoch, state, budget, continuation):
        if epoch == len(self.hours) or not budget or state == (self.done, self.done):
            return ZERO, STOP
        choices = [(ZERO, STOP), (continuation(epoch + 1, state, budget)[0], WAIT)]
        for slot, lower in enumerate(state):
            if lower > epoch:
                continue
            passed = state[:slot] + (self.done,) + state[slot + 1:]
            failed = state[:slot] + (epoch + 1,) + state[slot + 1:]
            score = self.poll_value(lower, epoch, continuation(epoch, passed, budget - 1)[0],
                                    continuation(epoch, failed, budget - 1)[0])
            choices.append((score, slot))
        return max(choices, key=lambda item: item[0])

    def exact(self, epoch, state, budget):
        return self.choices(epoch, state, budget, self.exact)

    def rollout(self, epoch, state, budget):
        return self.choices(epoch, state, budget, self.fixed)

    def static_action(self, epoch, state, local_caps):
        actions = [self.local(epoch, lower, cap)[1] for lower, cap in zip(state, local_caps, strict=True)]
        if 0 in actions:
            return actions.index(0)
        return WAIT if WAIT in actions else STOP


def load_cases(root, protocol):
    blob = (root / "scopes.json").read_bytes()
    assert sha256(blob).hexdigest() == (root / "scopes.sha256").read_text().strip()
    manifest = json.loads(blob)
    assert manifest["protocol_sha256"] == (root / "protocol.sha256").read_text().strip()
    raw = (root / "timelines.json").read_bytes()
    timelines = {(row["source"], row["id"]): row for row in json.loads(raw)}
    projection_digest = sha256((root / "source_projection.json").read_bytes()).hexdigest()
    groups = defaultdict(list)
    for scope in manifest["scopes"]:
        key = scope["source"], scope["split"], scope["pair"]
        groups[key].append(scope)
    pairs = []
    excluded = []
    for key, scopes in sorted(groups.items()):
        if len(scopes) != 2 or any(
            timelines[scope["source"], scope["id"]].get("projection_sha256") != projection_digest for scope in scopes
        ):
            excluded.append({"pair": key, "objects": [scope["id"] for scope in scopes]})
            continue
        assert [scope["slot"] for scope in scopes] == [0, 1]
        anchor = max(utc(scope["created"]) for scope in scopes)
        cases = []
        for scope in scopes:
            history = timelines[scope["source"], scope["id"]]
            milestones_through = anchor + timedelta(hours=max(protocol["checkpoint_hours"]))
            assert utc(history["through"]) == milestones_through
            events = history["events"]
            assert all(utc(event["at"]) <= milestones_through for event in events)
            reached = earliest(scope, events)
            observed = utc(reached["at"]) if reached else None
            category = next((i for i, hour in enumerate(protocol["checkpoint_hours"])
                             if observed and observed <= anchor + timedelta(hours=hour)),
                            len(protocol["checkpoint_hours"]))
            cases.append({"id": scope["id"], "url": scope["url"], "created": scope["created"],
                          "category": category, "milestone": reached})
        pairs.append({"source": key[0], "split": key[1], "pair": key[2],
                      "anchor": anchor.isoformat(), "cases": cases})
    return pairs, excluded, sha256(raw).hexdigest()


def execute(planner, pair, budget, arm):
    epoch = 0
    state = [0, 0]
    spent = 0
    boundary = Boundary(use_leases=True)
    local_caps = list(planner.fixed(0, tuple(state), budget)[1])
    events = []
    while epoch < len(planner.hours):
        if arm == "static":
            action = planner.static_action(epoch, state, local_caps)
        else:
            choose = planner.rollout if arm == "rollout" else planner.exact
            action = choose(epoch, tuple(state), budget - spent)[1]
        if action == STOP:
            break
        if action == WAIT:
            epoch += 1
            continue
        spent += 1
        assert spent <= budget and state[action] <= epoch
        case = pair["cases"][action]
        if arm == "static":
            local_caps[action] -= 1
            assert local_caps[action] >= 0
        hour = planner.hours[epoch]
        when = utc(pair["anchor"]) + timedelta(hours=hour)
        reached = case["milestone"]
        passed = case["category"] <= epoch
        events.append({"id": case["id"], "hour": hour, "at": when.isoformat(), "passed": passed})
        state[action] = planner.done if passed else epoch + 1
        if passed:
            assert reached and utc(reached["at"]) <= when and len(reached["receipts"]) == 2
            grant = PreparedEffect(f"{pair['source']}/{case['id']}/approval-milestone/{reached['at']}",
                                   reached["patch"])
            boundary.issue(grant)
            assert boundary.authorize(grant, reached["patch"])
            assert not boundary.authorize(grant, reached["patch"])
            events[-1]["effect"] = grant.effect
            events[-1]["delay_hours"] = (when - utc(reached["at"])).total_seconds() / 3600
    return {"source": pair["source"], "pair": pair["pair"], "arm": arm, "cap": budget, "events": events}


def summarize(pairs, rows, hours):
    scores = defaultdict(Counter)
    delays = defaultdict(list)
    by_pair = defaultdict(dict)
    for row in rows:
        key = f"{row['source']}/{row['cap']}/{row['arm']}"
        events = row["events"]
        score = scores[key]
        done = [event for event in events if event["passed"]]
        score.update(pairs=1, certified=len(done), by_24h=sum(event["hour"] <= 24 for event in done),
                     reads=len(events), certification_hours=sum(event["hour"] for event in done))
        delays[key].extend(event["delay_hours"] for event in done)
        by_pair[row["source"], row["pair"], row["cap"]][row["arm"]] = len(done)
    comparisons = defaultdict(Counter)
    for (source, _, cap), results in by_pair.items():
        for arm in ("static", "rollout"):
            difference = results["adaptive"] - results[arm]
            comparisons[f"{source}/{cap}/{arm}"].update(
                more=difference > 0, tied=difference == 0, fewer=difference < 0)
    availability = defaultdict(Counter)
    approvals = defaultdict(list)
    for pair in pairs:
        for case in pair["cases"]:
            cell = availability[pair["source"], pair["split"]]
            cell["workflows"] += 1
            for i, when in enumerate(hours):
                cell[str(when)] += case["category"] <= i
            if case["milestone"]:
                approvals[pair["source"], pair["split"]].append(
                    (utc(case["milestone"]["at"]) - utc(case["created"])).total_seconds() / 3600)
    return {
        "availability": {"/".join(k): {**v, "median_observed_hours_since_creation": median(approvals[k])
                                       if approvals[k] else None} for k, v in availability.items()},
        "scores": {k: {**v, "median_delay_hours": median(delays[k]) if delays[k] else None}
                   for k, v in scores.items()},
        "paired": comparisons,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    root = parser.parse_args().study
    blob = (root / "protocol.json").read_bytes()
    digest = sha256(blob).hexdigest()
    assert digest == (root / "protocol.sha256").read_text().strip()
    protocol = json.loads(blob)
    hours = protocol["checkpoint_hours"]
    pairs, excluded, history_digest = load_cases(root, protocol)
    priors = {}
    rows = []
    for source in protocol["projects"]:
        fit = Counter(case["category"] for pair in pairs if pair["split"] == "prior" and pair["source"] == source
                      for case in pair["cases"])
        if not fit:
            raise RuntimeError(f"No prior cases for {source}")
        mass = [fit[i] * (len(hours) + 1) + 1 for i in range(len(hours) + 1)]
        priors[source] = {"counts": dict(fit), "mass": mass}
        planner = Planner(hours, mass)
        cases = [pair for pair in pairs if pair["split"] == "test" and pair["source"] == source]
        if not cases:
            raise RuntimeError(f"No test cases for {source}")
        for pair, arm, cap in product(cases, protocol["arms"], protocol["evidence_caps"]):
            rows.append(execute(planner, pair, cap, arm))
    (root / "episodes.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    save(root / "pairs.json", pairs)
    data = {"protocol_sha256": digest, "timeline_sha256": history_digest, "priors": priors,
            "excluded": excluded, "episodes": len(rows), **summarize(pairs, rows, hours)}
    save(root / "results.json", data)
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
