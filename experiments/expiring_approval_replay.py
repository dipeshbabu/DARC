"""Replay verification policies on frozen Gerrit portfolios."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import timedelta
from fractions import Fraction
from functools import cache
from itertools import combinations
import json
from pathlib import Path
from random import Random
import sys

from experiments.collect_expiring_approvals import digest, load
from experiments.fetch_observed_approvals import save, utc


RULE = "forecast_schedule"
BASELINES = ("deadline", "event", "threshold_025", "threshold_050", "threshold_075",
             "reserve_025", "reserve_050", "reserve_075", "one_step")


@dataclass(frozen=True)
class Snapshot:
    open: bool
    patch: int
    recent: bool
    hint: bool
    proof: tuple[str, ...]


def timeline(scope, events, checkpoints, max_age, approval_label=None):
    """Reconstruct evidence available at each checkpoint for each patch set."""
    origin = utc(scope["origin"])
    entries = iter(events)
    next_event = next(entries, None)
    votes = {}
    patch, patch_at, opened = 0, None, False
    snapshots = []
    required = ("Code-Review",) if approval_label == "Code-Review" else ("Verified", "Workflow")
    for hour in checkpoints:
        at = origin + timedelta(hours=hour)
        while next_event and utc(next_event["at"]) <= at:
            event = next_event
            kind = event["kind"]
            if kind == "patch":
                if patch == 0:
                    opened = True
                patch, patch_at = event["patch"], utc(event["at"])
                votes.clear()
            elif kind in {"close", "reopen"}:
                opened = kind == "reopen"
            elif event["patch"] == patch:
                if kind == "clear":
                    votes = {key: row for key, row in votes.items() if key[0] != event["label"]}
                else:
                    votes[event["label"], event["actor"]] = event
            next_event = next(entries, None)
        positive = defaultdict(list)
        for (label, _), event in votes.items():
            if event["value"] >= (2 if label == "Code-Review" else 1):
                positive[label].append(event)
        hint = opened and bool(positive["Verified"])
        proof = []
        if opened:
            for label in required:
                valid = [vote for vote in positive[label] if max_age is None
                         or at - utc(vote["at"]) < timedelta(hours=max_age)]
                if valid:
                    proof.append(max(valid, key=lambda vote: utc(vote["at"]))["event"])
        snapshots.append(Snapshot(opened, patch, bool(patch_at and at-patch_at <= timedelta(hours=12)),
                                  hint, tuple(proof) if len(proof) == len(required) else ()))
    return tuple(snapshots)


class Forecast:
    def __init__(self, training, *, pool_features=False):
        self.training = tuple((scope["project"], frames) for _, members in training for scope, frames in members)
        self.pool_features = pool_features

    @cache
    def matches(self, project, tick, hint, recent, failure):
        candidates = [(domain, frames) for domain, frames in self.training if frames[tick].open]
        criteria = (lambda row: row[0] == project, lambda row: row[1][tick].hint == hint,
                    lambda row: row[1][tick].recent == recent,
                    lambda row: failure is None or not row[1][failure].proof)
        levels = ((0, 1, 2, 3), (0, 1, 3), (0, 3))
        if self.pool_features:
            levels += ((1, 2, 3), (1, 3))
        for active in (*levels, (3,), ()):
            rows = [row[1] for row in candidates if all(criteria[index](row) for index in active)]
            if len(rows) >= 8 or not active:
                return tuple(rows)
        raise AssertionError("forecast backoff did not terminate")


def choose(arm, tick, remaining, cutoff, candidates, attempted, probabilities):
    current = [slot for slot in candidates if slot not in attempted]

    def ranked(slots):
        return max(slots, default=None, key=lambda slot: (probabilities(slot, (tick,)), -slot))

    if tick == cutoff:
        return ranked(current)
    if arm == "deadline":
        return None
    if arm == "event":
        return ranked([slot for slot in current if candidates[slot].hint])
    if arm.startswith(("threshold_", "reserve_")):
        if arm.startswith("reserve_") and remaining == 1:
            return None
        threshold = Fraction(int(arm.split("_")[-1]), 100)
        return ranked([slot for slot in current if probabilities(slot, (tick,)) >= threshold])
    times = range(tick, cutoff + 1) if arm == RULE else (tick, cutoff)
    actions = [(future, slot) for future in times for slot in candidates if future != tick or slot in current]
    schedules = [()] + [(action,) for action in actions]
    if remaining == 2:
        schedules.extend(pair for pair in combinations(actions, 2)
                         if arm != "one_step" or pair[0][0] != tick or pair[1][0] != tick)

    def rank(plan):
        slots = defaultdict(tuple)
        for time, slot in plan:
            slots[slot] += (time,)
        value = sum((probabilities(slot, when) for slot, when in slots.items()), Fraction())
        return value, -len(plan), tuple(time for time, _ in plan), tuple(-slot for _, slot in plan)

    plan = max(schedules, key=rank)
    return plan[0][1] if plan and plan[0][0] == tick else None


def replay(members, checkpoints, predictor, arm, budget, *, fixed_spend=False):
    spent, successes, failed = [], set(), {}
    cutoff = len(checkpoints)-1
    for tick, hour in enumerate(checkpoints):
        candidates = {slot: frames[tick] for slot, (_, frames) in enumerate(members)
                      if slot not in successes and frames[tick].open}
        attempted = set()
        while len(spent) < budget:
            samples = {slot: predictor.matches(members[slot][0]["project"], tick, frame.hint, frame.recent, failed.get(slot))
                       for slot, frame in candidates.items()}

            @cache
            def probability(slot, times):
                rows = samples[slot]
                successes_at_times = sum(any(row[t].proof for t in times) for row in rows)
                return Fraction(2*successes_at_times+1, 2*(len(rows)+1))

            selected = choose(arm, tick, budget-len(spent), cutoff, candidates, attempted, probability)
            if selected is None and fixed_spend and tick == cutoff:
                selected = next((slot for slot in range(len(members))
                                 if slot not in successes and slot not in attempted), None)
            if selected is None:
                break
            frame = members[selected][1][tick]
            scope = members[selected][0]
            check = {"id": scope["id"], "hour": hour, "patch": frame.patch,
                     "verified": bool(frame.proof), "receipt_events": list(frame.proof)}
            if not frame.open:
                assert fixed_spend and tick == cutoff and not frame.proof
                check["closed_fallback"] = True
            spent.append(check)
            attempted.add(selected)
            if frame.proof:
                successes.add(selected)
                del candidates[selected]
            else:
                failed[selected] = tick
    if fixed_spend:
        assert len(spent) == budget
    return {"verified": len(successes), "reads": len(spent), "checks": spent}


def paired_interval(differences, replicates, seed):
    random = Random(seed)
    values = []
    n = sum(map(len, differences.values()))
    if not n:
        return None
    for _ in range(replicates):
        boot_total = sum(sum(random.choices(group, k=len(group))) for group in differences.values())
        values.append(boot_total / n)
    values.sort()
    return [values[int(0.025*replicates)], values[min(replicates-1,int(0.975*replicates))]]


def run(root):
    protocol = load(root/"protocol.json")
    registry = load(root/"scopes.json")
    assert digest(root/"protocol.json") == registry["protocol_sha256"] == (root/"protocol.sha256").read_text().strip()
    assert digest(root/"scopes.json") == (root/"scopes.sha256").read_text().strip()
    histories = {}
    for line in (root/"histories.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key = row["project"], row["id"]
        assert key not in histories
        histories[key] = row
    assert set(histories) == {(s["project"],s["id"]) for s in registry["scopes"]}
    grouped = defaultdict(list)
    for scope in registry["scopes"]:
        grouped[scope["split"],scope["project"],scope["block"]].append(scope)
    excluded = []
    for key, members in grouped.items():
        if any("error" in histories[s["project"],s["id"]] for s in members):
            excluded.append(key)
    checkpoints = protocol["checkpoints_hours"]

    def cohort(split, max_age):
        return [(key, [(s,timeline(s,histories[s["project"],s["id"]]["events"],checkpoints,max_age,
                                  protocol.get("approval_label"))) for s in members])
                for key,members in grouped.items() if key[0]==split and key not in excluded]

    variants = (("native", None),("age24",24))
    selection, validation, models = {}, {}, {}
    for name, max_age in variants:
        prediction = models[name] = Forecast(cohort("fit",max_age))
        candidates = cohort("validation", max_age)
        for budget in protocol["budgets"]:
            scores = {}
            for arm in BASELINES:
                traces = [replay(members,checkpoints,prediction,arm,budget) for _,members in candidates]
                scores[arm] = {field:sum(r[field] for r in traces) for field in ("verified","reads")}
            key = f"{name}/{budget}"
            validation[key] = scores
            selection[key] = max(BASELINES,key=lambda arm:(scores[arm]["verified"],-scores[arm]["reads"]))
    save(root/"baseline_selection.json", {"protocol_sha256":registry["protocol_sha256"],
                                          "selected":selection,"validation":validation})
    print("Selected baselines from validation:", selection, flush=True)
    episodes, final, paired, availability = [], defaultdict(Counter), {}, {}
    for name, max_age in variants:
        cases = cohort("test",max_age)
        for project in protocol["projects"]:
            blocks = [members for key,members in cases if key[1]==project]
            frames = [frames for members in blocks for _,frames in members]
            availability[f"{name}/{project}"] = {
                "portfolios":len(blocks),"changes":len(frames),
                "revision_changes":sum(1 for seq in frames if len({f.patch for f in seq})>1),
                "ever_valid":sum(any(f.proof for f in seq) for seq in frames),
                "eligibility_losses":sum(bool(a.proof) and not b.proof for seq in frames for a,b in zip(seq,seq[1:])),
            }
        for budget in protocol["budgets"]:
            key = f"{name}/{budget}"
            baseline = selection[key]
            differences = defaultdict(list)
            for (_, project, block), members in cases:
                outputs = {}
                bound = min(budget,sum(any(frame.proof for frame in frames) for _,frames in members))
                for arm in (RULE, *BASELINES):
                    result = replay(members,checkpoints,models[name],arm,budget)
                    assert result["verified"] <= bound
                    outputs[arm] = result["verified"]
                    row = {"project":project,"block":block,"condition":name,"budget":budget,"arm":arm,"bound":bound,**result}
                    episodes.append(row)
                    final[f"{key}/{project}/{arm}"].update(verified=row["verified"],reads=row["reads"],bound=bound,portfolios=1)
                differences[project].append(outputs[RULE]-outputs[baseline])
            values = [d for group in differences.values() for d in group]
            paired[key] = {"baseline":baseline,"difference":sum(values),"wins":sum(d>0 for d in values),
                           "ties":sum(d==0 for d in values),"losses":sum(d<0 for d in values),
                           "interval_per_portfolio":paired_interval(differences,4000,316)}
    save(root/"results.json", {"protocol_sha256":registry["protocol_sha256"],"scope_sha256":digest(root/"scopes.json"),
          "histories_sha256":digest(root/"histories.jsonl"),"baseline_selection_sha256":digest(root/"baseline_selection.json"),
          "excluded":excluded,"selected":selection,"availability":availability,
          "counts":final,"paired":paired,"episodes":episodes})
    print("Held-out results:", paired, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
