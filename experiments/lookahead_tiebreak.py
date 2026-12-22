"""Factorial replay on completed approval studies, with a separate receipt audit."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import timedelta
from fractions import Fraction
from functools import cache
from itertools import combinations, product
import json
from pathlib import Path
from statistics import median
import sys

from experiments import expiring_approval_replay as gerrit
from experiments import request_cost_replay as forgejo
from experiments import score_prospective_request_cost as github
from experiments.audit_expiring_approvals import validity
from experiments.audit_prospective_request_cost import receipt
from experiments.audit_request_cost_replay import audited_receipt
from experiments.collect_expiring_approvals import digest, load
from experiments.fetch_observed_approvals import save, utc


STUDIES = {
    "Gerrit": "revision_expiry_followup_20261216",
    "Forgejo": "forgejo_request_cost_20261216",
    "GitHub": "prospective_equal_cost_20261216",
}
ARMS = tuple(product(("full", "short"), ("later", "earlier"), ("free", "one")))


@dataclass(frozen=True)
class Member:
    id: int
    frames: tuple
    observed_seconds: tuple
    proof_options: tuple


@dataclass(frozen=True)
class Portfolio:
    project: str
    number: int
    members: tuple
    cutoff_seconds: int
    status_requests: int = 0


def original(root):
    data = load(root / "results.json")
    assert load(root / "verification.json")["results_sha256"] == digest(root / "results.json")
    return data


def archive_studies(assets, label):
    root = assets / STUDIES[label]
    archive = original(root)
    protocol, registry, histories, hashes = forgejo.study_inputs(root)
    if label == "Forgejo":
        assert hashes == archive["inputs_sha256"]
    else:
        assert (hashes["protocol"], hashes["scopes"], hashes["histories"]) == (
            archive["protocol_sha256"], archive["scope_sha256"], archive["histories_sha256"])
    grouped = defaultdict(list)
    for scope in registry["scopes"]:
        if scope["split"] in {"fit", "test"}:
            grouped[scope["split"], scope["project"], scope["block"]].append(scope)
    hours = protocol["checkpoints_hours"]
    ticks = tuple(h * 3600 for h in hours)
    conditions = (("native", None), ("age24", 24)) if label == "Gerrit" else (("current", None), ("age24", 24))
    for condition, age in conditions:
        fit, test = [], []
        for (split, project, block), scopes in grouped.items():
            if any("error" in histories[project, scope["id"]] for scope in scopes):
                continue
            features, members = [], []
            for scope in scopes:
                history = histories[project, scope["id"]]
                if label == "Gerrit":
                    approval = protocol["approval_label"]
                    series = gerrit.timeline(scope, history["events"], hours, age, approval)
                    if split == "test":
                        origin = utc(scope["origin"])
                        check = [validity(history["events"], origin+timedelta(hours=h), condition, approval) for h in hours]
                        proofs = tuple((opened, patch or 0, tuple(votes.values())) for opened, patch, votes in check)
                else:
                    series = forgejo.frames(scope, history, hours, timedelta(hours=age) if age else None)
                    if split == "test":
                        check = [audited_receipt(scope, history, h, age) for h in hours]
                        proofs = tuple((opened, patch, tuple({event} for event in receipt_ids))
                                       for opened, patch, receipt_ids in check)
                if split == "test":
                    members.append(Member(scope["id"], series, ticks, proofs))
                else:
                    features.append((scope, series))
            if split == "test":
                test.append(Portfolio(project, block, tuple(members), ticks[-1]))
            else:
                fit.append(((project, block), features))
        for budget in (1, 2):
            if label == "Gerrit":
                legacy = {(e["project"], e["block"], e["arm"]): e for e in archive["episodes"]
                          if e["condition"] == condition and e["budget"] == budget
                          and e["arm"] in {gerrit.RULE, "one_step"}}
            else:
                fixed = next(r for r in archive["conditions"][condition]["comparisons"]
                             if r["fixed_spend"] and r["budget"] == budget)
                legacy = {(e["project"], e["block"], gerrit.RULE): e["policies"][gerrit.RULE] for e in fixed["cases"]}
            assert {(p.project, p.number) for p in test} == {key[:2] for key in legacy}
            yield condition, budget, ticks, gerrit.Forecast(fit), test, legacy


def shadow_studies(assets):
    root = assets / STUDIES["GitHub"]
    archive = original(root)
    protocol, registry, complete = github.inputs(root)
    assert archive["observation_sha256"] == complete["journal_sha256"]
    ticks = github.checkpoints(protocol)
    fit = github.read_rounds(root, "fit", complete, ticks)
    test = github.read_rounds(root, "test", complete, ticks)
    budget = protocol["verification_requests_per_portfolio"]
    start, cutoff = utc(registry["start"]), utc(registry["cutoff"])
    batches = {(r["offset"], b["project"], b["kind"], b.get("portfolio")): b for r in test for b in r["batches"]}

    def observation(batch, number):
        row = batch.get("snapshots", {}).get(str(number), {})
        return row, batch["requests"][-1]["received_at"] if row else None

    for condition in github.CONDITIONS:
        model = github.fit_model(github.reconstruct(fit, registry, "fit", ticks, condition))
        portfolios = []
        for (project, number), group, status_requests in github.reconstruct(test, registry, "test", ticks, condition):
            members = []
            for scope, frames, _ in group:
                observed_seconds, proofs = [], []
                for tick in ticks:
                    view, status_at = observation(batches.get((tick,project,"status",number),{}), scope["number"])
                    proof, seen = observation(batches.get((tick,project,"verification_archive",None),{}), scope["number"])
                    ids = receipt(view, proof, status_at, seen, start, cutoff, condition)
                    observed_seconds.append((utc(seen)-start).total_seconds() if ids else None)
                    proofs.append((view.get("open",False),int(view.get("head") or "0",16),tuple({i} for i in ids)))
                members.append(Member(scope["number"], frames, tuple(observed_seconds), tuple(proofs)))
            portfolios.append(Portfolio(project,number,tuple(members),protocol["observation_seconds"],status_requests))
        legacy = {(c["project"],c["portfolio"],arm): c["policies"][arm]
                  for c in archive["results"][condition]["fixed"]["cases"] for arm in (gerrit.RULE,"one_step")}
        assert {(p.project, p.number) for p in portfolios} == {key[:2] for key in legacy}
        yield condition, budget, ticks, model, portfolios, legacy


def pick(variant, tick, cutoff, remaining, candidates, attempted, probability):
    horizon, tie, at_once = variant
    current = [slot for slot in candidates if slot not in attempted]
    if tick == cutoff:
        return max(current, default=None, key=lambda slot: (probability(slot, (tick,)), -slot))
    times = range(tick, cutoff+1) if horizon == "full" else (tick, cutoff)
    actions = [(t, slot) for t in times for slot in candidates if t != tick or slot in current]
    plans = [()] + [(action,) for action in actions]
    if remaining == 2:
        plans.extend(pair for pair in combinations(actions, 2)
                     if at_once == "free" or pair[0][0] != tick or pair[1][0] != tick)
    direction = 1 if tie == "later" else -1

    def rank(schedule):
        targets = defaultdict(tuple)
        for t, slot in schedule:
            targets[slot] += (t,)
        value = sum(probability(slot, when) for slot, when in targets.items())
        return value, -len(schedule), tuple(direction*t for t,_ in schedule), tuple(-slot for _,slot in schedule)

    plan = max(plans, key=rank)
    return plan[0][1] if plan and plan[0][0] == tick else None


def run_policy(portfolio, ticks, model, budget, variant, *, reset_on_revision):
    members, cutoff = portfolio.members, len(ticks)-1
    taken, successes, failed = [], set(), {}
    for tick, _ in enumerate(ticks):
        if reset_on_revision:
            failed = {slot:old for slot,old in failed.items()
                      if members[slot].frames[tick].patch==members[slot].frames[old].patch}
        candidates = {slot:member.frames[tick] for slot,member in enumerate(members)
                      if slot not in successes and member.frames[tick].open}
        attempted = set()
        while len(taken) < budget:
            samples = {slot: model.matches(portfolio.project,tick,frame.hint,frame.recent,failed.get(slot))
                       for slot,frame in candidates.items()}

            @cache
            def probability(slot, times):
                rows = samples[slot]
                count = sum(any(row[t].proof for t in times) for row in rows)
                return Fraction(2*count+1, 2*(len(rows)+1))

            slot = pick(variant,tick,cutoff,budget-len(taken),candidates,attempted,probability)
            if slot is None and tick != cutoff:
                break
            forced = slot is None
            if forced:
                slot = next(i for i in range(len(members)) if i not in successes and i not in attempted)
            member = members[slot]
            frame = member.frames[tick]
            taken.append({"id":member.id,"slot":slot,"tick":tick,"patch":frame.patch,
                          "proof":list(frame.proof),"forced":forced})
            attempted.add(slot)
            if frame.proof:
                successes.add(slot)
                del candidates[slot]
            else:
                failed[slot] = tick
    return taken


def audited_outcome(portfolio, checks, budget, ticks):
    assert len(checks) == budget
    paid = portfolio.status_requests + budget
    cutoff = len(ticks)-1
    successful, tried = {}, set()
    last, fillers = -1, 0
    for row in checks:
        tick, slot = row["tick"], row["slot"]
        assert last <= tick <= cutoff and (slot,tick) not in tried and slot not in successful
        member = portfolio.members[slot]
        opened, patch, options = member.proof_options[tick]
        assert row["id"] == member.id and row["patch"] == patch
        assert len(row["proof"]) == len(options) and all(set(row["proof"]) & option for option in options)
        if row["forced"]:
            available = [i for i in range(len(portfolio.members)) if i not in successful and (i,tick) not in tried]
            assert tick == cutoff and slot == available[0]
            assert all(not portfolio.members[i].proof_options[tick][0] for i in available)
            fillers += 1
        else:
            assert opened
        if row["proof"]:
            successful[slot] = tick
        tried.add((slot,tick))
        last = tick

    eligible = 0
    wait = 0.0
    for slot, member in enumerate(portfolio.members):
        first = next((t for t,(_,_,proof) in enumerate(member.proof_options) if proof),None)
        if first is None:
            continue
        eligible += 1
        until = member.observed_seconds[successful[slot]] if slot in successful else portfolio.cutoff_seconds
        wait += until - member.observed_seconds[first]
    return {"coverage":len(successful),"eligible":eligible,"wait_seconds":round(wait,6),"requests":paid,
            "forced":fillers,"successful_checkpoints":[ticks[t] for t in successful.values()],"checks":checks}


def legacy_checks(label, ticks, archived):
    if label == "GitHub":
        return [(row["number"],row["offset"],row["proof"],row["filler"]) for row in archived["reads"]]
    return [(row["id"],row["hour"]*3600,row["receipt_events"],row.get("closed_fallback",False)) for row in archived["checks"]]


def summarize(cases):
    summary = {}
    for arm in cases[0]["policies"]:
        results = [case["policies"][arm] for case in cases]
        counts = {field:sum(row[field] for row in results) for field in ("coverage","eligible","requests","forced")}
        waits = sum(row["wait_seconds"] for row in results)
        offsets = sorted(t for row in results for t in row["successful_checkpoints"])
        summary[arm] = {**counts, "mean_wait_hours": round(waits/(3600*counts["eligible"]),5) if counts["eligible"] else None,
                        "median_successful_checkpoint_hours":median(offsets)/3600 if offsets else None,
                        "successful_checkpoints_seconds":dict(Counter(offsets))}
    return summary


def differences(cases, totals):
    contrasts = {}
    for at_once, tie in product(("free","one"),("later","earlier")):
        contrasts[f"lookahead_{tie}_{at_once}"] = (f"full_{tie}_{at_once}",f"short_{tie}_{at_once}")
    for at_once, horizon in product(("free","one"),("full","short")):
        contrasts[f"tie_{horizon}_{at_once}"] = (f"{horizon}_earlier_{at_once}",f"{horizon}_later_{at_once}")
    output = {}
    for name, (a,b) in contrasts.items():
        coverage = [c["policies"][a]["coverage"]-c["policies"][b]["coverage"] for c in cases]
        waits = [totals[arm]["mean_wait_hours"] for arm in (a,b)]
        output[name] = {"arms":[a,b],"coverage_difference":sum(coverage),"wins":sum(d>0 for d in coverage),
                        "ties":coverage.count(0),"losses":sum(d<0 for d in coverage),
                        "mean_wait_difference_hours":round(waits[0]-waits[1],5) if waits[0] is not None else None}
    return output


def run(output):
    assets = output.parent
    reports, audited, n_legacy = [], Counter(),Counter()
    for label in STUDIES:
        inputs = shadow_studies(assets) if label == "GitHub" else archive_studies(assets,label)
        for condition,budget,ticks,model,portfolios,legacy in inputs:
            cases = []
            for portfolio in portfolios:
                policies = {}
                for variant in ARMS:
                    checks = run_policy(portfolio,ticks,model,budget,variant,reset_on_revision=label=="GitHub")
                    result = audited_outcome(portfolio,checks,budget,ticks)
                    policy = "_".join(variant)
                    historic = {"full_later_free":gerrit.RULE,"short_later_one":"one_step"}.get(policy)
                    archived = legacy.get((portfolio.project,portfolio.number,historic))
                    if archived is not None:
                        original = legacy_checks(label,ticks,archived)
                        observed = [(r["id"],ticks[r["tick"]],r["proof"],r["forced"]) for r in checks
                                    if label!="Gerrit" or not r["forced"]]
                        assert observed==original,(label,condition,budget,portfolio.project,portfolio.number,policy)
                        n_legacy[label]+=1
                    policies[policy] = result
                    audited[label]+=len(checks)
                assert len({row["requests"] for row in policies.values()})==1
                cases.append({"project":portfolio.project,"portfolio":portfolio.number,"policies":policies})
            totals = summarize(cases)
            projects = {p:summarize([c for c in cases if c["project"]==p]) for p in dict.fromkeys(c["project"] for c in cases)}
            reports.append({"study":label,"condition":condition,"budget":budget,"portfolios":len(cases),
                            "totals":totals,"contrasts":differences(cases,totals),"projects":projects,"cases":cases})
    sources = {label:{file:digest(assets/name/file) for file in ("protocol.json","results.json","verification.json")}
               for label,name in STUDIES.items()}
    save(output/"results.json",{"protocol_sha256":digest(output/"protocol.json"),"sources":sources,"reports":reports})
    verification = {"passed":True,"results_sha256":digest(output/"results.json"),"equal_cost_cases":sum(r["portfolios"] for r in reports),
                    "verified_reads":audited,"original_trace_reproductions":n_legacy}
    save(output/"verification.json",verification)
    print(json.dumps(verification,indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
