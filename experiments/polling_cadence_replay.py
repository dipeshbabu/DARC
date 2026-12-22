"""Replay completed review histories with polling and reads in one budget."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import timedelta
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

from experiments import expiring_approval_replay as gerrit
from experiments import lookahead_tiebreak as audited
from experiments import request_cost_replay as forgejo
from experiments import score_prospective_request_cost as github
from experiments.approval_event_times import boundaries, forgejo_state, gerrit_state
from experiments.audit_expiring_approvals import validity
from experiments.audit_prospective_request_cost import receipt
from experiments.audit_request_cost_replay import audited_receipt
from experiments.collect_expiring_approvals import digest
from experiments.fetch_observed_approvals import utc
from experiments.independent_approval_replay import probability_estimator


TOTAL = 6
CADENCES = {
    "even_3": tuple(Fraction(i,2) for i in range(3)),
    "even_4": tuple(Fraction(i,3) for i in range(4)),
    "even_5": tuple(Fraction(i,4) for i in range(5)),
    "early_4": (Fraction(0),Fraction(1,6),Fraction(1,3),Fraction(1)),
}
ARMS = ("full","short","ci","reserve","deadline")


@dataclass(frozen=True)
class Case:
    portfolio: audited.Portfolio
    reference_onsets: tuple


def event_archive(assets, label):
    root = assets/audited.STUDIES[label]
    history = audited.original(root)
    protocol,registry,records,hashes = forgejo.study_inputs(root)
    if label=="Gerrit":
        assert [hashes[name] for name in ("protocol","scopes","histories")]==[
            history[k] for k in ("protocol_sha256","scope_sha256","histories_sha256")]
    else:
        assert hashes==history["inputs_sha256"]
    grouped = defaultdict(list)
    for scope in registry["scopes"]:
        if scope["split"] in {"fit","test"}:
            grouped[scope["split"],scope["project"],scope["block"]].append(scope)
    groups = {key:scopes for key,scopes in grouped.items()
              if all("error" not in records[key[1],s["id"]] for s in scopes)}
    n = sum(split=="test" for split,_,_ in groups)
    assert n==(history["test_portfolios"] if label=="Forgejo" else len(
        {(r["project"],r["block"]) for r in history["episodes"]}))
    return protocol,groups,records


def event_condition(protocol, groups, records, label, condition, ticks, onsets):
    hours = tuple(t/3600 for t in ticks)
    limited = condition=="age24"
    states = gerrit_state if label=="Gerrit" else forgejo_state
    training,cases = [],[]
    for (split,project,number),scopes in groups.items():
        members,origins = [],[]
        for scope in scopes:
            history = records[project,scope["id"]]
            start = utc(scope["origin"])
            if label=="Gerrit":
                approval = protocol["approval_label"]
                frames = gerrit.timeline(scope,history["events"],hours,24 if limited else None,approval)
            else:
                frames = forgejo.frames(scope,history,hours,timedelta(hours=24) if limited else None)
            if split=="fit":
                training.append((project,frames))
                continue
            proof = []
            for hour,frame in zip(hours,frames,strict=True):
                seen = start+timedelta(hours=hour)
                assert states(history,seen,limited)==(frame.open,frame.patch,frame.hint,bool(frame.proof))
                if label=="Gerrit":
                    _,_,allowed = validity(history["events"],seen,condition,approval)
                    proof.append((frame.open,frame.patch,tuple(allowed.values())))
                else:
                    _,_,ids = audited_receipt(scope,history,hour,24 if limited else None)
                    proof.append((frame.open,frame.patch,tuple({i} for i in ids)))
            ident = project,scope["id"]
            if ident not in onsets:
                clock = boundaries(label,history,start,start+timedelta(seconds=ticks[-1]),limited)
                onsets[ident] = next(((t-start).total_seconds() for t in clock if states(history,t,limited)[3]),None)
            members.append(audited.Member(scope["id"],frames,ticks,tuple(proof)))
            origins.append(onsets[ident])
        if split=="test":
            cases.append(Case(audited.Portfolio(project,number,tuple(members),ticks[-1],len(ticks)),tuple(origins)))
    return tuple(training),cases


def shadow_inputs(assets):
    root = assets/audited.STUDIES["GitHub"]
    old = audited.original(root)
    protocol,registry,complete = github.inputs(root)
    assert old["ci_delay_ticks"]==0 and old["observation_sha256"]==complete["journal_sha256"]
    ticks = github.checkpoints(protocol)
    fit,test = (github.read_rounds(root,split,complete,ticks) for split in ("fit","test"))
    return protocol,registry,ticks,fit,test


def shadow_reference(registry, ticks, test, condition):
    start = utc(registry["start"])
    ref = {}
    for _,group,_ in github.reconstruct(test,registry,"test",ticks,condition):
        for scope,frames,context in group:
            ref[scope["project"],scope["number"]] = next((
                (utc(row["verification_at"])-start).total_seconds() for frame,row in zip(frames,context,strict=True) if frame.proof
            ),None)
    return ref


def shadow_condition(protocol, registry, fit, test, ticks, condition, reference):
    selected = lambda rounds:[r for r in rounds if r["offset"] in ticks]
    fit_rows = github.reconstruct(selected(fit),registry,"fit",ticks,condition)
    training = github.fit_model(fit_rows).training
    start,cutoff = utc(registry["start"]),utc(registry["cutoff"])
    cases = []
    for (project,number),group,status_charges in github.reconstruct(selected(test),registry,"test",ticks,condition):
        assert status_charges==len(ticks),"The archived test portfolio has a poll with non-unit cost"
        members,origins = [],[]
        for scope,frames,contexts in group:
            proof,observed = [],[]
            for frame,ctx in zip(frames,contexts,strict=True):
                state = {"open":ctx["open"],"head":ctx["head"]}
                seen = ctx["verification_at"]
                ids = receipt(state,ctx["truth"],ctx["status_at"],seen,start,cutoff,condition)
                assert tuple(ids)==frame.proof
                proof.append((frame.open,frame.patch,tuple({i} for i in ids)))
                observed.append((utc(seen)-start).total_seconds() if ids else None)
            members.append(audited.Member(scope["number"],frames,tuple(observed),tuple(proof)))
            origins.append(reference[project,scope["number"]])
        p = audited.Portfolio(project,number,tuple(members),protocol["observation_seconds"],status_charges)
        cases.append(Case(p,tuple(origins)))
    return training,cases


def first_read(arm, tick, cutoff, remaining, candidates, attempted, probability):
    current = [slot for slot in candidates if slot not in attempted]

    def highest(slots):
        return max(slots,default=None,key=lambda slot:(probability(slot,(tick,)),-slot))

    if tick==cutoff:
        return highest(current)
    if arm=="deadline":
        return None
    if arm=="ci":
        return highest(s for s in current if candidates[s].hint)
    if arm=="reserve":
        return highest(s for s in current if probability(s,(tick,))>=Fraction(1,2)) if remaining>1 else None
    times = range(tick,cutoff+1) if arm=="full" else (tick,cutoff)
    actions = [(t,s) for t in times for s in candidates if t>tick or s in current]

    def rank(plan):
        grouped = defaultdict(tuple)
        for when,slot in plan:
            grouped[slot]+=(when,)
        expected = sum(probability(slot,moments) for slot,moments in grouped.items())
        return expected,-len(plan),tuple(-when for when,_ in plan),tuple(-slot for _,slot in plan)

    schedules = (plan for size in range(remaining+1) for plan in combinations(actions,size))
    best = max(schedules,key=rank)
    return best[0][1] if best and best[0][0]==tick else None


def run_policy(case, ticks, training, arm, shadow):
    p = case.portfolio
    members = p.members
    budget = TOTAL-p.status_requests
    cutoff = len(ticks)-1
    paid,completed,failed = [],set(),{}
    for i,_ in enumerate(ticks):
        if shadow:
            failed = {s:q for s,q in failed.items() if members[s].frames[i].patch==members[s].frames[q].patch}
        candidates = {s:m.frames[i] for s,m in enumerate(members) if m.frames[i].open and s not in completed}
        attempted = set()
        while len(paid)<budget:
            probability = probability_estimator(training,p.project,i,candidates,failed,shadow)
            slot = first_read(arm,i,cutoff,budget-len(paid),candidates,attempted,probability)
            if slot is None and i!=cutoff:
                break
            forced = slot is None
            if forced:
                slot = next(s for s in range(len(members)) if s not in completed and s not in attempted)
            frame = members[slot].frames[i]
            paid.append({"id":members[slot].id,"slot":slot,"tick":i,"patch":frame.patch,
                         "proof":list(frame.proof),"forced":forced})
            attempted.add(slot)
            if frame.proof:
                completed.add(slot)
                del candidates[slot]
            else:
                failed[slot]=i
    audit = audited.audited_outcome(p,paid,budget,ticks)
    assert audit["requests"]==TOTAL
    success = {r["slot"]:r["tick"] for r in paid if r["proof"]}
    wait = 0.0
    for slot,onset in enumerate(case.reference_onsets):
        if onset is None:
            assert slot not in success
            continue
        when = members[slot].observed_seconds[success[slot]] if slot in success else p.cutoff_seconds
        assert onset<=when
        wait += when-onset
    return {"verified":audit["coverage"],"total_requests":audit["requests"],"polls":p.status_requests,
            "verification_reads":len(paid),"forced_reads":audit["forced"],"sampled_eligible":audit["eligible"],
            "wait_seconds":round(wait,6),"checks":paid}


def policy_order(rows):
    valued = {arm:(sum(r["policies"][arm]["verified"] for r in rows),
                   -sum(round(r["policies"][arm]["wait_seconds"]*1_000_000) for r in rows)) for arm in ARMS}
    order = [[arm for arm in ARMS if valued[arm]==v] for v in sorted(set(valued.values()),reverse=True)]
    return order


def summarize(rows):
    denom = sum(r["reference_eligible"] for r in rows)
    totals = {}
    for arm in ARMS:
        selected = [r["policies"][arm] for r in rows]
        counts = {key:sum(r[key] for r in selected) for key in ("verified","total_requests","polls","verification_reads","forced_reads")}
        wait = sum(r["wait_seconds"] for r in selected)
        totals[arm] = {**counts,"mean_wait_hours":round(wait/(3600*denom),5) if denom else None}
    return {"reference_eligible":denom,"sampled_eligible":sum(r["sampled_eligible"] for r in rows),
            "sampled_coverage_ceiling":sum(r["sampled_ceiling"] for r in rows),
            "reference_coverage_ceiling":sum(r["reference_ceiling"] for r in rows),"totals":totals,"ranking":policy_order(rows)}


def score_cadence(cases,ticks,training,label,name):
    rows = []
    for case in cases:
        p = case.portfolio
        policies = {arm:run_policy(case,ticks,training,arm,label=="GitHub") for arm in ARMS}
        assert len({s["sampled_eligible"] for s in policies.values()})==1
        eligible = sum(t is not None for t in case.reference_onsets)
        sampled = policies["full"]["sampled_eligible"]
        assert sampled<=eligible
        budget = TOTAL-p.status_requests
        rows.append({"project":p.project,"portfolio":p.number,"reference_eligible":eligible,"sampled_eligible":sampled,
                     "sampled_ceiling":min(budget,sampled),"reference_ceiling":min(budget,eligible),"policies":policies})
    projects = {p:summarize([r for r in rows if r["project"]==p]) for p in dict.fromkeys(r["project"] for r in rows)}
    return {"cadence":name,"checkpoints_seconds":ticks,"portfolios":len(rows),**summarize(rows),"projects":projects,"cases":rows}


def compare(rows):
    by = {r["cadence"]:r for r in rows}
    comparisons = []
    for a,b in (("even_3","even_4"),("even_4","even_5"),("even_3","even_5"),("even_4","early_4")):
        x,y = by[a],by[b]
        pos = lambda r:{arm:i for i,group in enumerate(r["ranking"]) for arm in group}
        first,second = pos(x),pos(y)
        reversed_pairs = [(u,v) for u,v in combinations(ARMS,2) if (first[u]-first[v])*(second[u]-second[v])<0]
        order_changed = [(u,v) for u,v in combinations(ARMS,2) if (first[u]==first[v])!=(second[u]==second[v])]
        comparisons.append({"from":a,"to":b,"strict_reversals":reversed_pairs,"ties_changed":order_changed})
    return comparisons


def scan(assets):
    for label in audited.STUDIES:
        if label=="GitHub":
            protocol,registry,dense,fit,test = shadow_inputs(assets)
            for condition in github.CONDITIONS:
                reference = shadow_reference(registry,dense,test,condition)
                rows = []
                for name,fractions in CADENCES.items():
                    ticks = tuple(min(dense,key=lambda tick:(abs(tick-f*dense[-1]),tick)) for f in fractions)
                    model,cases = shadow_condition(protocol,registry,fit,test,ticks,condition,reference)
                    rows.append(score_cadence(cases,ticks,model,label,name))
                yield {"study":label,"rule":condition,"cadences":rows,"contrasts":compare(rows)}
        else:
            protocol,groups,history = event_archive(assets,label)
            end = protocol["checkpoints_hours"][-1]*3600
            conditions = ("native","age24") if label=="Gerrit" else ("current","age24")
            for condition in conditions:
                rows,onsets = [],{}
                for name,fractions in CADENCES.items():
                    ticks = tuple(int(f*end) for f in fractions)
                    model,cases = event_condition(protocol,groups,history,label,condition,ticks,onsets)
                    rows.append(score_cadence(cases,ticks,model,label,name))
                yield {"study":label,"rule":condition,"cadences":rows,"contrasts":compare(rows)}


def generate(output):
    assets = output.parent
    result = {"protocol_sha256":digest(output/"protocol.json"),
              "sources":{label:{name:digest(assets/path/name) for name in ("protocol.json","results.json","verification.json")}
                         for label,path in audited.STUDIES.items()},"studies":list(scan(assets))}
    rows = [r for s in result["studies"] for r in s["cadences"]]
    checks = [policy for row in rows for c in row["cases"] for policy in c["policies"].values()]
    body = (json.dumps(result,indent=2,allow_nan=False)+"\n").encode("utf-8")
    verification = {"passed":True,"results_sha256":sha256(body).hexdigest(),"policy_replays":len(checks),
                    "matched_charges":sum(r["total_requests"] for r in checks),
                    "audited_verification_reads":sum(r["verification_reads"] for r in checks)}
    return result,body,(json.dumps(verification,indent=2)+"\n").encode("utf-8")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    cli.add_argument("--check",action="store_true",help="Recompute and compare the saved outputs")
    args = cli.parse_args()
    result,body,verification = generate(args.output)
    for name,data in (("results.json",body),("verification.json",verification)):
        path = args.output/name
        if args.check:
            assert path.read_bytes()==data,name
        else:
            path.write_bytes(data)
    for row in result["studies"]:
        print(row["study"],row["rule"],"ranking",[(r["cadence"],r["ranking"]) for r in row["cadences"]])
    print(verification.decode(),end="")
