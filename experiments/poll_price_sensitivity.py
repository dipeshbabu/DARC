"""Hold total request cost fixed while changing the price of a status poll."""

import argparse
from dataclasses import replace
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

from experiments import lookahead_tiebreak as audit_replay
from experiments import polling_cadence_replay as cadence
from experiments.collect_expiring_approvals import digest, load
from experiments.independent_approval_replay import probability_estimator


PRICES = ("batched", "per_target")


def best_schedule(arm, now, cutoff, budget, candidates, attempted, probability):
    """Combine each target's possible read times at each exact read count."""
    if arm not in {"full", "short"} or now == cutoff:
        return cadence.first_read(arm,now,cutoff,budget,candidates,attempted,probability)
    times = tuple(range(now,cutoff+1)) if arm=="full" else (now,cutoff)
    states = {0:(0,())}

    def tie(plan):
        return tuple(-t for t,_ in plan),tuple(-slot for _,slot in plan)

    for slot in candidates:
        available = tuple(t for t in times if t>now or slot not in attempted)
        options = [(0,0,())]
        for size in range(1,min(budget,len(available))+1):
            options.extend((size,probability(slot,when),tuple((t,slot) for t in when))
                           for when in combinations(available,size))
        combined = {}
        for used,(value,plan) in states.items():
            for extra,gain,addition in options:
                total = used+extra
                if total>budget:
                    continue
                merged = tuple(sorted((*plan,*addition)))
                result = value+gain,merged
                prior = combined.get(total)
                if prior is None or result[0]>prior[0] or (result[0]==prior[0] and tie(merged)>tie(prior[1])):
                    combined[total] = result
        states = combined
    _,(_,winner) = max(states.items(),key=lambda row:(row[1][0],-row[0],tie(row[1][1])))
    return winner[0][1] if winner and winner[0][0]==now else None


def price_round(p, price):
    return p.status_requests*(len(p.members) if price=="per_target" else 1)


def run_policy(case,ticks,training,arm,shadow,total,price):
    p = case.portfolio
    members = p.members
    status = price_round(p,price)
    allocation = total-status
    assert allocation>=1
    checks,verified,failed = [],set(),{}
    cutoff = len(ticks)-1
    for tick in range(len(ticks)):
        if shadow:
            failed = {s:t for s,t in failed.items() if members[s].frames[tick].patch==members[s].frames[t].patch}
        available = {s:m.frames[tick] for s,m in enumerate(members) if m.frames[tick].open and s not in verified}
        attempted = set()
        while len(checks)<allocation:
            probability = probability_estimator(training,p.project,tick,available,failed,shadow)
            slot = best_schedule(arm,tick,cutoff,allocation-len(checks),available,attempted,probability)
            forced = slot is None
            if forced:
                if tick!=cutoff:
                    break
                slot = next((s for s in range(len(members)) if s not in attempted and s not in verified),None)
                if slot is None:
                    break
            m = members[slot]
            f = m.frames[tick]
            checks.append({"id":m.id,"slot":slot,"tick":tick,"patch":f.patch,"proof":list(f.proof),"forced":forced})
            attempted.add(slot)
            if f.proof:
                verified.add(slot)
                del available[slot]
            else:
                failed[slot] = tick
    audit = audit_replay.audited_outcome(replace(p,status_requests=status),checks,len(checks),ticks)
    repeats = allocation-len(checks)
    if repeats:
        assert verified|{q["slot"] for q in checks if q["tick"]==cutoff}==set(range(len(members)))
    arrivals = {r["slot"]:r["tick"] for r in checks if r["proof"]}
    wait = 0.0
    for slot,onset in enumerate(case.reference_onsets):
        if onset is None:
            assert slot not in arrivals
            continue
        seen = members[slot].observed_seconds[arrivals[slot]] if slot in arrivals else p.cutoff_seconds
        assert onset<=seen
        wait+=seen-onset
    assert audit["requests"]+repeats==total
    return {"verified":audit["coverage"],"total_requests":total,"poll_requests":status,
            "verification_attempts":len(checks)-audit["forced"],"forced_reads":audit["forced"],
            "redundant_rechecks":repeats,"before_padding":audit["requests"]-audit["forced"],
            "sampled_eligible":audit["eligible"],"wait_seconds":round(wait,6),"checks":checks}


def prepared(assets):
    for label in audit_replay.STUDIES:
        if label=="GitHub":
            p,registry,dense,fit,test = cadence.shadow_inputs(assets)
            for condition in cadence.github.CONDITIONS:
                ref = cadence.shadow_reference(registry,dense,test,condition)
                modes = []
                for name,positions in cadence.CADENCES.items():
                    ticks = tuple(min(dense,key=lambda t:(abs(t-pos*dense[-1]),t)) for pos in positions)
                    model,cases = cadence.shadow_condition(p,registry,fit,test,ticks,condition,ref)
                    modes.append((name,ticks,model,cases))
                yield label,condition,modes
        else:
            p,groups,raw = cadence.event_archive(assets,label)
            end = p["checkpoints_hours"][-1]*3600
            for condition in (("native","age24") if label=="Gerrit" else ("current","age24")):
                modes,onsets = [],{}
                for name,positions in cadence.CADENCES.items():
                    ticks = tuple(int(pos*end) for pos in positions)
                    model,cases = cadence.event_condition(p,groups,raw,label,condition,ticks,onsets)
                    modes.append((name,ticks,model,cases))
                yield label,condition,modes


def validate_legacy(saved,ticks,training,cases,shadow):
    expected = {(row["project"],row["portfolio"]):row["policies"] for row in saved["cases"]}
    for case in cases:
        p = case.portfolio
        for arm in cadence.ARMS:
            old = expected[p.project,p.number][arm]
            result = run_policy(case,ticks,training,arm,shadow,6,"batched")
            for key in ("checks","verified","wait_seconds","forced_reads","total_requests","sampled_eligible"):
                assert old[key]==result[key],(p.project,p.number,arm,key)
            assert result["redundant_rechecks"]==0


def summarize(cost,price,ticks,training,cases,shadow):
    rows = []
    for case in cases:
        p = case.portfolio
        policies = {arm:run_policy(case,ticks,training,arm,shadow,cost,price) for arm in cadence.ARMS}
        for result in policies.values():
            assert sum(result[k] for k in ("poll_requests","verification_attempts","forced_reads","redundant_rechecks"))==cost
            assert result["poll_requests"]+result["verification_attempts"]==result["before_padding"]
        reference_eligible = sum(t is not None for t in case.reference_onsets)
        rows.append({"project":p.project,"portfolio":p.number,"reference_eligible":reference_eligible,"policies":policies})
    denom = sum(r["reference_eligible"] for r in rows)
    totals = {}
    for arm in cadence.ARMS:
        results = [r["policies"][arm] for r in rows]
        counts = {field:sum(r[field] for r in results) for field in ("verified","total_requests","poll_requests",
                          "verification_attempts","forced_reads","redundant_rechecks","before_padding","sampled_eligible")}
        wait = sum(r["wait_seconds"] for r in results)
        totals[arm] = {**counts,"mean_wait_hours":round(wait/(3600*denom),5) if denom else None}
    return {"price":price,"budget_per_portfolio":cost,"polls":len(ticks),"reference_eligible":denom,
            "totals":totals,"ranking":cadence.policy_order(rows),"cases":rows}


def direction(order,a,b):
    rank = {arm:i for i,group in enumerate(order) for arm in group}
    return (rank[a]<rank[b])-(rank[a]>rank[b])


def reversals(original,modes):
    cases = {row["cadence"]:row["ranking"] for row in original["cadences"]}
    checks = []
    for old in original["contrasts"]:
        start,end = old["from"],old["to"]
        if start not in modes or end not in modes:
            continue
        for a,b in old["strict_reversals"]:
            old_direction = [direction(cases[name],a,b) for name in (start,end)]
            assert old_direction[0]==-old_direction[1]!=0
            measured = [direction(modes[name]["ranking"],a,b) for name in (start,end)]
            checks.append({"from":start,"to":end,"policies":[a,b],"original_direction":old_direction,
                           "new_direction":measured,"survives":old_direction==measured})
    return checks


def generate(output):
    assets = output.parent
    prior_root = assets/"polling_cadence_20261220"
    prior = audit_replay.original(prior_root)
    keyed = {(s["study"],s["rule"]):s for s in prior["studies"]}
    studies = []
    verified_traces = 0
    for label,condition,modes in prepared(assets):
        original = keyed[label,condition]
        counts = {len(c.portfolio.members) for _,_,_,cases in modes for c in cases}
        assert len(counts)==1
        n = next(iter(counts))
        shadow = label=="GitHub"
        old = {r["cadence"]:r for r in original["cadences"]}
        for name,ticks,training,cases in modes:
            validate_legacy(old[name],ticks,training,cases,shadow)
            verified_traces += len(cases)*len(cadence.ARMS)
        runs = []
        for comparison,budget,names in (("all_cadences",5*n+1,set(cadence.CADENCES)),
                                         ("four_poll_placement",4*n+2,{"even_4","early_4"})):
            groups = {}
            for price in PRICES:
                summaries = {name:summarize(budget,price,ticks,training,cases,shadow)
                             for name,ticks,training,cases in modes if name in names}
                groups[price] = {"cadences":summaries,"original_reversals":reversals(original,summaries)}
            runs.append({"comparison":comparison,"budget":budget,"prices":groups})
        studies.append({"study":label,"rule":condition,"scope_size":n,"portfolios":len(modes[0][-1]),
                        "six_request_per_target_infeasible":[name for name,t,_,_ in modes if n*len(t)>=6],"runs":runs})
    policies = [policy for study in studies for run in study["runs"] for price in run["prices"].values()
                for mode in price["cadences"].values() for case in mode["cases"] for policy in case["policies"].values()]
    result = {"protocol_sha256":digest(output/"protocol.json"),"original_results_sha256":digest(prior_root/"results.json"),
              "studies":studies}
    body = (json.dumps(result,indent=2,allow_nan=False)+"\n").encode("utf-8")
    audit = {"passed":True,"results_sha256":sha256(body).hexdigest(),"six_request_traces_reproduced":verified_traces,
             "price_sensitivity_replays":len(policies),"audited_status_requests":sum(r["poll_requests"] for r in policies),
             "audited_distinct_verification_reads":sum(len(r["checks"]) for r in policies),
             "redundant_rechecks_charged":sum(r["redundant_rechecks"] for r in policies)}
    return result,body,(json.dumps(audit,indent=2)+"\n").encode("utf-8")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--check",action="store_true",help="Recompute and compare both recorded files")
    args = parser.parse_args()
    result,body,audit = generate(args.output)
    for name,data in (("results.json",body),("verification.json",audit)):
        path = args.output/name
        if args.check:
            assert path.read_bytes()==data,name
        else:
            path.write_bytes(data)
    for study in result["studies"]:
        print(study["study"],study["rule"],[(r["budget"],{p:sum(x["survives"] for x in v["original_reversals"])
                                                       for p,v in r["prices"].items()}) for r in study["runs"]])
    print(audit.decode(),end="")
