"""Tune and compare three policies on prospectively recorded GitHub snapshots."""

from collections import Counter, defaultdict
from datetime import timedelta
from fractions import Fraction
from functools import cache
import json
from pathlib import Path
import sys

from experiments.collect_expiring_approvals import digest, load
from experiments.expiring_approval_replay import Forecast, RULE, Snapshot, choose, paired_interval
from experiments.fetch_observed_approvals import save, utc


ARMS = (RULE,"ci_delay","one_step")
CONDITIONS = ("new","all")
DELAYS = (0,1,2,3)
AGE = timedelta(hours=24)


def checkpoints(protocol):
    return tuple(range(0,protocol["observation_seconds"],protocol["poll_period_seconds"]))


def inputs(root):
    protocol_path, scopes_path = root/"protocol.json",root/"scopes.json"
    protocol, registry, completed = (load(path) for path in (protocol_path,scopes_path,root/"collection_complete.json"))
    for path, field in ((protocol_path,"protocol_sha256"),(scopes_path,"scopes_sha256")):
        assert digest(path) == completed[field] == path.with_suffix(".sha256").read_text().strip()
    assert registry["protocol_sha256"] == completed["protocol_sha256"]
    assert utc(completed["completed_at"]) >= utc(registry["cutoff"])
    assert (utc(registry["cutoff"])-utc(registry["start"])).total_seconds() == protocol["observation_seconds"]
    return protocol, registry, completed


def read_rounds(root, split, complete, ticks):
    journal = root/f"{split}.jsonl"
    assert digest(journal)==complete["journal_sha256"][split]
    rounds = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()]
    assert tuple(row["offset"] for row in rounds)==ticks
    return rounds


def graded_proof(status, verification, seen, enrolled, new_only):
    if not status.get("open") or not verification.get("open") or not verification.get("reviews_complete"):
        return ()
    if status["head"]!=verification["head"] or verification["ci"]!="SUCCESS" or not seen:
        return ()
    eligible = [row for row in verification["approvals"] if row["head"]==status["head"]
                and timedelta(0) <= seen-utc(row["at"]) < AGE and (not new_only or utc(row["at"])>enrolled)]
    return (max(eligible,key=lambda row:(utc(row["at"]),row["id"]))["id"],) if eligible else ()


def reconstruct(rounds, registry, split, ticks, condition):
    start, cutoff = utc(registry["start"]),utc(registry["cutoff"])
    groups = defaultdict(list)
    for scope in registry["scopes"]:
        if scope["split"]==split:
            groups[scope["project"],scope["portfolio"]].append(scope)
    by_round, cost = [], Counter()
    for row in rounds:
        batches = {(b["kind"],b["project"],b.get("portfolio")):b for b in row["batches"]}
        assert len(batches)==len(row["batches"])
        by_round.append(batches)
        for (kind,project,portfolio),batch in batches.items():
            if kind=="status":
                cost[project,portfolio]+=len(batch["requests"])
    output = []
    for key, scopes in groups.items():
        members = []
        for scope in scopes:
            number, project = str(scope["number"]),scope["project"]
            last_head, head_tick = None,None
            frames, context = [], []
            for i,batches in enumerate(by_round):
                status_batch = batches.get(("status",*key),{})
                truth_batch = batches.get(("verification_archive",project,None),{})
                status = status_batch.get("snapshots",{}).get(number,{})
                truth = truth_batch.get("snapshots",{}).get(number,{})
                status_at = status_batch["requests"][-1]["received_at"] if status else None
                observed = truth_batch["requests"][-1]["received_at"] if truth else None
                if observed and (not status_at or not utc(status_at) <= utc(observed) < cutoff):
                    observed = None
                seen = utc(observed) if observed else None
                head = status.get("head")
                if head and head!=last_head:
                    last_head,head_tick = head,i
                opened = status.get("open",False)
                proof = graded_proof(status,truth,seen,start,condition=="new")
                frames.append(Snapshot(opened,int(head,16) if head else 0,
                                       bool(head and i-head_tick<2),opened and status.get("ci")=="SUCCESS",proof))
                context.append({"head":head,"status_at":status_at,"verification_at":observed,
                                "open":opened,"ci":status.get("ci"),"truth":truth})
            members.append((scope,tuple(frames),context))
        output.append((key,members,cost[key]))
    return output


def replay(members, ticks, predictor, arm, delay, budget, *, exact):
    successes, failures, checked = set(), {}, []
    positive_since = {}
    for i, offset in enumerate(ticks):
        candidates = {}
        for slot, (_, frames, _) in enumerate(members):
            frame = frames[i]
            previous = frames[i-1] if i else None
            if frame.hint:
                if slot not in positive_since or previous.patch!=frame.patch:
                    positive_since[slot] = i
            else:
                positive_since.pop(slot,None)
            if slot in failures and failures[slot][1]!=frame.patch:
                del failures[slot]
            if slot not in successes and frame.open:
                candidates[slot] = frame
        attempted = set()
        cutoff = len(ticks)-1
        while len(checked)<budget:
            samples = {
                slot: predictor.matches(members[slot][0]["project"],i,frame.hint,frame.recent,
                                        failures[slot][0] if slot in failures else None)
                for slot,frame in candidates.items()
            }

            @cache
            def probability(slot,times):
                rows = samples[slot]
                count = sum(any(row[t].proof for t in times) for row in rows)
                return Fraction(2*count+1,2*(len(rows)+1))

            if arm=="ci_delay" and i<cutoff:
                live = [slot for slot in candidates if slot not in attempted and slot in positive_since
                        and i-positive_since[slot]>=delay
                        and (slot not in failures or i-failures[slot][0]>=max(delay,1))]
                selected = max(live,default=None,key=lambda slot:(probability(slot,(i,)),-slot))
            else:
                selected = choose(arm,i,budget-len(checked),cutoff,candidates,attempted,probability)
            filler = selected is None and exact and i==cutoff
            if filler:
                selected = next((slot for slot in range(len(members)) if slot not in successes and slot not in attempted),None)
            if selected is None:
                break
            scope, frames, context = members[selected]
            frame, read = frames[i],context[i]
            checked.append({"number":scope["number"],"slot":selected,"offset":offset,"head":read["head"],
                            "status_at":read["status_at"],"verification_at":read["verification_at"],
                            "proof":list(frame.proof),"filler":filler})
            attempted.add(selected)
            if frame.proof:
                successes.add(selected)
                del candidates[selected]
            else:
                failures[selected] = (i,frame.patch)
    assert not exact or len(checked)==budget
    return {"actions":len(successes),"verification_requests":len(checked),"fillers":sum(row["filler"] for row in checked),
            "reads":checked}


def fit_model(portfolios):
    training = [(key,[(scope,frames) for scope,frames,_ in members]) for key,members,_ in portfolios]
    return Forecast(training,pool_features=True)


def select_delay(root, protocol, registry, complete, ticks):
    fit = read_rounds(root,"fit",complete,ticks)
    validation = read_rounds(root,"validation",complete,ticks)
    fitting_portfolios = reconstruct(fit,registry,"fit",ticks,"new")
    estimate = fit_model(fitting_portfolios)
    cohorts = reconstruct(validation,registry,"validation",ticks,"new")
    budget = protocol["verification_requests_per_portfolio"]
    scores = []
    for delay in DELAYS:
        results = [replay(members,ticks,estimate,"ci_delay",delay,budget,exact=True) for _,members,_ in cohorts]
        scores.append({"ticks":delay,"actions":sum(row["actions"] for row in results),
                       "fillers":sum(row["fillers"] for row in results)})
    winner = max(scores,key=lambda row:(row["actions"],-row["fillers"],-row["ticks"]))["ticks"]
    start = utc(registry["start"])
    record = {"protocol_sha256":complete["protocol_sha256"],"scopes_sha256":complete["scopes_sha256"],
              "fit_sha256":complete["journal_sha256"]["fit"],"validation_sha256":complete["journal_sha256"]["validation"],
              "fit_portfolios":len(fitting_portfolios),"validation_portfolios":len(cohorts),
              "fit_availability":availability(fitting_portfolios,start),"validation_availability":availability(cohorts,start),
              "scores":scores,"selected_ticks":winner}
    selection = root/"selection.json"
    if selection.exists():
        assert load(selection)==record and digest(selection)==selection.with_suffix(".sha256").read_text().strip()
    else:
        save(selection,record)
        selection.with_suffix(".sha256").write_text(digest(selection)+"\n",encoding="utf-8")
    return winner,fit,record


def compare(portfolios, model, ticks, delay, budget, exact):
    cases, total, projects = [], defaultdict(Counter),defaultdict(lambda:defaultdict(Counter))
    timing = {arm:Counter() for arm in ARMS}
    common_actions = 0
    for (project,portfolio),members,status_requests in portfolios:
        policies = {}
        verified_sets = []
        for arm in ARMS:
            result = replay(members,ticks,model,arm,delay,budget,exact=exact)
            counts = {key:result[key] for key in ("actions","verification_requests","fillers")}
            counts.update(status_requests=status_requests,total_requests=status_requests+result["verification_requests"])
            total[arm].update(counts)
            projects[project][arm].update(counts)
            policies[arm] = result
            timing[arm].update(read["offset"] for read in result["reads"] if read["proof"])
            verified_sets.append({read["number"] for read in result["reads"] if read["proof"]})
        common_actions += len(set.intersection(*verified_sets))
        cases.append({"project":project,"portfolio":portfolio,"status_requests":status_requests,"policies":policies})
    paired = {}
    for arm in ARMS[1:]:
        differences = defaultdict(list)
        for case in cases:
            results = case["policies"]
            differences[case["project"]].append(results[RULE]["actions"]-results[arm]["actions"])
        values = [value for group in differences.values() for value in group]
        paired[arm] = {"difference":sum(values),"wins":sum(x>0 for x in values),"losses":sum(x<0 for x in values),
                       "ties":values.count(0),"mean_difference_interval":paired_interval(differences,4000,316),
                       "leave_one_project_out":{project:sum(values)-sum(group) for project,group in differences.items()}}
    return {"totals":total,"by_project":projects,"paired":paired,"cases":cases,
            "actions_by_checkpoint":timing,"common_actions":common_actions}


def availability(portfolios, start):
    counts = defaultdict(Counter)
    for (project,_),members,_ in portfolios:
        for _,frames,observations in members:
            heads = {frame.patch for frame in frames if frame.patch}
            positives = {frame.patch for frame in frames if frame.hint}
            live = [o for o in observations if o["verification_at"] and o["truth"].get("open")
                    and o["truth"].get("head")==o["head"] and o["truth"].get("reviews_complete")]
            reviews = {r["id"] for o in live for r in o["truth"]["approvals"] if r["head"]==o["head"]
                       and start<utc(r["at"])<=utc(o["verification_at"])}
            transitions = sum(
                a["head"]==b["head"] and a["ci"]!="SUCCESS" and b["ci"]=="SUCCESS"
                for a,b in zip(observations,observations[1:]) if a["status_at"] and b["status_at"] and b["open"]
            )
            counts[project].update(objects=1,eligible=int(any(frame.proof for frame in frames)),
                                   changed_head=int(len(heads)>1),head_with_ci=len(positives),ci_transitions=transitions,
                                   new_reviews=len(reviews),
                                   new_review_objects=bool(reviews),status_samples=sum(bool(o["status_at"]) for o in observations),
                                   review_samples=len(live))
    return counts


def score(root):
    protocol,registry,complete = inputs(root)
    ticks = checkpoints(protocol)
    delay,fit,selected = select_delay(root,protocol,registry,complete,ticks)
    test = read_rounds(root,"test",complete,ticks)
    results = {}
    budget = protocol["verification_requests_per_portfolio"]
    for condition in CONDITIONS:
        model = fit_model(reconstruct(fit,registry,"fit",ticks,condition))
        heldout = reconstruct(test,registry,"test",ticks,condition)
        results[condition] = {"availability":availability(heldout,utc(registry["start"])),
                             "portfolios":len(heldout),"fixed":compare(heldout,model,ticks,delay,budget,True),
                             "capped":compare(heldout,model,ticks,delay,budget,False)}
    report = {"protocol_sha256":complete["protocol_sha256"],"scopes_sha256":complete["scopes_sha256"],
              "observation_sha256":complete["journal_sha256"],"selection_sha256":digest(root/"selection.json"),
              "ci_delay_ticks":delay,"validation_portfolios":selected["validation_portfolios"],
              "physical_requests":complete["physical_requests"],"results":results}
    save(root/"results.json",report)
    output = {condition:{"availability":row["availability"],"portfolios":row["portfolios"],
                         "fixed":row["fixed"]["totals"],"capped":row["capped"]["totals"],
                         "paired":row["fixed"]["paired"]} for condition,row in results.items()}
    print(json.dumps({"ci_delay_ticks":delay,"results":output},indent=2))


if __name__ == "__main__":
    score(Path(sys.argv[1]))
