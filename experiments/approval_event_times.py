"""Independent event-time measurements for the completed review archives."""

from bisect import bisect_right
from collections import Counter
from datetime import timedelta
from statistics import median

from experiments import lookahead_tiebreak as archives
from experiments import request_cost_replay as forgejo
from experiments import score_prospective_request_cost as github
from experiments.audit_prospective_request_cost import receipt
from experiments.fetch_observed_approvals import utc


AGE = timedelta(hours=24)


def gerrit_state(history, at, limited):
    prefix = [e for e in history["events"] if utc(e["at"])<=at]
    patches = [i for i,e in enumerate(prefix) if e["kind"]=="patch"]
    if not patches:
        return False,0,False,False
    index = patches[-1]
    patch = prefix[index]["patch"]
    states = [e["kind"] for e in prefix if e["kind"] in {"close","reopen"}]
    opened = not states or states[-1]!="close"
    votes = {}
    for row in prefix[index+1:]:
        if row.get("patch")!=patch:
            continue
        if row["kind"]=="clear":
            votes = {k:v for k,v in votes.items() if k[0]!=row["label"]}
        if row["kind"]=="vote":
            votes[row["label"],row["actor"]] = row
    ci = any(r["label"]=="Verified" and r["value"]>=1 for r in votes.values())
    eligible = any(r["label"]=="Code-Review" and r["value"]>=2 and (not limited or at-utc(r["at"])<AGE)
                   for r in votes.values())
    return opened,patch,opened and ci,opened and eligible


def forgejo_state(history, at, limited):
    versions = [v for v in history["versions"] if utc(v["at"])<=at]
    head = max(versions,key=lambda r:(utc(r["at"]),r["id"]),default=None)
    changes = [(utc(r["at"]),r["state"]) for r in history["states"] if utc(r["at"])<=at]
    latest = max((t for t,_ in changes),default=None)
    opened = all(state in {"open","opened","reopen","reopened"} for t,state in changes if t==latest)
    if head is None or not opened:
        return opened,head["id"] if head else 0,False,False
    version_at = utc(head["at"])
    ci = any(p["head"]==head["head"] and version_at<=utc(p["at"])<=at for p in history["ci"])
    notes = [n for n in history["notes"] if utc(n["at"])<=at]
    page = history.get("review_page_size")
    if page:
        notes = sorted(notes,key=lambda n:n["order"])[:page]
    withdrawn = set()
    eligible = False
    for row in sorted(notes,key=lambda r:(utc(r["at"]),r["id"]),reverse=True)[:100]:
        when = utc(row["at"])
        if when<=version_at or row["kind"]=="reset":
            break
        if page and (not head["head"] or head["head"]!=row["head"]):
            continue
        if row.get("dismissed_at") and utc(row["dismissed_at"])<=at:
            continue
        if row["kind"]=="withdraw":
            withdrawn.add(row["actor"])
        if row["kind"]=="approve" and row["actor"] not in withdrawn and (not limited or at-when<AGE):
            eligible = True
            break
    return opened,head["id"],ci,eligible


def boundaries(label,history,origin,cutoff,limited):
    if label=="Gerrit":
        times = {utc(e["at"]) for e in history["events"]}
        if limited:
            times.update(utc(e["at"])+AGE for e in history["events"]
                         if e["kind"]=="vote" and e.get("label")=="Code-Review")
    else:
        times = {utc(r["at"]) for field in ("versions","states","ci","notes") for r in history[field]}
        times.update(utc(r["dismissed_at"]) for r in history["notes"] if r.get("dismissed_at"))
        if limited:
            times.update(utc(r["at"])+AGE for r in history["notes"] if r["kind"]=="approve")
    return sorted({origin,cutoff}|{t for t in times if origin<t<cutoff})


def timing(times,states,first):
    """Measure the eligible spell containing first, using exact or sampled states."""
    patch = states[first][1]

    def active(i):
        return states[i][0] and states[i][1]==patch

    head_start = head_end = start = end = first
    while head_start and active(head_start-1):
        head_start-=1
    while head_end+1<len(times) and active(head_end+1):
        head_end+=1
    while start>head_start and states[start-1][3]:
        start-=1
    while end<head_end and states[end+1][3]:
        end+=1
    ci = next((i for i in range(head_start,head_end+1) if states[i][2]),None)
    return start,end,ci


def audit_target(label, scope, history, ticks, condition):
    start = utc(scope["origin"])
    day = lambda t: start+timedelta(seconds=t)
    samples = [day(t) for t in ticks]
    limited = condition=="age24"
    state = gerrit_state if label=="Gerrit" else forgejo_state
    timeline = boundaries(label,history,start,samples[-1],limited)
    exact = [state(history,at,limited) for at in timeline]
    sampled = [exact[bisect_right(timeline,at)-1] for at in samples]
    first = next((i for i,row in enumerate(sampled) if row[3]),None)
    first_exact = next((i for i,row in enumerate(exact) if row[3]),None)
    row = {"target":scope["id"],"project":scope["project"],"portfolio":scope["block"],
           "eligible_at_event":first_exact is not None,"eligible_at_poll":first is not None}
    if label=="Forgejo":
        row["ci_missing"] = history["ci_missing"]
    if first is None:
        return sampled,row
    first_poll,last_poll,ci_poll=timing(samples,sampled,first)
    assert first_poll==first
    i = bisect_right(timeline,samples[first])-1
    exact_start,exact_last,ci_exact = timing(timeline,exact,i)
    exact_end = timeline[min(exact_last+1,len(timeline)-1)]
    span = lambda a,b:(b-a).total_seconds()/3600
    row.update(sample_first_s=ticks[first],sample_last_s=ticks[last_poll],
               sampled_window_hours=span(samples[first],samples[last_poll]),
               event_window_hours=span(timeline[exact_start],exact_end),
               first_checkpoint_lag_hours=span(timeline[exact_start],samples[first]),
               event_right_censored=exact_last==len(timeline)-1,
               sampled_right_censored=last_poll==len(samples)-1,
               sampled_spell_crosses_event_gap=samples[last_poll]>=exact_end and exact_last<len(timeline)-1)
    if ci_poll is not None:
        row["sampled_lag_hours"] = span(samples[ci_poll],samples[first])
        if ci_exact is not None:
            row["event_lag_hours"] = span(timeline[ci_exact],timeline[exact_start])
    return sampled,row


def audit_event_archive(assets,label,condition,ticks,portfolios):
    root = assets/archives.STUDIES[label]
    _,registry,histories,_ = forgejo.study_inputs(root)
    scopes = {(s["project"],s["id"]):s for s in registry["scopes"] if s["split"]=="test"}
    rows = []
    for p in portfolios:
        for member in p.members:
            ident = p.project,member.id
            states,row = audit_target(label,scopes[ident],histories[ident],ticks,condition)
            expected = [(f.open,f.patch,f.hint,bool(f.proof)) for f in member.frames]
            assert states==expected,(label,condition,ident,states,expected)
            rows.append(row)
    deltas = [r["sampled_lag_hours"]-r["event_lag_hours"] for r in rows if "event_lag_hours" in r]
    windows = [r["sampled_window_hours"]-r["event_window_hours"] for r in rows if r["eligible_at_poll"]]
    totals = {"targets":len(rows),"checkpoints_verified":len(rows)*len(ticks),
              "event_eligible":sum(r["eligible_at_event"] for r in rows),
              "poll_eligible":sum(r["eligible_at_poll"] for r in rows),
              "missed_by_polling":sum(r["eligible_at_event"] and not r["eligible_at_poll"] for r in rows),
              "paired_lags":len(deltas),"median_abs_lag_error_hours":median(map(abs,deltas)) if deltas else None,
              "median_window_shortfall_hours":-median(windows) if windows else None,
              "sampled_spells_crossing_event_gaps":sum(r.get("sampled_spell_crosses_event_gap",False) for r in rows),
              "event_right_censored":sum(r.get("event_right_censored",False) for r in rows)}
    return {"study":label,"condition":condition,"totals":totals,"targets":rows}


def audit_shadow_timing(assets):
    root = assets/archives.STUDIES["GitHub"]
    protocol,registry,complete = github.inputs(root)
    start,cutoff = utc(registry["start"]),utc(registry["cutoff"])
    ticks = github.checkpoints(protocol)
    rounds = github.read_rounds(root,"test",complete,ticks)
    batches = {(r["offset"],b["project"],b["kind"],b.get("portfolio")):b for r in rounds for b in r["batches"]}

    def observation(tick,project,kind,block,number):
        batch = batches.get((tick,project,kind,block),{})
        row = batch.get("snapshots",{}).get(str(number),{})
        return row,batch["requests"][-1]["received_at"] if row else None

    out = []
    for condition in github.CONDITIONS:
        targets = []
        counts = Counter()
        for scope in registry["scopes"]:
            if scope["split"]!="test":
                continue
            project,number = scope["project"],scope["number"]
            found = []
            for i,tick in enumerate(ticks):
                state,seen = observation(tick,project,"status",scope["portfolio"],number)
                proof,read = observation(tick,project,"verification_archive",None,number)
                ids = receipt(state,proof,seen,read,start,cutoff,condition)
                if ids:
                    approval = next(r for r in proof["approvals"] if r["id"]==ids[0])
                    found.append((i,state["head"],approval["at"],read))
            counts["targets"]+=1
            if not found:
                continue
            i,head,submitted,observed = found[0]
            last = i
            for j,h,_,_ in found[1:]:
                if j!=last+1 or h!=head:
                    break
                last=j
            targets.append({"project":project,"target":number,"first_checkpoint_s":ticks[i],
                            "last_contiguous_checkpoint_s":ticks[last],"right_censored":last==len(ticks)-1,
                            "approval_submitted_at":submitted,"first_eligible_response_at":observed,
                            "submission_to_observation_hours":(utc(observed)-utc(submitted)).total_seconds()/3600})
        counts["poll_eligible"] = len(targets)
        counts["right_censored"] = sum(t["right_censored"] for t in targets)
        out.append({"study":"GitHub","condition":condition,"totals":dict(counts),"targets":targets,
                    "event_time_ci_available":False})
    return out
