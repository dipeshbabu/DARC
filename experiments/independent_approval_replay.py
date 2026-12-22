"""Verify archived approval results with a second schedule search and ledger."""

from collections import Counter, defaultdict
from fractions import Fraction
from functools import cache
from itertools import combinations, product
from math import isclose
from statistics import mean

import numpy as np

from experiments import approval_timing_prediction as timing
from experiments import lookahead_tiebreak as archive
from experiments import score_prospective_request_cost as github
from experiments import strong_baseline_audit as strong
from experiments.collect_expiring_approvals import digest, load


FIELDS = ("lag_hours", "window_hours")


def probability_estimator(training, project, tick, frames, failed, pool):
    """Independently build the posterior samples, with the declared backoff order."""
    samples = {}
    for slot, frame in frames.items():
        previous = failed.get(slot)
        levels = [[], [], [], [], [], [], []] if pool else [[], [], [], [], []]
        for domain, history in training:
            current = history[tick]
            if not current.open:
                continue
            levels[-1].append(history)
            if previous is not None and history[previous].proof:
                continue
            levels[-2].append(history)
            same_ci = current.hint==frame.hint
            same_age = current.recent==frame.recent
            if domain==project:
                levels[2].append(history)
                if same_ci:
                    levels[1].append(history)
                    if same_age:
                        levels[0].append(history)
            if pool and same_ci:
                levels[4].append(history)
                if same_age:
                    levels[3].append(history)
        samples[slot] = next((rows for rows in levels[:-1] if len(rows)>=8),levels[-1])

    @cache
    def probability(slot, moments):
        hits = sum(1 for row in samples[slot] if any(row[t].proof for t in moments))
        return Fraction(2*hits+1,2*len(samples[slot])+2)
    return probability


def schedule_search(horizon, earlier, cap_current, now, end, slots, possible_now, remaining, score):
    """Enumerate zero, one, and two reads by target rather than time order."""
    when = tuple(range(now,end+1)) if horizon=="full" else (now,end)
    choices = {slot:[time for time in when if time!=now or slot in possible_now] for slot in slots}
    schedules = [()]
    for slot, moments in choices.items():
        schedules.extend(((time,slot),) for time in moments)
        if remaining==2:
            schedules.extend(((t,slot),(u,slot)) for t,u in combinations(moments,2))
    if remaining==2:
        for a,b in combinations(slots,2):
            for ta,tb in product(choices[a],choices[b]):
                if cap_current and ta==tb==now:
                    continue
                schedules.append(tuple(sorted(((ta,a),(tb,b)))))

    def ordering(schedule):
        if len(schedule)==2 and schedule[0][1]==schedule[1][1]:
            benefit = score(schedule[0][1],(schedule[0][0],schedule[1][0]))
        else:
            benefit = sum(score(slot,(time,)) for time,slot in schedule)
        time_order = tuple(-time if earlier else time for time,_ in schedule)
        return benefit,-len(schedule),time_order,tuple(-slot for _,slot in schedule)

    winner = max(schedules,key=ordering)
    return next((slot for time,slot in winner if time==now),None)


def select(arm, now, end, possible, attempted, remaining, probability, members, failure, delay):
    current = set(possible)-attempted

    def highest(slots):
        return max(slots,default=None,key=lambda s:(probability(s,(now,)),-s))

    if now==end:
        return highest(current)
    if arm=="deadline":
        return None
    if arm in {"event","ci_delay"}:
        candidates = []
        for s in current:
            if not possible[s].hint:
                continue
            if arm=="ci_delay":
                i = now
                while i and members[s].frames[i-1].hint and members[s].frames[i-1].patch==possible[s].patch:
                    i-=1
                if now-i<delay or s in failure and now-failure[s]<max(1,delay):
                    continue
            candidates.append(s)
        return highest(candidates)
    if isinstance(arm,str) and arm.startswith(("reserve_","threshold_")):
        if arm.startswith("reserve_") and remaining==1:
            return None
        floor = Fraction(int(arm.rsplit("_",1)[1]),100)
        return highest(s for s in current if probability(s,(now,))>=floor)
    if not isinstance(arm,tuple):
        arm = {"forecast_schedule":("full","later","free"),"one_step":("short","later","one"),
               "full_earlier":("full","earlier","free"),"short_earlier":("short","earlier","free")}[arm]
    horizon,tie,limit = arm
    return schedule_search(horizon,tie=="earlier",limit=="one",now,end,tuple(possible),current,remaining,probability)


def rerun(portfolio, ticks, training, arm, budget, *, exact, pool, shadow=False, delay=0):
    members = portfolio.members
    checks,verified,failed = [],set(),{}
    last = len(ticks)-1
    for now in range(len(ticks)):
        if shadow:
            failed = {slot:t for slot,t in failed.items() if members[slot].frames[now].patch==members[slot].frames[t].patch}
        available = {i:m.frames[now] for i,m in enumerate(members) if i not in verified and m.frames[now].open}
        attempted = set()
        while len(checks)<budget:
            score = probability_estimator(training,portfolio.project,now,available,failed,pool)
            slot = select(arm,now,last,available,attempted,budget-len(checks),score,members,failed,delay)
            forced = slot is None
            if forced:
                if not exact or now!=last:
                    break
                assert set(available)<=attempted
                slot = next(i for i in range(len(members)) if i not in attempted and i not in verified)
            member = members[slot]
            state = member.frames[now]
            assert (slot not in attempted and slot not in verified) and state.open!=forced
            opened,patch,truth = member.proof_options[now]
            assert opened==state.open and patch==state.patch
            assert len(truth)==len(state.proof) and all(set(state.proof)&known for known in truth)
            checks.append({"id":member.id,"slot":slot,"tick":now,"patch":state.patch,"proof":list(state.proof),"forced":forced})
            attempted.add(slot)
            if state.proof:
                verified.add(slot)
                available.pop(slot)
            else:
                failed[slot] = now
    assert len(checks)<=budget and (not exact or len(checks)==budget)
    return checks


def sequence(rows,ticks,strip_fillers=False):
    return [(r["id"],ticks[r["tick"]],list(r["proof"]),r["forced"]) for r in rows if not strip_fillers or not r["forced"]]


def old_sequence(rows,label):
    if label=="GitHub":
        return [(r["number"],r["offset"],r["proof"],r["filler"]) for r in rows["reads"]]
    return [(r["id"],r["hour"]*3600,r["receipt_events"],r.get("closed_fallback",False)) for r in rows["checks"]]


def verify_archive_original(assets,label,condition,budget,ticks,model,portfolios,stats):
    original = archive.original(assets/archive.STUDIES[label])
    if label=="Gerrit":
        groups = [(False,e["project"],e["block"],e["arm"],e) for e in original["episodes"]
                  if e["condition"]==condition and e["budget"]==budget]
    elif label=="Forgejo":
        groups = [(c["fixed_spend"],row["project"],row["block"],arm,trace)
                  for c in original["conditions"][condition]["comparisons"] if c["budget"]==budget
                  for row in c["cases"] for arm,trace in row["policies"].items()]
    else:
        groups = [(mode=="fixed",row["project"],row["portfolio"],arm,trace) for mode in ("fixed","capped")
                  for row in original["results"][condition][mode]["cases"] for arm,trace in row["policies"].items()]
    cases = {(p.project,p.number):p for p in portfolios}
    for exact,project,number,arm,trace in groups:
        p = cases[project,number]
        result = rerun(p,ticks,model.training,arm,budget,exact=exact,pool=model.pool_features,
                       shadow=label=="GitHub",delay=original.get("ci_delay_ticks",0))
        assert sequence(result,ticks)==old_sequence(trace,label),(label,condition,budget,project,number,arm)
        stats["original_policy_traces"]+=1
        stats["original_verification_reads"]+=len(result)
        stats["original_attributed_status_requests"]+=p.status_requests


def verify_factorial(row,ticks,model,portfolios,stats):
    entries = {(r["project"],r["portfolio"]):r["policies"] for r in row["cases"]}
    for p in portfolios:
        for v in archive.ARMS:
            saved = entries[p.project,p.number]["_".join(v)]
            result = rerun(p,ticks,model.training,v,row["budget"],exact=True,pool=model.pool_features,
                           shadow=row["study"]=="GitHub")
            assert result==saved["checks"] and p.status_requests+len(result)==saved["requests"]
            stats["factorial_policy_traces"]+=1


def measurements(p,checks):
    success = {r["slot"]:r["tick"] for r in checks if r["proof"]}
    wait = 0.0
    for s,member in enumerate(p.members):
        times = [i for i,(_,_,proof) in enumerate(member.proof_options) if proof]
        if times:
            when = member.observed_seconds[success[s]] if s in success else p.cutoff_seconds
            wait+=when-member.observed_seconds[times[0]]
    return len(success),round(wait,6),sum(r["forced"] for r in checks)


def verify_original_validation(assets,label,condition,budget,ticks,model,stats):
    root = assets/archive.STUDIES[label]
    if label=="Gerrit":
        saved = load(root/"baseline_selection.json")
        name = f"{condition}/{budget}"
        cases = strong.gerrit_validation(assets,condition,ticks)
        scores = {}
        for arm in saved["validation"][name]:
            checks = [rerun(p,ticks,model.training,arm,budget,exact=False,pool=False) for p in cases]
            scores[arm] = {"verified":sum(bool(r["proof"]) for c in checks for r in c),"reads":sum(map(len,checks))}
            stats["original_validation_traces"]+=len(checks)
        assert scores==saved["validation"][name]
        assert max(scores,key=lambda arm:(scores[arm]["verified"],-scores[arm]["reads"]))==saved["selected"][name]
    elif label=="GitHub" and condition=="new":
        saved = load(root/"selection.json")
        cases = timing.github_calibration(assets,condition,ticks)
        actual = []
        for delay in github.DELAYS:
            runs = [rerun(p,ticks,model.training,"ci_delay",budget,exact=True,pool=True,shadow=True,delay=delay) for p in cases]
            actual.append({"ticks":delay,"actions":sum(bool(r["proof"]) for c in runs for r in c),
                           "fillers":sum(r["forced"] for c in runs for r in c)})
            stats["original_validation_traces"]+=len(runs)
        assert actual==saved["scores"]
        assert max(actual,key=lambda row:(row["actions"],-row["fillers"],-row["ticks"]))["ticks"]==saved["selected_ticks"]


def induced_arm(arm):
    if arm.startswith("ci_delay_"):
        return "ci_delay",int(arm.split("_")[-1])
    return arm,0


def verify_controls(assets,label,condition,ticks,model,portfolios,reports,stats):
    cases = {(p.project,p.number):p for p in portfolios}
    for report in reports:
        subset = report["subset"]
        training = tuple(row for row in model.training if subset!="refit_without_neutron" or row[0]!=strong.NEUTRON)
        for row in report["cases"]:
            p = cases[row["project"],row["portfolio"]]
            for arm,expected in row["policies"].items():
                rule,delay = induced_arm(arm)
                checks = rerun(p,ticks,training,rule,report["budget"],exact=True,pool=model.pool_features,
                               shadow=label=="GitHub",delay=delay)
                assert checks==expected["checks"] and p.status_requests+len(checks)==expected["requests"]
                assert measurements(p,checks)==(expected["coverage"],expected["wait_seconds"],expected["forced"])
                stats["strong_control_traces"]+=1
        if "validation" in report:
            validation = strong.gerrit_validation(assets,condition,ticks)
            if subset=="refit_without_neutron":
                validation = [p for p in validation if p.project!=strong.NEUTRON]
            values = {}
            for arm,expected in report["validation"].items():
                checks = [rerun(p,ticks,training,arm,2,exact=True,pool=model.pool_features) for p in validation]
                measured = [measurements(p,c) for p,c in zip(validation,checks,strict=True)]
                count = sum(r[0] for r in measured)
                waiting = sum(r[1] for r in measured)
                assert count==expected["coverage"] and sum(r[2] for r in measured)==expected["forced"]
                assert sum(len(c) for c in checks)==expected["requests"]
                assert round(waiting/(3600*expected["eligible"]),5)==expected["mean_wait_hours"]
                values[arm] = count,-waiting
                stats["validation_control_traces"]+=len(checks)
            assert max(values,key=values.__getitem__)==report["selected"]["matched_validation_choice"]


def sampled_features(frames,ticks):
    eligible = [i for i,row in enumerate(frames) if row.proof]
    if not eligible:
        return None
    first = eligible[0]
    patch = frames[first].patch
    head_start = max((i+1 for i in range(first) if frames[i].patch!=patch or not frames[i].open),default=0)
    head_end = min((i for i in range(first+1,len(ticks)) if frames[i].patch!=patch or not frames[i].open),default=len(ticks))
    ci = next((j for j in range(head_start,head_end) if frames[j].hint),None)
    if ci is None:
        return None
    last = next((j-1 for j in range(first+1,head_end) if not frames[j].proof),head_end-1)
    return {"lag_hours":(ticks[first]-ticks[ci])/3600,"window_hours":(ticks[last]-ticks[first])/3600,
            "approval_at_opening":first==0,"ci_at_opening":ci==0,"eligible_at_cutoff":last==len(ticks)-1}


def feature_average(records):
    return [mean(r[k] for r in records) for k in FIELDS] if records else None


def opening_features(portfolio,training,ticks):
    data = [(frames[0],sampled_features(frames,ticks)) for _,frames in training if frames[0].open]
    valid = [(f,profile) for f,profile in data if profile is not None]
    estimates,supports = [],[]
    for member in portfolio.members:
        first = member.frames[0]
        if not first.open:
            continue
        hint = [profile for f,profile in valid if f.hint==first.hint]
        exact = [profile for f,profile in valid if (f.hint,f.recent)==(first.hint,first.recent)]
        adopted = exact if len(exact)>=4 else hint if len(hint)>=4 else [profile for _,profile in valid]
        supports.append(len(adopted))
        if adopted:
            estimates.append(feature_average(adopted))
    return ([mean(v[i] for v in estimates) for i in range(2)] if estimates else None),supports


def same(a,b):
    if isinstance(a,(tuple,list)):
        return isinstance(b,(tuple,list)) and len(a)==len(b) and all(same(x,y) for x,y in zip(a,b,strict=True))
    return isclose(a,b,rel_tol=1e-8,abs_tol=1e-8) if isinstance(a,float) and b is not None else a==b


def verify_regression(fold,scores):
    for record in fold["predictions"]:
        mode,target,indices = record["mode"],record["outcome"],timing.FEATURES[record["features"]]
        original = record["fit"]
        cal = [r for r in fold["calibration"] if r[mode] is not None and r[target] is not None]
        if not cal:
            assert original is None and not record["predictions"]
            continue
        matrices = np.asarray([r[mode] for r in cal],dtype=float)[:,list(indices)]
        outcome = np.asarray([r[target] for r in cal],dtype=float)
        means = matrices.mean(axis=0)
        scales = matrices.std(axis=0)
        scales[scales==0] = 1
        design = (matrices-means)/scales
        coefficients = np.linalg.solve(design.T@design+np.eye(len(indices)),design.T@(outcome-outcome.mean()))
        assert original["n"]==len(cal) and same(original["coefficients"],coefficients.tolist())
        target_rows = {r["portfolio"]:r for r in fold["test"] if r[mode] is not None and r[target] is not None}
        assert set(target_rows)=={r["portfolio"] for r in record["predictions"]}
        for row in record["predictions"]:
            data = target_rows[row["portfolio"]]
            point = (np.asarray(data[mode])[list(indices)]-means)/scales
            prediction = float(outcome.mean()+point@coefficients)
            assert same(prediction,row["model"]) and same(float(outcome.mean()),row["reference"])
            scores[mode,target,record["features"]].append((prediction,float(outcome.mean()),data[target],
                                                            data["full"]["coverage"],data["short"]["coverage"]))


def verify_timing(assets,label,condition,ticks,model,portfolios,saved,stats):
    calibration = {"Gerrit":timing.gerrit_validation,"Forgejo":timing.forgejo_calibration,"GitHub":timing.github_calibration}
    cases = {"test":{(p.project,p.number):p for p in portfolios},
             "calibration":{(p.project,p.number):p for p in calibration[label](assets,condition,ticks)}}
    scores = defaultdict(list)
    for fold in saved["folds"]:
        holdout = fold["project"]
        for split in ("test","calibration"):
            for row in fold[split]:
                p = cases[split][row["project"],row["portfolio"]]
                excluded = {holdout,p.project}
                training = tuple(x for x in model.training if x[0] not in excluded)
                expected = [v for m in p.members if (v:=sampled_features(m.frames,ticks)) is not None]
                assert expected==row["measured_targets"] and same(feature_average(expected),row["measured"])
                opening,support = opening_features(p,training,ticks)
                assert same(opening,row["opening"]) and support==row["opening_support"]
                for arm,policy in (("full",("full","earlier","free")),("short",("short","earlier","free"))):
                    checks = rerun(p,ticks,training,policy,2,exact=True,pool=True,shadow=label=="GitHub")
                    assert checks==row[arm]["checks"] and row[arm]["requests"]==p.status_requests+2
                    assert measurements(p,checks)==(row[arm]["coverage"],row[arm]["wait_seconds"],row[arm]["forced"])
                    stats["timing_policy_traces"]+=1
        verify_regression(fold,scores)
    for row in saved["errors"]:
        pairs = scores[row["mode"],row["outcome"],row["features"]]
        assert len(pairs)==row["n"]
        for j,which in ((0,"model"),(1,"reference")):
            for name,fn in (("mae",abs),("mse",lambda x:x*x)):
                computed = mean(fn(p[j]-p[2]) for p in pairs) if pairs else None
                assert same(computed,row[f"{which}_{name}"])
        if "posthoc_choice" in row:
            decision = row["posthoc_choice"]
            assert sum(p[3] if p[0]>0 else p[4] for p in pairs)==decision["chosen_by_timing"]
            assert sum(p[3] if p[1]>0 else p[4] for p in pairs)==decision["chosen_by_mean"]
        stats["scored_predictions"]+=len(pairs)


def verify_all(assets):
    from experiments.approval_event_times import audit_event_archive, audit_shadow_timing

    counters = Counter()
    event_times = []
    factorial = load(assets/"lookahead_tiebreak_20261220"/"results.json")
    controls = load(assets/"strong_baseline_audit_20261220"/"results.json")
    predicted = load(assets/"approval_timing_prediction_20261220"/"results.json")
    for name in ("lookahead_tiebreak_20261220","strong_baseline_audit_20261220","approval_timing_prediction_20261220"):
        location = assets/name
        assert digest(location/"results.json")==load(location/"verification.json")["results_sha256"]
    for label in archive.STUDIES:
        loaded = archive.shadow_studies(assets) if label=="GitHub" else archive.archive_studies(assets,label)
        for condition,budget,ticks,model,portfolios,_ in loaded:
            verify_archive_original(assets,label,condition,budget,ticks,model,portfolios,counters)
            verify_original_validation(assets,label,condition,budget,ticks,model,counters)
            group = next(r for r in factorial["reports"] if (r["study"],r["condition"],r["budget"])==(label,condition,budget))
            verify_factorial(group,ticks,model,portfolios,counters)
            if budget==2:
                if label!="GitHub":
                    event_times.append(audit_event_archive(assets,label,condition,ticks,portfolios))
                matched = [r for r in controls["outcomes"] if (r["study"],r["condition"])==(label,condition)]
                verify_controls(assets,label,condition,ticks,model,portfolios,matched,counters)
                row = next(r for r in predicted["conditions"] if (r["study"],r["condition"])==(label,condition))
                verify_timing(assets,label,condition,ticks,model,portfolios,row,counters)
    event_times.extend(audit_shadow_timing(assets))
    source_paths = [assets/name/"results.json" for name in (*archive.STUDIES.values(),"lookahead_tiebreak_20261220",
                                                             "strong_baseline_audit_20261220","approval_timing_prediction_20261220")]
    return dict(counters),event_times,{p.parent.name:digest(p) for p in source_paths}
