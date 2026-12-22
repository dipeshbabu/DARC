"""Test approval timing predictors on projects excluded from fitting."""

import argparse
from collections import Counter, defaultdict
from datetime import timedelta
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, pstdev

from experiments import expiring_approval_replay as gerrit
from experiments import lookahead_tiebreak as replay
from experiments import request_cost_replay as archive
from experiments import score_prospective_request_cost as github
from experiments.audit_prospective_request_cost import receipt
from experiments.collect_expiring_approvals import digest
from experiments.fetch_observed_approvals import utc
from experiments.strong_baseline_audit import gerrit_validation


FEATURES = {"lag": (0,), "window": (1,), "both": (0,1)}
BUDGET = 2


def forgejo_calibration(assets, condition, ticks):
    root = assets/replay.STUDIES["Forgejo"]
    _, registry, histories, signatures = archive.study_inputs(root)
    assert signatures==replay.original(root)["inputs_sha256"]
    groups = defaultdict(list)
    for scope in registry["scopes"]:
        if scope["split"]=="fit":
            groups[scope["project"],scope["block"]].append(scope)
    age = 24 if condition=="age24" else None
    hours = tuple(t//3600 for t in ticks)
    cases = []
    for (project,block), scopes in groups.items():
        if any("error" in histories[project,s["id"]] for s in scopes):
            continue
        members = []
        for scope in scopes:
            history = histories[project,scope["id"]]
            frames = archive.frames(scope,history,hours,timedelta(hours=age) if age else None)
            checked = [replay.audited_receipt(scope,history,hour,age) for hour in hours]
            proofs = tuple((opened,patch,tuple({event} for event in events)) for opened,patch,events in checked)
            members.append(replay.Member(scope["id"],frames,ticks,proofs))
        cases.append(replay.Portfolio(project,block,tuple(members),ticks[-1]))
    return cases


def github_calibration(assets, condition, ticks):
    root = assets/replay.STUDIES["GitHub"]
    protocol,registry,complete = github.inputs(root)
    start,cutoff = utc(registry["start"]),utc(registry["cutoff"])
    rounds = github.read_rounds(root,"validation",complete,ticks)
    cases = []
    for (project,number),group,requests in github.reconstruct(rounds,registry,"validation",ticks,condition):
        members = []
        for scope,frames,contexts in group:
            proofs, seconds = [],[]
            for frame, context in zip(frames,contexts,strict=True):
                state = {"open":context["open"],"head":context["head"]}
                seen = context["verification_at"]
                ids = receipt(state,context["truth"],context["status_at"],seen,start,cutoff,condition)
                assert tuple(ids)==frame.proof
                proofs.append((frame.open,frame.patch,tuple({i} for i in ids)))
                seconds.append((utc(seen)-start).total_seconds() if ids else None)
            members.append(replay.Member(scope["number"],frames,tuple(seconds),tuple(proofs)))
        cases.append(replay.Portfolio(project,number,tuple(members),protocol["observation_seconds"],requests))
    return cases


def timing(frames,ticks):
    start = next((i for i,frame in enumerate(frames) if frame.proof),None)
    if start is None:
        return None
    head = frames[start].patch
    active = lambda i: frames[i].open and frames[i].patch==head
    first_head = last_head = last_eligible = start
    while first_head and active(first_head-1):
        first_head -= 1
    while last_head+1<len(ticks) and active(last_head+1):
        last_head += 1
    while last_eligible<last_head and frames[last_eligible+1].proof:
        last_eligible += 1
    ci = next((i for i in range(first_head,last_head+1) if frames[i].hint),None)
    if ci is None:
        return None
    return {"lag_hours":(ticks[start]-ticks[ci])/3600,"window_hours":(ticks[last_eligible]-ticks[start])/3600,
            "approval_at_opening":start==0,"ci_at_opening":ci==0,"eligible_at_cutoff":last_eligible==len(ticks)-1}


def feature_mean(rows):
    if not rows:
        return None
    return [mean(row[field] for row in rows) for field in ("lag_hours","window_hours")]


def feature_priors(training, ticks):
    historical = [(frames[0], timing(frames,ticks)) for _,frames in training if frames[0].open]
    available = [(first, measured) for first,measured in historical if measured is not None]

    @cache
    def estimate(hint,recent):
        groups = ([v for f,v in available if f.hint==hint and f.recent==recent],
                  [v for f,v in available if f.hint==hint],
                  [v for _,v in available])
        picked = next((g for g in groups[:2] if len(g)>=4),groups[-1])
        return feature_mean(picked),len(picked)
    return estimate


def outcome_row(p, ticks, model, priors, shadow):
    full, short = (replay.audited_outcome(p,replay.run_policy(p,ticks,model,BUDGET,(h,"earlier","free"),
                                                          reset_on_revision=shadow),BUDGET,ticks)
                   for h in ("full","short"))
    assert full["requests"]==short["requests"]==p.status_requests+BUDGET
    eligible = full["eligible"]
    assert eligible==short["eligible"]
    observed = [r for m in p.members if (r:=timing(m.frames,ticks)) is not None]
    estimates = [priors(m.frames[0].hint,m.frames[0].recent) for m in p.members if m.frames[0].open]
    profile = [estimate for estimate,_ in estimates if estimate is not None]
    return {"project":p.project,"portfolio":p.number,"eligible":eligible,"requests":full["requests"],
            "status_requests":p.status_requests,"full":full,"short":short,
            "coverage_gain":full["coverage"]-short["coverage"],
            "wait_gain_hours":((short["wait_seconds"]-full["wait_seconds"])/(3600*eligible)) if eligible else None,
            "measured":feature_mean(observed),"measured_targets":observed,
            "opening":[mean(v[i] for v in profile) for i in (0,1)] if profile else None,
            "opening_support":[support for _,support in estimates]}


def ridge(rows, mode, target, indices):
    rows = [r for r in rows if r[mode] is not None and r[target] is not None]
    if not rows:
        return None
    cols = [[r[mode][i] for r in rows] for i in indices]
    center = [mean(col) for col in cols]
    scales = [pstdev(col) or 1.0 for col in cols]
    x = [[(z-m)/s for z in col] for col,m,s in zip(cols,center,scales,strict=True)]
    mu = mean(r[target] for r in rows)
    y = [r[target]-mu for r in rows]

    def dot(a,b):
        return sum(v*w for v,w in zip(a,b,strict=True))

    a = 1+dot(x[0],x[0])
    u = dot(x[0],y)
    if len(indices)==1:
        coeff = [u/a]
    else:
        b,c = dot(x[0],x[1]),1+dot(x[1],x[1])
        v = dot(x[1],y)
        det = a*c-b*b
        coeff = [(c*u-b*v)/det,(a*v-b*u)/det]
    return {"n":len(rows),"mean":mu,"center":center,"scale":scales,"coefficients":coeff}


def predict(calibration, test):
    rows = []
    for mode in ("measured","opening"):
        for target in ("coverage_gain","wait_gain_hours"):
            for name,indices in FEATURES.items():
                params = ridge(calibration,mode,target,indices)
                predictions = []
                if params is not None:
                    for row in test:
                        if row[mode] is None or row[target] is None:
                            continue
                        value = params["mean"]+sum(b*(row[mode][i]-m)/s for i,m,s,b in zip(
                            indices,params["center"],params["scale"],params["coefficients"],strict=True))
                        predictions.append({"portfolio":row["portfolio"],"measured_outcome":row[target],
                                            "model":value,"reference":params["mean"],
                                            "full_coverage":row["full"]["coverage"],"short_coverage":row["short"]["coverage"]})
                rows.append({"mode":mode,"outcome":target,"features":name,"fit":params,"predictions":predictions})
    return rows


def error(rows):
    n = len(rows)
    return {"n":n,**{f"{model}_{metric}": round(mean(transform(r[model]-r["measured_outcome"]) for r in rows),8) if n else None
                     for model in ("model","reference") for metric,transform in (("mae",abs),("mse",lambda x:x*x))}}


def planner_choice(rows):
    return {"always_full":sum(r["full_coverage"] for r in rows),"always_short":sum(r["short_coverage"] for r in rows),
            "chosen_by_timing":sum(r["full_coverage"] if r["model"]>0 else r["short_coverage"] for r in rows),
            "chosen_by_mean":sum(r["full_coverage"] if r["reference"]>0 else r["short_coverage"] for r in rows),
            "full_wins":sum(r["measured_outcome"]>0 for r in rows),
            "full_wins_selected":sum(r["model"]>0 and r["measured_outcome"]>0 for r in rows)}


def evaluate(assets, label, condition, ticks, original, tests):
    cal = {"Gerrit":gerrit_validation,"Forgejo":forgejo_calibration,"GitHub":github_calibration}[label](assets,condition,ticks)

    @cache
    def source(excluded):
        training = tuple((name,frames) for name,frames in original.training if name not in excluded)
        historical = [(None,[({"project":name},frames) for name,frames in training])]
        return gerrit.Forecast(historical,pool_features=True),feature_priors(training,ticks)

    folds = []
    scores = defaultdict(list)
    for holdout in dict.fromkeys(p.project for p in tests):
        excluded = (holdout,)
        planner, prior = source(excluded)
        assert all(name!=holdout for name,_ in planner.training)
        test = [outcome_row(p,ticks,planner,prior,label=="GitHub") for p in tests if p.project==holdout]
        calibration = []
        for p in cal:
            if p.project!=holdout:
                model,priors = source(tuple(sorted((holdout,p.project))))
                assert all(name not in {holdout,p.project} for name,_ in model.training)
                calibration.append(outcome_row(p,ticks,model,priors,label=="GitHub"))
        k = predict(calibration,test)
        for row in k:
            row["error"] = error(row["predictions"])
            scores[row["mode"],row["outcome"],row["features"]].extend(row["predictions"])
        folds.append({"project":holdout,"training_projects":sorted({name for name,_ in planner.training}),
                      "calibration_projects":sorted({r["project"] for r in calibration}),
                      "test":test,"calibration":calibration,"predictions":k})
    totals = []
    for (mode,target,name),predictions in scores.items():
        result = {"mode":mode,"outcome":target,"features":name,**error(predictions)}
        if mode=="opening" and target=="coverage_gain":
            result["posthoc_choice"] = planner_choice(predictions)
        totals.append(result)
    return {"study":label,"condition":condition,"folds":folds,"errors":totals}


def summary(result):
    for row in result["conditions"]:
        tests = [p for fold in row["folds"] for p in fold["test"]]
        print(row["study"],row["condition"],"portfolios",len(tests),"coverage",
              sum(p["full"]["coverage"] for p in tests),sum(p["short"]["coverage"] for p in tests),
              "eligible",sum(p["eligible"] for p in tests))
        for score in row["errors"]:
            if score["features"]=="both":
                print(" ",score["mode"],score["outcome"],"n",score["n"],"MAE",score["model_mae"],score["reference_mae"])


def generate(output):
    assets = output.parent
    conditions = []
    for label in replay.STUDIES:
        source = replay.shadow_studies(assets) if label=="GitHub" else replay.archive_studies(assets,label)
        for condition, budget, ticks, model, cases, _ in source:
            if budget==BUDGET:
                conditions.append(evaluate(assets,label,condition,ticks,model,cases))
    audit = Counter()
    for row in conditions:
        for fold in row["folds"]:
            holdout = fold["project"]
            assert holdout not in fold["training_projects"] and holdout not in fold["calibration_projects"]
            for split in ("test","calibration"):
                audit[split+"_portfolios"] += len(fold[split])
                for case in fold[split]:
                    assert (case["project"]==holdout)==(split=="test")
                    for arm in ("full","short"):
                        assert len(case[arm]["checks"])==BUDGET
                        assert case[arm]["requests"]==case["requests"]==case["status_requests"]+BUDGET
                        audit["receipt_and_cost_checked_reads"]+=BUDGET
    sources = {label:{name:digest(assets/path/name) for name in ("protocol.json","scopes.json","results.json","verification.json")}
               for label,path in replay.STUDIES.items()}
    result = {"protocol_sha256":digest(output/"protocol.json"),"sources":sources,"conditions":conditions}
    data = (json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode("utf-8")
    check = {"passed":True,"results_sha256":sha256(data).hexdigest(),**audit}
    return result,data,(json.dumps(check,indent=2)+"\n").encode("utf-8")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--check",action="store_true",help="Regenerate and compare the saved artifacts byte for byte")
    arguments = parser.parse_args()
    result,data,audit = generate(arguments.output)
    for name,body in (("results.json",data),("verification.json",audit)):
        path = arguments.output/name
        if arguments.check:
            assert path.read_bytes()==body,name
        else:
            path.write_bytes(body)
    summary(result)
    print(audit.decode(),end="")
