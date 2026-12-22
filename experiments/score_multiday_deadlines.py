"""Compare the frozen shadow policies at published milestone deadlines."""

import json
from pathlib import Path
import sys

from experiments.collect_expiring_approvals import digest, load
from experiments.fetch_observed_approvals import utc
from experiments.monitor_multiday_deadlines import analysis_inputs, cycle_path, offsets, poll_path, store, window
from experiments.score_prospective_request_cost import ARMS, CONDITIONS, DELAYS, availability, compare, fit_model, reconstruct, replay


def frozen_input(root, path, completed):
    assert digest(path)==completed["inputs"][path.relative_to(root).as_posix()]
    return load(path)


def load_split(root, protocol, completed, split, ticks):
    data = {}
    for milestone in protocol["milestones"]:
        if milestone["split"]!=split:
            continue
        project = milestone["project"]
        path = cycle_path(root,milestone)
        registry = frozen_input(root,path/"roster.json",completed)
        assert registry["milestone"]==milestone and registry["protocol_sha256"]==completed["protocol_sha256"]
        assert digest(path/"roster.json")== (path/"roster.sha256").read_text().strip()
        assert (utc(registry["start"]),utc(registry["cutoff"]))==window(protocol,milestone)
        rounds = [frozen_input(root,poll_path(path,tick),completed) for tick in ticks] if registry["scopes"] else []
        assert not rounds or tuple(row["offset"] for row in rounds)==ticks
        data[project] = registry,rounds
    return data


def portfolios(data, split, ticks, condition):
    sets = []
    for registry,rounds in data.values():
        sets.extend(reconstruct(rounds,registry,split,ticks,condition))
    return sets


def calibration(root, protocol, completed, ticks):
    fit = load_split(root,protocol,completed,"fit",ticks)
    validation = load_split(root,protocol,completed,"validation",ticks)
    fitted_cases = portfolios(fit,"fit",ticks,"new")
    validation_cases = portfolios(validation,"validation",ticks,"new")
    model = fit_model(fitted_cases)
    budget = protocol["verification_requests_per_portfolio"]
    scores = []
    for delay in DELAYS:
        rows = [replay(members,ticks,model,"ci_delay",delay,budget,exact=True) for _,members,_ in validation_cases]
        scores.append({"ticks":delay,"actions":sum(row["actions"] for row in rows),"fillers":sum(row["fillers"] for row in rows)})
    winner = max(scores,key=lambda item:(item["actions"],-item["fillers"],-item["ticks"]))["ticks"]
    fit_projects = sum(bool(row[0]["scopes"]) for row in fit.values())
    validation_projects = sum(bool(row[0]["scopes"]) for row in validation.values())
    calibration_dirs = {cycle_path(root,m).relative_to(root).as_posix() for m in protocol["milestones"] if m["split"]!="test"}
    calibration_inputs = {name:checksum for name,checksum in completed["inputs"].items()
                          if name.rsplit("/",1)[0] in calibration_dirs}
    record = {"protocol_sha256":completed["protocol_sha256"],"selected_ci_delay_ticks":winner,"scores":scores,
              "inputs":calibration_inputs,
              "fit_projects":fit_projects,"validation_projects":validation_projects,
              "fit_portfolios":len(fitted_cases),"validation_portfolios":len(validation_cases),
              "fit_eligible":sum(any(frame.proof for frame in frames) for _,members,_ in fitted_cases for _,frames,_ in members),
              "validation_eligible":sum(any(frame.proof for frame in frames) for _,members,_ in validation_cases for _,frames,_ in members)}
    destination = root/"selection.json"
    if destination.exists():
        assert load(destination)==record
    else:
        store(destination,record)
    return fit,winner


def project_metadata(data):
    projects = {}
    for project,(registry,rounds) in data.items():
        reported_due = {m["dueOn"] for row in rounds for batch in row["batches"]
                        if (m:=batch.get("milestone_metadata")) is not None}
        expected_due = utc(registry["cutoff"])
        observed_change = any(due is None or utc(due)!=expected_due for due in reported_due)
        projects[project] = {"milestone":registry["milestone"],"enrolled":len(registry["scopes"]),"exclusion":registry.get("reason"),
                             "observed_due_change":observed_change,"reported_due":sorted(reported_due,key=str),
                             "polls_with_status":sum(any(b["kind"]=="status" and b["snapshots"] for b in row["batches"]) for row in rounds)}
    return projects


def delay_measurement(comparison, sets, data, ticks):
    """Count wait from first observed eligibility, with misses censored at deadline."""
    indexed = {key:members for key,members,_ in sets}
    index = {offset:i for i,offset in enumerate(ticks)}
    for case in comparison["cases"]:
        project, key = case["project"],(case["project"],case["portfolio"])
        cutoff = utc(data[project][0]["cutoff"])
        eligible = {}
        for slot,(_,frames,context) in enumerate(indexed[key]):
            first = next((i for i,frame in enumerate(frames) if frame.proof),None)
            if first is not None:
                eligible[slot] = first,utc(context[first]["verification_at"])
        case["eligible"] = len(eligible)
        for result in case["policies"].values():
            found = {read["slot"]:read for read in result["reads"] if read["proof"]}
            wait = spell = firsts = 0
            for slot,(first,observed) in eligible.items():
                read = found.get(slot)
                if read is None:
                    wait += (cutoff-observed).total_seconds()
                    continue
                when, i = utc(read["verification_at"]),index[read["offset"]]
                assert i>=first and when>=observed
                wait += (when-observed).total_seconds()
                firsts += int(i==first)
                _,frames,context = indexed[key][slot]
                onset = i
                while onset and frames[onset-1].proof and frames[onset-1].patch==frames[i].patch:
                    onset -= 1
                spell += (when-utc(context[onset]["verification_at"])).total_seconds()
            result["deadline_limited_wait_seconds"] = round(wait,6)
            result["successful_spell_wait_seconds"] = round(spell,6)
            result["actions_at_first_eligibility"] = firsts
    for arm, total in comparison["totals"].items():
        comparison["totals"][arm] = {**total,**summarize_delay(comparison["cases"],arm)}
    for project, counts in comparison["by_project"].items():
        cases = [case for case in comparison["cases"] if case["project"]==project]
        for arm,total in counts.items():
            counts[arm] = {**total,**summarize_delay(cases,arm)}


def summarize_delay(cases, arm):
    eligible = sum(case["eligible"] for case in cases)
    scores = [case["policies"][arm] for case in cases]
    actions = sum(score["actions"] for score in scores)
    wait = sum(score["deadline_limited_wait_seconds"] for score in scores)
    spell = sum(score["successful_spell_wait_seconds"] for score in scores)
    return {"eligible":eligible,"mean_deadline_limited_wait_hours":round(wait/3600/eligible,4) if eligible else None,
            "mean_successful_spell_wait_hours":round(spell/3600/actions,4) if actions else None,
            "actions_at_first_eligibility":sum(score["actions_at_first_eligibility"] for score in scores)}


def score(root, *, output_dir=None):
    output_dir = root if output_dir is None else output_dir
    protocol,signature,manifest,completed = analysis_inputs(root,output_dir)
    ticks = offsets(protocol)
    fit,delay = calibration(root,protocol,completed,ticks)
    test = load_split(root,protocol,completed,"test",ticks)
    metadata = project_metadata(test)
    output = {"protocol_sha256":signature,"collection_sha256":digest(manifest),
              "selection_sha256":digest(root/"selection.json"),"request_count":completed["requests"],
              "projects":metadata,"conditions":{}}
    budget = protocol["verification_requests_per_portfolio"]
    for condition in CONDITIONS:
        fit_cases = portfolios(fit,"fit",ticks,condition)
        test_cases = portfolios(test,"test",ticks,condition)
        model = fit_model(fit_cases)
        available = {}
        for project,(registry,_) in test.items():
            subset = [case for case in test_cases if case[0][0]==project]
            available.update(availability(subset,utc(registry["start"])))
        outcome = {"availability":available,"portfolios":len(test_cases)}
        for name,exact in (("fixed",True),("capped",False)):
            comparison = compare(test_cases,model,ticks,delay,budget,exact)
            if output_dir!=root:
                for paired in comparison["paired"].values():
                    paired.pop("mean_difference_interval",None)
            delay_measurement(comparison,test_cases,test,ticks)
            stayed = [case for case in comparison["cases"] if not metadata[case["project"]]["observed_due_change"]]
            comparison["without_observed_due_changes"] = {
                arm:{"actions":sum(case["policies"][arm]["actions"] for case in stayed),**summarize_delay(stayed,arm)}
                for arm in ARMS
            }
            outcome[name] = comparison
        output["conditions"][condition] = outcome
    output["sparse_primary"] = sum(row.get("eligible",0) for row in output["conditions"]["new"]["availability"].values())<24
    if output_dir!=root:
        output.update(interim_cutoff=completed["interim_cutoff"],analysis="descriptive interim report")
    store(output_dir/"results.json",output)
    return output


if __name__=="__main__":
    output=score(Path(sys.argv[1]))
    print(json.dumps({condition:row["fixed"]["totals"] for condition,row in output["conditions"].items()},indent=2))
