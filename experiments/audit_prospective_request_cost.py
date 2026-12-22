"""Independently check chronology, scope, receipts, and costs in the shadow study."""

from collections import Counter, defaultdict
from datetime import timedelta
import json
from pathlib import Path
import sys

from experiments.collect_expiring_approvals import digest, load
from experiments.expiring_approval_replay import paired_interval
from experiments.fetch_observed_approvals import save, utc
from experiments.score_prospective_request_cost import ARMS, checkpoints, inputs, read_rounds


def receipt(status, evidence, status_at, evidence_at, start, cutoff, condition):
    if not status_at or not evidence_at or not start<=utc(status_at)<=utc(evidence_at)<cutoff:
        return []
    if not (status["open"] and evidence["open"] and evidence["reviews_complete"]):
        return []
    if status["head"]!=evidence["head"] or evidence["ci"]!="SUCCESS":
        return []
    observed = utc(evidence_at)
    for row in sorted(evidence["approvals"],key=lambda r:(utc(r["at"]),r["id"]),reverse=True):
        when = utc(row["at"])
        if row["head"]==status["head"] and observed-timedelta(hours=24)<when<=observed:
            if condition!="new" or start<when:
                return [row["id"]]
    return []


def audit(root):
    protocol, registry, complete = inputs(root)
    report, selection = load(root/"results.json"), load(root/"selection.json")
    assert report["protocol_sha256"]==selection["protocol_sha256"]==complete["protocol_sha256"]
    assert report["scopes_sha256"]==selection["scopes_sha256"]==complete["scopes_sha256"]
    assert report["observation_sha256"]==complete["journal_sha256"]
    assert selection["fit_sha256"]==complete["journal_sha256"]["fit"]
    assert selection["validation_sha256"]==complete["journal_sha256"]["validation"]
    best = sorted(selection["scores"],key=lambda row:(-row["actions"],row["fillers"],row["ticks"]))[0]["ticks"]
    assert report["ci_delay_ticks"]==selection["selected_ticks"]==best
    assert report["selection_sha256"]==digest(root/"selection.json")== (root/"selection.sha256").read_text().strip()
    start, cutoff = utc(registry["start"]),utc(registry["cutoff"])
    assert utc(registry["enrollment_sealed_at"]) < start
    assert len({name for group in protocol["projects"].values() for name in group})==sum(map(len,protocol["projects"].values()))
    scopes = defaultdict(list)
    ids = set()
    for row in registry["scopes"]:
        key = row["split"],row["project"],row["portfolio"]
        ident = row["project"],row["number"]
        assert ident not in ids and row["project"] in protocol["projects"][row["split"]]
        ids.add(ident)
        scopes[key].append(row)
    for members in scopes.values():
        assert [row["slot"] for row in members]==list(range(protocol["portfolio_size"]))
    ticks = checkpoints(protocol)
    ledger = Counter(enrollment=sum("started_at" in row for row in registry["enrollment_requests"]))
    status, proof, statuses_paid = {}, {}, Counter()
    for split in protocol["projects"]:
        for round_data in read_rounds(root,split,complete,ticks):
            tick = round_data["offset"]
            due = start+timedelta(seconds=tick)
            limit = min(cutoff,due+timedelta(seconds=protocol["poll_timeout_seconds"]))
            assert (utc(round_data["due"]),utc(round_data["limit"]))==(due,limit)
            status_end = max((utc(r["received_at"]) for b in round_data["batches"] if b["kind"]=="status"
                              for r in b["requests"]),default=due)
            groups_seen = set()
            for batch in round_data["batches"]:
                project, kind, requests = batch["project"],batch["kind"],batch["requests"]
                portfolio = batch.get("portfolio")
                identifier = kind,project,portfolio
                assert identifier not in groups_seen and project in protocol["projects"][split]
                groups_seen.add(identifier)
                ledger[kind]+=len(requests)
                if kind=="status":
                    allowed = {row["number"] for row in scopes[split,project,portfolio]}
                    assert len(requests)<=2
                    statuses_paid[split,project,portfolio]+=len(requests)
                else:
                    assert kind=="verification_archive" and len(requests)<=1
                    allowed = {row["number"] for col,members in scopes.items() if col[:2]==(split,project) for row in members}
                    assert all(utc(r["started_at"])>=status_end for r in requests)
                for req in requests:
                    assert due<=utc(req["started_at"])<limit and utc(req["received_at"])>=utc(req["started_at"])
                for number, snapshot in batch["snapshots"].items():
                    assert int(number) in allowed and requests[-1]["code"]==200
                    seen = requests[-1]["received_at"]
                    assert due<=utc(seen)<=limit
                    evidence_key = split,project,int(number),tick
                    index = status if kind=="status" else proof
                    assert evidence_key not in index
                    index[evidence_key] = snapshot,seen
    assert ledger.total()==complete["physical_requests"]==report["physical_requests"]
    assert ledger.total()<=protocol["collection_request_cap"]

    candidate_cases = {(project,portfolio):members for (split,project,portfolio),members in scopes.items() if split=="test"}
    details = {}
    for condition in ("new","all"):
        condition_row = report["results"][condition]
        assert condition_row["portfolios"]==len(candidate_cases)
        verified = {}
        for (project,portfolio),members in candidate_cases.items():
            for row in members:
                for offset in ticks:
                    key = "test",project,row["number"],offset
                    state, state_at = status.get(key,({},None))
                    review, review_at = proof.get(key,({},None))
                    verified[project,row["number"],offset] = receipt(state,review,state_at,review_at,start,cutoff,condition)
        for project, availability in condition_row["availability"].items():
            assert availability["eligible"]==sum(
                any(verified[project,row["number"],t] for t in ticks) for (name,_),members in candidate_cases.items()
                if name==project for row in members)
        details[condition] = {}
        for mode in ("fixed","capped"):
            result = condition_row[mode]
            assert { (row["project"],row["portfolio"]) for row in result["cases"] }==candidate_cases.keys()
            assert len(result["cases"])==len(candidate_cases)
            counts = defaultdict(Counter)
            by_project = defaultdict(lambda:defaultdict(Counter))
            deltas = {arm:defaultdict(list) for arm in ARMS[1:]}
            time_counts = {arm:Counter() for arm in ARMS}
            appearances = Counter()
            for case in result["cases"]:
                project, portfolio = case["project"],case["portfolio"]
                paid = statuses_paid["test",project,portfolio]
                assert paid==case["status_requests"]
                membership = {row["slot"]:row["number"] for row in candidate_cases[project,portfolio]}
                for arm in ARMS:
                    score = case["policies"][arm]
                    attempts, successful, forced = set(),set(),0
                    before = -1
                    assert len(score["reads"])==score["verification_requests"]<=protocol["verification_requests_per_portfolio"]
                    assert mode!="fixed" or len(score["reads"])==protocol["verification_requests_per_portfolio"]
                    for check in score["reads"]:
                        number,offset = check["number"],check["offset"]
                        state,state_at = status.get(("test",project,number,offset),({},None))
                        _,review_at = proof.get(("test",project,number,offset),({},None))
                        assert number==membership[check["slot"]] and number not in successful
                        assert offset in ticks and offset>=before and (offset,number) not in attempts
                        assert check["status_at"]==state_at and check["head"]==state.get("head")
                        expected_review_at = None
                        if state_at and review_at and utc(state_at)<=utc(review_at)<cutoff:
                            expected_review_at = review_at
                        assert check["verification_at"]==expected_review_at
                        assert check["proof"]==verified[project,number,offset]
                        if check["filler"]:
                            assert mode=="fixed" and offset==ticks[-1] and not check["proof"]
                            remaining = [(slot,other) for slot,other in membership.items() if other not in successful
                                         and (offset,other) not in attempts]
                            assert check["slot"]==min(remaining)[0]
                            assert all(not status.get(("test",project,x,offset),({},None))[0].get("open") for _,x in remaining)
                            forced+=1
                        else:
                            assert state.get("open")
                        if check["proof"]:
                            successful.add(number)
                            time_counts[arm][str(offset)]+=1
                            appearances[project,portfolio,number]+=1
                        attempts.add((offset,number))
                        before = offset
                    assert score["actions"]==len(successful) and score["fillers"]==forced
                    row_totals = {"actions":len(successful),"status_requests":paid,"verification_requests":len(attempts),
                                  "fillers":forced,"total_requests":paid+len(attempts)}
                    counts[arm].update(row_totals)
                    by_project[project][arm].update(row_totals)
                for arm in ARMS[1:]:
                    deltas[arm][project].append(case["policies"][ARMS[0]]["actions"]-case["policies"][arm]["actions"])
            assert counts==result["totals"] and by_project==result["by_project"]
            assert time_counts==result["actions_by_checkpoint"]
            assert result["common_actions"]==sum(value==len(ARMS) for value in appearances.values())
            assert mode!="fixed" or len({row["total_requests"] for row in counts.values()})<=1
            for arm, groups in deltas.items():
                changes = [n for values in groups.values() for n in values]
                assert result["paired"][arm]=={"difference":sum(changes),"wins":sum(n>0 for n in changes),
                    "ties":changes.count(0),"losses":sum(n<0 for n in changes),
                    "mean_difference_interval":paired_interval(groups,4000,316),
                    "leave_one_project_out":{project:sum(changes)-sum(values) for project,values in groups.items()}}
            details[condition][mode] = {"totals":counts,"actions_by_checkpoint":time_counts,
                                        "common_actions":result["common_actions"]}
    verified_report = {"passed":True,"results_sha256":digest(root/"results.json"),"physical_request_ledger":ledger,
                       "test_portfolios":len(candidate_cases),"verified_accounting":details}
    save(root/"verification.json",verified_report)
    return verified_report


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
