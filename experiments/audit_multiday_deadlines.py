"""Check collected deadlines, receipt identity, coverage, time, and request totals."""

from collections import Counter, defaultdict
from datetime import timedelta
from math import isclose
from pathlib import Path
import sys

from experiments.audit_prospective_request_cost import receipt
from experiments.collect_expiring_approvals import digest, load
from experiments.fetch_observed_approvals import utc
from experiments.monitor_multiday_deadlines import analysis_inputs, offsets, store
from experiments.score_multiday_deadlines import load_split
from experiments.score_prospective_request_cost import ARMS, CONDITIONS


def timeline(protocol, registry, rounds):
    split = registry["milestone"]["split"]
    project = registry["milestone"]["project"]
    milestone = registry["milestone"]["number"]
    start, cutoff = utc(registry["start"]),utc(registry["cutoff"])
    slots, costs = defaultdict(dict),Counter()
    for row in registry["scopes"]:
        assert row["project"]==project and row["split"]==split
        assert row["slot"] not in slots[row["portfolio"]]
        slots[row["portfolio"]][row["slot"]] = row["number"]
    checks = set()
    for members in slots.values():
        assert list(members)==list(range(len(members)))
        assert protocol["minimum_portfolio_size"]<=len(members)<=protocol["portfolio_size"]
        assert not checks.intersection(members.values())
        checks.update(members.values())
    by_number, by_time = defaultdict(dict),{}
    for row in rounds:
        offset = row["offset"]
        due, limit = start+timedelta(seconds=offset),utc(row["limit"])
        assert utc(row["due"])==due
        assert limit==min(cutoff,due+timedelta(seconds=protocol["poll_timeout_seconds"]))
        observed = set()
        before_review = max((utc(q["received_at"]) for b in row["batches"] if b["kind"]=="status"
                             for q in b["requests"]),default=due)
        for batch in row["batches"]:
            kind, requests, portfolio = batch["kind"],batch["requests"],batch.get("portfolio")
            assert batch["project"]==project and (kind,portfolio) not in observed
            observed.add((kind,portfolio))
            if kind=="status":
                costs[portfolio]+=len(requests)
                allowed = set(slots[portfolio].values())
                assert len(requests)<=2
            else:
                assert kind=="verification_archive" and len(requests)<=1
                assert all(utc(q["started_at"])>=before_review for q in requests)
                allowed = checks
            for request in requests:
                assert due<=utc(request["started_at"])<limit and utc(request["received_at"])>=utc(request["started_at"])
            for number,snap in batch["snapshots"].items():
                number = int(number)
                assert number in allowed and requests[-1]["code"]==200
                seen = requests[-1]["received_at"]
                assert utc(seen)<=limit
                assert not snap["open"] or snap["milestone"]==milestone
                by_time[number,offset,kind] = snap,seen
        for number in checks:
            state,seen = by_time.get((number,offset,"status"),({},None))
            review,found = by_time.get((number,offset,"verification_archive"),({},None))
            by_number[number][offset] = state,review,seen,found
    return slots,costs,by_number


def audit(root, *, output_dir=None):
    output_dir = root if output_dir is None else output_dir
    protocol,signature,manifest,completed = analysis_inputs(root,output_dir)
    results,selection = load(output_dir/"results.json"),load(root/"selection.json")
    assert results["protocol_sha256"]==selection["protocol_sha256"]==completed["protocol_sha256"]==signature
    assert results["selection_sha256"]==digest(root/"selection.json")
    assert results["collection_sha256"]==digest(manifest)
    assert results.get("interim_cutoff")==completed.get("interim_cutoff")
    assert all(completed["inputs"][name]==sha for name,sha in selection["inputs"].items())
    assert len({m["project"] for m in protocol["milestones"]})==len(protocol["milestones"])
    assert sorted(selection["scores"],key=lambda x:(-x["actions"],x["fillers"],x["ticks"]))[0]["ticks"]==selection["selected_ci_delay_ticks"]
    ticks = offsets(protocol)
    actual = Counter()
    for relative,expected in completed["inputs"].items():
        path = root/relative
        assert path.resolve().is_relative_to(root.resolve()) and digest(path)==expected
        if path.name=="enrollment_attempts.json":
            actual["enrollment"] += len(load(path))
        elif path.name.startswith("poll-"):
            for batch in load(path)["batches"]:
                actual[batch["kind"]]+=len(batch["requests"])
    assert actual.total()==completed["requests"]==results["request_count"]<=protocol["collection_request_cap"]
    test = load_split(root,protocol,completed,"test",ticks)
    audited = {p:timeline(protocol,r,rows) for p,(r,rows) in test.items()}
    expected = {(p,port) for p,(slots,_,_) in audited.items() for port in slots}
    n_read = 0
    for condition in CONDITIONS:
        outcome = results["conditions"][condition]
        assert len(expected)==outcome["portfolios"]
        for mode in ("fixed","capped"):
            comparison = outcome[mode]
            assert len(comparison["cases"])==len(expected)
            assert {(case["project"],case["portfolio"]) for case in comparison["cases"]}==expected
            totals = defaultdict(Counter)
            delays = defaultdict(Counter)
            for case in comparison["cases"]:
                p,port = case["project"],case["portfolio"]
                slots,costs,times = audited[p]
                registry = test[p][0]
                start,cutoff = utc(registry["start"]),utc(registry["cutoff"])
                assert case["status_requests"]==costs[port]
                truths = {pr:{tick:receipt(*times[pr][tick],start,cutoff,condition) for tick in ticks}
                          for pr in slots[port].values()}
                onsets = {pr:min(tick for tick in ticks if truth[tick]) for pr,truth in truths.items() if any(truth.values())}
                assert case["eligible"]==len(onsets)
                for arm in ARMS:
                    policy = case["policies"][arm]
                    spent = len(policy["reads"])
                    assert spent==policy["verification_requests"]<=protocol["verification_requests_per_portfolio"]
                    assert mode!="fixed" or spent==protocol["verification_requests_per_portfolio"]
                    selected,verified,first_count,forced = set(),{},0,0
                    previous = -1
                    for check in policy["reads"]:
                        pr,tick = check["number"],check["offset"]
                        assert pr==slots[port][check["slot"]] and pr not in verified
                        assert (pr,tick) not in selected and tick>=previous
                        selected.add((pr,tick))
                        previous = tick
                        state,_,seen,response = times[pr][tick]
                        assert (check["head"],check["status_at"])==(state.get("head"),seen)
                        expected_response = response if seen and response and utc(seen)<=utc(response)<cutoff else None
                        assert check["verification_at"]==expected_response and check["proof"]==truths[pr][tick]
                        if check["filler"]:
                            assert mode=="fixed" and tick==ticks[-1] and not state.get("open") and not check["proof"]
                            forced+=1
                        else:
                            assert state.get("open")
                        if check["proof"]:
                            verified[pr]=tick
                            first_count+=int(tick==onsets[pr])
                    wait = spell = 0
                    for pr,first in onsets.items():
                        tick = verified.get(pr)
                        end = cutoff if tick is None else utc(times[pr][tick][3])
                        wait += (end-utc(times[pr][first][3])).total_seconds()
                        if tick is not None:
                            k = ticks.index(tick)
                            key = times[pr][tick][0]["head"]
                            while k and truths[pr][ticks[k-1]] and times[pr][ticks[k-1]][0]["head"]==key:
                                k-=1
                            spell += (end-utc(times[pr][ticks[k]][3])).total_seconds()
                    assert isclose(wait,policy["deadline_limited_wait_seconds"],abs_tol=0.000001)
                    assert isclose(spell,policy["successful_spell_wait_seconds"],abs_tol=0.000001)
                    assert first_count==policy["actions_at_first_eligibility"]
                    assert len(verified)==policy["actions"] and forced==policy["fillers"]
                    totals[arm].update(actions=len(verified),total_requests=spent+costs[port],
                                       status_requests=costs[port],verification_requests=spent,fillers=forced,
                                       eligible=len(onsets),actions_at_first_eligibility=first_count)
                    delays[arm].update(wait=round(wait,6),spell=round(spell,6))
                    n_read += spent
            for arm,total in totals.items():
                assert total=={key:comparison["totals"][arm][key] for key in total}
                delay = delays[arm]
                expected_wait = round(delay["wait"]/3600/total["eligible"],4) if total["eligible"] else None
                expected_spell = round(delay["spell"]/3600/total["actions"],4) if total["actions"] else None
                assert comparison["totals"][arm]["mean_deadline_limited_wait_hours"]==expected_wait
                assert comparison["totals"][arm]["mean_successful_spell_wait_hours"]==expected_spell
            if mode=="fixed":
                assert len({row["total_requests"] for row in totals.values()})<=1
    report = {"passed":True,"results_sha256":digest(output_dir/"results.json"),"test_portfolios":len(expected),
              "request_ledger":actual,"modeled_reads_checked":n_read}
    store(output_dir/"verification.json",report)
    return report
if __name__=="__main__":
    print(audit(Path(sys.argv[1])))
