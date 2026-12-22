"""Verify approval receipts, cohort parity, and request accounting."""

from collections import Counter, defaultdict
from datetime import timedelta
import json
from pathlib import Path
import sys

from experiments.collect_expiring_approvals import digest, load
from experiments.fetch_observed_approvals import save, utc
from experiments.request_cost_replay import ARMS, study_inputs


def audited_receipt(scope, history, hour, age_limit):
    now = utc(scope["origin"]) + timedelta(hours=hour)
    versions = [row for row in history["versions"] if utc(row["at"]) <= now]
    current = max(versions, key=lambda row: (utc(row["at"]), row["id"]), default=None)
    states = [(utc(row["at"]), row["state"]) for row in history["states"] if utc(row["at"]) <= now]
    latest = max((when for when, _ in states), default=None)
    opened = all(state in {"open", "opened", "reopen", "reopened"} for when, state in states if when == latest)
    patch = current["id"] if current else 0
    if not current or not opened:
        return opened, patch, []
    notes = [row for row in history["notes"] if utc(row["at"]) <= now]
    page_size = history.get("review_page_size")
    if page_size:
        notes = sorted(notes, key=lambda row: row["order"])[:page_size]
    notes = sorted(notes, key=lambda row: (utc(row["at"]), row["id"]), reverse=True)[:100]
    withdrawn = set()
    for note in notes:
        at = utc(note["at"])
        if at <= utc(current["at"]) or note["kind"] == "reset":
            break
        if page_size and (not current["head"] or note["head"] != current["head"]):
            continue
        if note.get("dismissed_at") and utc(note["dismissed_at"]) <= now:
            continue
        if note["kind"] == "withdraw":
            withdrawn.add(note["actor"])
        if note["kind"] == "approve" and note["actor"] not in withdrawn:
            if age_limit is None or now-at < timedelta(hours=age_limit):
                return opened, patch, [str(note["id"])]
    return opened, patch, []


def audit(root):
    protocol, registry, histories, signatures = study_inputs(root)
    scored = load(root/"results.json")
    assert scored["inputs_sha256"] == signatures
    checkpoints = protocol["checkpoints_hours"]
    test = defaultdict(dict)
    fit = defaultdict(list)
    for scope in registry["scopes"]:
        key = scope["project"], scope["block"]
        if scope["split"] == "test":
            test[key][scope["id"]] = scope
        else:
            fit[key].append(scope["id"])
    valid_cases = {key for key, trio in test.items() if all("error" not in histories[key[0], iid] for iid in trio)}
    assert scored["test_portfolios"] == len(valid_cases)
    assert scored["fit_portfolios"] == sum(all("error" not in histories[key[0], iid] for iid in trio)
                                           for key, trio in fit.items())
    assert len(scored["excluded_portfolios"]) == len(fit) + len(test) - scored["fit_portfolios"] - len(valid_cases)
    ledger = [*registry["index_requests"], *(request for history in histories.values()
                                              for request in history["requests"])]
    assert Counter(entry["kind"] for entry in ledger) == scored["source_requests"]
    assert len(ledger) == scored["source_request_total"]
    failed_archive_requests = 0
    if (root/"rest_attempts.jsonl").exists():
        with (root/"rest_attempts.jsonl").open(encoding="utf-8") as stream:
            failed_archive_requests = sum(len(json.loads(line)["requests"]) for line in stream)
    assert failed_archive_requests == scored["failed_rest_archive_requests"]
    requests = receipts = closed_requests = 0
    summaries = []
    for validity, age_limit in (("current", None), ("age24", 24)):
        condition = scored["conditions"][validity]
        truth = {(key, iid, hour): audited_receipt(scope, histories[key[0], iid], hour, age_limit)
                 for key in valid_cases for iid, scope in test[key].items() for hour in checkpoints}
        for project, counts in condition["availability"].items():
            cases = [key for key in valid_cases if key[0] == project]
            assert counts["objects"] == sum(len(test[key]) for key in cases)
            assert counts["ever_eligible"] == sum(any(truth[key, iid, h][2] for h in checkpoints)
                                                   for key in cases for iid in test[key])
            assert counts["eligible_checkpoints"] == sum(bool(truth[key, iid, h][2])
                                                         for key in cases for iid in test[key] for h in checkpoints)
        assert {(row["fixed_spend"], row["budget"]) for row in condition["comparisons"]} == {
            (True, 1), (True, 2), (False, 1), (False, 2)
        }
        for row in condition["comparisons"]:
            spent, verified, fallback = Counter(), Counter(), Counter()
            project_counts = defaultdict(Counter)
            budget, fixed = row["budget"], row["fixed_spend"]
            assert len(row["cases"]) == len(valid_cases)
            assert {(case["project"], case["block"]) for case in row["cases"]} == valid_cases
            deltas = {arm: [] for arm in ARMS[1:]}
            for case in row["cases"]:
                key = case["project"], case["block"]
                for arm in ARMS:
                    score = case["policies"][arm]
                    successful, attempted = set(), set()
                    last, closed = checkpoints[0], 0
                    assert score["reads"] == len(score["checks"]) <= budget
                    assert not fixed or score["reads"] == budget
                    for check in score["checks"]:
                        iid, hour = check["id"], check["hour"]
                        assert iid not in successful and hour >= last and (iid, hour) not in attempted
                        opened, patch, receipt = truth[key, iid, hour]
                        assert check["patch"] == patch and check["receipt_events"] == receipt
                        assert check["verified"] == bool(receipt)
                        if not opened:
                            remaining = sorted((scope["slot"], oid) for oid, scope in test[key].items()
                                               if oid not in successful and (oid, hour) not in attempted)
                            assert fixed and hour == checkpoints[-1] and iid == remaining[0][1]
                            assert all(not truth[key, oid, hour][0] for _, oid in remaining)
                            closed += 1
                        assert bool(check.get("closed_fallback")) == (not opened)
                        if receipt:
                            successful.add(iid)
                        attempted.add((iid, hour))
                        last = hour
                    assert score["verified"] == len(successful) and score["closed_reads"] == closed
                    spent[arm] += score["reads"]
                    verified[arm] += len(successful)
                    fallback[arm] += closed
                    project_counts[key[0], arm].update(reads=score["reads"], verified=len(successful), closed_reads=closed)
                for arm in deltas:
                    deltas[arm].append(case["policies"][ARMS[0]]["verified"] - case["policies"][arm]["verified"])
            for arm, label in zip(ARMS[1:], ("forecast_vs_reserve", "forecast_vs_ci")):
                paired = row[label]
                difference = deltas[arm]
                assert paired["delta"] == sum(difference) and paired["ties"] == difference.count(0)
                assert paired["wins"] == sum(value > 0 for value in difference)
                assert paired["losses"] == sum(value < 0 for value in difference)
            for arm in ARMS:
                assert row["totals"][arm] == {"reads": spent[arm], "verified": verified[arm],
                                              "closed_reads": fallback[arm]}
                for project in protocol["projects"]:
                    assert Counter(row["by_project"][project][arm]) == project_counts[project, arm]
            requests += spent.total()
            receipts += verified.total()
            closed_requests += fallback.total()
            summaries.append({"validity": validity, "budget": budget, "fixed_spend": fixed, "totals": row["totals"]})
    assert scored["sparse"] == (sum(row["ever_eligible"] for row in
                                    scored["conditions"]["current"]["availability"].values()) < 24)
    result = {"passed": True, "results_sha256": digest(root/"results.json"), "test_portfolios": len(valid_cases),
              "source_requests": len(ledger), "failed_rest_archive_requests": failed_archive_requests,
              "audited_reads": requests, "audited_receipts": receipts,
              "audited_closed_reads": closed_requests, "summaries": summaries}
    save(root/"verification.json", result)
    return result


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
