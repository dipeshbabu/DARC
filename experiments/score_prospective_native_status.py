"""Score frozen policies on time-censored, prospective status observations."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

from experiments.fetch_observed_approvals import save, utc
from experiments.native_release_status import StatusPlanner, decisions, project_status


CALIBRATION = Path("research_assets/native_release_status_20261211")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def by_scope(row):
    return row["domain"], row["id"]


def proof_snapshot(receipt_type, receipts):
    ordered = sorted(receipts, key=lambda event: (utc(event["at"]), int(event["event"])))
    if receipt_type == "exact_head_review":
        return bool(ordered), [x for x in ordered if x["eligible"]][:1]
    available = {}
    for label in ordered:
        if label["kind"] == "labeled":
            available[label["label"]] = label
        else:
            available.pop(label["label"], None)
    return any(x["kind"] == "labeled" for x in ordered), list(available.values()) if len(available) == 2 else []


def project_case(scope, snapshots, start, times):
    notice = verification = hint = retirement = proof = None
    signals, new_receipts = {}, {}
    for snapshot in snapshots:
        head = snapshot.get("observed_head")
        if head and head != scope["head"]:
            observed = utc(snapshot["head_observed_at"])
            retirement = observed if observed <= times[-1] else None
            break
        if head != scope["head"]:
            continue
        if "status_observed_at" in snapshot:
            observed = utc(snapshot["status_observed_at"])
            for event in snapshot["signals"]:
                if utc(event["at"]) <= observed <= times[-1]:
                    signals.setdefault(event["event"], {**event, "observed_at": observed.isoformat()})
                    if hint is None:
                        hint = observed
        if "receipt_observed_at" in snapshot:
            observed = utc(snapshot["receipt_observed_at"])
            visible = [event for event in snapshot["receipts"] if utc(event["at"]) <= observed <= times[-1]]
            for event in visible:
                if start < utc(event["at"]) and (event.get("eligible") or event.get("kind") == "labeled"):
                    new_receipts.setdefault(event["event"], {**event, "observed_at": observed.isoformat()})
            found, receipt = proof_snapshot(scope["receipt"], visible)
            if notice is None and found:
                notice = observed
            if verification is None and receipt:
                verification = observed
                proof = {"at": max((event["at"] for event in receipt), key=utc),
                         "observed_at": observed.isoformat(), "receipts": receipt, "patch": int(scope["head"],16)}

    def index(stamp):
        return next((i for i, at in enumerate(times) if stamp is not None and stamp <= at), len(times))

    return {**scope, "project": scope["repo"], "notice_bin": index(notice), "receipt_bin": index(verification),
            "signal_bin": index(hint), "retired_bin": index(retirement), "proof": proof,
            "new_approval": bool(proof and utc(proof["at"]) > start), "native_events": list(signals.values()),
            "new_receipts": list(new_receipts.values()),
            "retired_at": retirement.isoformat() if retirement else None}


def frozen_priors():
    identifiers = ("kubernetes-1.38", "nova-hibiscus")
    certified = read(CALIBRATION / "verification.json")
    calibration_results = read(CALIBRATION / "results.json")
    assert certified["results_sha256"] == digest(CALIBRATION / "results.json")
    for artifact in ("protocol", "scopes", "histories"):
        assert digest(CALIBRATION / f"{artifact}.json") == calibration_results[f"{artifact}_sha256"]
    calibration_scopes = read(CALIBRATION / "scopes.json")["scopes"]
    histories = {(r["cycle"], r["id"]): r for r in read(CALIBRATION / "histories.json")}
    offsets = read(CALIBRATION / "protocol.json")["calendar_offsets_hours"]
    cohorts = defaultdict(Counter)
    for scope in calibration_scopes:
        if scope["cycle"] in identifiers:
            c = project_status(scope, histories[scope["cycle"],scope["id"]], offsets)
            cohorts[scope["cycle"]][c["notice_bin"],c["receipt_bin"],c["signal_bin"]] += 1
    return cohorts[identifiers[0]], cohorts[identifiers[0]] + cohorts[identifiers[1]]


def timing(values):
    if not values:
        return {"n": 0}
    ordered = sorted(values)
    return {"n": len(values), "median_seconds": round(median(ordered),4),
            "p95_seconds": round(ordered[(95*len(values)+99)//100-1],4), "max_seconds": round(ordered[-1],4)}


def score(root):
    protocol = read(root/"protocol.json")
    enrollment = read(root/"scopes.json")
    complete = read(root/"collection_complete.json")
    start, cutoff = utc(enrollment["enrolled_at"]), utc(enrollment["cutoff"])
    assert utc(complete["completed_at"]) >= cutoff
    assert complete["scope_sha256"] == digest(root/"scopes.json")
    assert complete["observations_sha256"] == digest(root/"observations.jsonl")
    assert enrollment["protocol_sha256"] == digest(root/"protocol.json") == (root/"protocol.sha256").read_text().strip()
    horizons = protocol["decision_checkpoints_seconds"]
    times = [start + timedelta(seconds=point) for point in horizons]
    assert times[-1] == cutoff
    observations = [json.loads(line) for line in (root/"observations.jsonl").read_text(encoding="utf-8").splitlines()]
    snapshot = defaultdict(list)
    costs, lookups = defaultdict(list), defaultdict(list)
    for row in observations:
        snapshot[by_scope(row)].append(row)
        for payload in row["requests"]:
            costs[row["domain"],payload["kind"]].append(payload)
        for kind in ("status", "receipt"):
            stamp = row.get(f"{kind}_observed_at")
            if stamp and utc(stamp) <= cutoff:
                pages = [request for request in row["requests"] if request["kind"] == kind]
                lookups[row["domain"],kind].append({
                    "pages":len(pages), "bytes":sum(page["bytes"] for page in pages),
                    "seconds":(utc(stamp)-utc(pages[0]["started_at"])).total_seconds(),
                })
    priors = frozen_priors()
    groups, arrival, availability = defaultdict(list), defaultdict(list), defaultdict(Counter)
    events, projected = [], []
    for scope in enrollment["scopes"]:
        case = project_case(scope, snapshot[by_scope(scope)], start, times)
        projected.append(case)
        groups[case["domain"],case["portfolio"]].append(case)
        measure = availability[case["domain"]]
        measure.update(objects=1, any_hint=bool(case["native_events"]), retired=bool(case["retired_at"]),
                       eligible=bool(case["proof"]), new_eligible=case["new_approval"],
                       new_receipt_events=len(case["new_receipts"]),
                       receipt_snapshots=sum('receipt_observed_at' in row for row in snapshot[by_scope(scope)]),
                       status_snapshots=sum('status_observed_at' in row for row in snapshot[by_scope(scope)]))
        for event in case["native_events"]:
            if utc(event["at"]) > start:
                delay = (utc(event["observed_at"]) - utc(event["at"])).total_seconds()
                arrival[case["domain"]].append(delay)
                events.append({"domain":case["domain"], "id": case["id"], **event, "lag_seconds": delay})
        measure.update(objects_with_new_signal=any(utc(e["at"]) > start for e in case["native_events"]))
    episodes, counts = [], defaultdict(Counter)
    for domain in protocol["projects"]:
        planners = {feed: StatusPlanner(horizons, priors[domain!="kubernetes"], feed) for feed in protocol["feeds"]}
        for (project, block), cases in groups.items():
            if project != domain:
                continue
            assert len(cases) == protocol["portfolio_size"]
            by_id = {case["id"]: case for case in cases}
            for feed, planner in planners.items():
                for cap in protocol["read_caps"]:
                    for arm in protocol["arms"]:
                        reads = decisions(cases, planner, arm, cap)
                        passed = [r for r in reads if r.get("passed")]
                        status = sum(r["read"] == "status" for r in reads)
                        summary = {"verified":len(passed), "early":sum(r["hour"]<horizons[-1] for r in passed),
                                   "new_verified":sum(by_id[r["id"]]["new_approval"] for r in passed),
                                   "status_reads":status, "verification_reads":len(reads)-status,
                                   "total_reads":len(reads)}
                        counts[f"{domain}/{feed}/{cap}/{arm}"].update(summary)
                        journal = [{**{k:v for k,v in r.items() if k != "hour"},
                                    "checkpoint_seconds":r["hour"]} for r in reads]
                        episodes.append({"domain":domain, "portfolio":block, "feed":feed, "cap":cap,
                                         "arm":arm, **summary, "checks":journal})
    result = {"protocol_sha256":digest(root/"protocol.json"), "scope_sha256":complete["scope_sha256"],
              "calibration_results_sha256":digest(CALIBRATION/"results.json"),
              "observations_sha256":complete["observations_sha256"], "enrolled_at":start.isoformat(),
              "cutoff":cutoff.isoformat(),"rounds":sorted({row["scheduled_seconds"] for row in observations}),
              "availability":availability,
              "collection_requests":complete["requests"], "collection": {f"{domain}/{kind}":{
                  "requests":len(log),"successes":sum(item.get("code")==200 for item in log),
                  "response_bytes":sum(item.get("bytes",0) for item in log),
                  **timing([item["elapsed_seconds"] for item in log if item.get("code")==200])}
                  for (domain,kind),log in costs.items()},
              "completed_lookups": {f"{domain}/{kind}":{
                  "requests":sum(x["pages"] for x in log), "response_bytes":sum(x["bytes"] for x in log),
                  **timing([x["seconds"] for x in log])}
                  for (domain,kind),log in lookups.items()},
              "positive_status_observation_lag":{domain:timing(arrival[domain]) for domain in protocol["projects"]},
              "new_native_events":events,"projected_scopes":projected,"counts":counts,"episodes":episodes}
    save(root/"results.json",result)
    print("Scored",len(episodes),"episodes after the fixed cutoff.",flush=True)


if __name__ == "__main__":
    score(Path(sys.argv[1]))
