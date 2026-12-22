"""Audit the prospective delay accounting and the shadow read budgets."""

from collections import Counter, defaultdict
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path
import sys

from experiments.fetch_observed_approvals import save, utc


def audit(root):
    result = json.loads((root/"results.json").read_bytes())
    study = json.loads((root/"scopes.json").read_bytes())
    protocol = json.loads((root/"protocol.json").read_bytes())
    for file, field in (("protocol.json", "protocol_sha256"), ("scopes.json", "scope_sha256"),
                        ("observations.jsonl", "observations_sha256")):
        assert sha256((root/file).read_bytes()).hexdigest() == result[field]
    events = [json.loads(line) for line in (root/"observations.jsonl").read_text(encoding="utf-8").splitlines()]
    start, cutoff = utc(study["enrolled_at"]), utc(study["cutoff"])
    assert int((cutoff-start).total_seconds()) == protocol["observation_seconds"]
    scopes = {(s["domain"], s["id"]):s for s in study["scopes"]}
    pools = defaultdict(dict)
    for (domain, item), scope in scopes.items():
        pools[domain,scope["portfolio"]][item] = scope
    observed = defaultdict(list)
    successful_receipts, statuses, requests = defaultdict(list), defaultdict(dict), Counter()
    lookups, pages = Counter(), Counter()
    request_total = len(study["enrollment_requests"])
    for row in events:
        key = row["domain"],row["id"]
        scope = scopes[key]
        observed[key].append(row)
        for request in row["requests"]:
            assert start <= utc(request["started_at"]) <= utc(request["received_at"])
            request_total += 1
            requests[row["domain"],request["kind"]] += 1
        for kind in ("status", "receipt"):
            stamp = row.get(f"{kind}_observed_at")
            if stamp and utc(stamp) <= cutoff:
                by_kind = [request for request in row["requests"] if request["kind"] == kind]
                assert by_kind and all(request.get("code") == 200 for request in by_kind)
                lookups[row["domain"],kind] += 1
                pages[row["domain"],kind] += len(by_kind)
        if row.get("observed_head") != scope["head"]:
            assert not row.get("signals") and not row.get("receipts")
            continue
        signal_at = row.get("status_observed_at")
        if signal_at and utc(signal_at) <= cutoff:
            for signal in row["signals"]:
                if utc(signal["at"]) <= utc(signal_at):
                    statuses[key].setdefault(signal["event"], (signal["at"], signal_at))
        receipt_at = row.get("receipt_observed_at")
        if receipt_at and utc(receipt_at) <= cutoff:
            raw = sorted((event for event in row["receipts"] if utc(event["at"]) <= utc(receipt_at)),
                         key=lambda event:(utc(event["at"]),int(event["event"])))
            if scope["receipt"] == "exact_head_review":
                proof = [x for x in raw if x["eligible"]][:1]
            else:
                labels = {}
                for r in raw:
                    if r["kind"] == "labeled":
                        labels[r["label"]] = r
                    else:
                        labels.pop(r["label"],None)
                proof = list(labels.values()) if set(labels)=={"lgtm","approved"} else []
            if proof:
                successful_receipts[key].append((utc(receipt_at),{r["event"] for r in proof},max(utc(r["at"]) for r in proof)))
    assert request_total == result["collection_requests"] <= protocol["max_collection_requests"]
    assert all(result["collection"][f"{domain}/{kind}"]["requests"] == count
               for (domain,kind),count in requests.items())
    assert all(result["completed_lookups"][f"{domain}/{kind}"]["n"] == count
               and result["completed_lookups"][f"{domain}/{kind}"]["requests"] == pages[domain,kind]
               for (domain,kind),count in lookups.items())
    all_new={(domain, item, event):(at, observed_at) for (domain,item), signals in statuses.items()
             for event,(at,observed_at) in signals.items() if utc(at)>start}
    assert {(r["domain"],r["id"],r["event"]):(r["at"],r["observed_at"]) for r in result["new_native_events"]} == all_new
    for r in result["new_native_events"]:
        assert r["lag_seconds"] == (utc(r["observed_at"])-utc(r["at"])).total_seconds() >= 0

    expected = {(domain, block, feed, cap, arm) for domain,block in pools for feed in protocol["feeds"]
                for cap in protocol["read_caps"] for arm in protocol["arms"]}
    seen, totals, audit_totals = set(), defaultdict(Counter), Counter()
    for episode in result["episodes"]:
        domain, block, feed, cap, arm = (episode[k] for k in ("domain","portfolio","feed","cap","arm"))
        key = domain,block,feed,cap,arm
        assert key in expected and key not in seen
        seen.add(key)
        seen_reads, successes, charged, fresh = set(), {}, 0, 0
        for r in episode["checks"]:
            item, second, action = r["id"],r["checkpoint_seconds"],r["read"]
            assert item in pools[domain,block] and item not in successes and (item,second,action) not in seen_reads
            assert second in protocol["decision_checkpoints_seconds"]
            seen_reads.add((item,second,action))
            checkpoint = start + timedelta(seconds=second)
            scope = scopes[domain,item]
            assert all(row.get("observed_head") == scope["head"] for row in observed[domain,item]
                       if 'head_observed_at' in row and utc(row["head_observed_at"])<=checkpoint)
            if action == "status":
                assert feed=="charged" and 'passed' not in r
                assert r["positive"]==any(utc(at)<=checkpoint for _,at in statuses[domain,item].values())
                charged += 1
            else:
                assert action == "verification"
                proof = next((entry for entry in successful_receipts[domain,item] if entry[0]<=checkpoint), None)
                assert bool(proof) == r["passed"]
                if proof:
                    assert set(r["receipt_events"])==proof[1]
                    successes[item]=second
                    fresh += proof[2]>start
            assert arm != "deadline_only" or checkpoint == cutoff
        row = {"verified": len(successes), "early":sum(second<protocol["observation_seconds"] for second in successes.values()),
               "new_verified":fresh, "status_reads":charged, "verification_reads":len(seen_reads)-charged,
               "total_reads":len(seen_reads)}
        assert row["total_reads"] <= cap and all(episode[field]==value for field,value in row.items())
        totals[f"{domain}/{feed}/{cap}/{arm}"].update(row)
        audit_totals.update(attestations=row["verified"], shadow_reads=row["total_reads"], status_reads=charged)
    assert seen == expected and totals == result["counts"]
    return {"projects":len(protocol["projects"]),"portfolios":len(pools),"episodes":len(seen),
            "collection_requests":request_total,"new_native_events":len(all_new),
            **audit_totals,"outside_scope":0,"results_sha256":sha256((root/"results.json").read_bytes()).hexdigest()}


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    result = audit(directory)
    save(directory/"verification.json",result)
    print(json.dumps(result,indent=2))
