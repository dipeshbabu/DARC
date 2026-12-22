"""Audit cached release-deadline results against the frozen public receipts."""

from collections import Counter, defaultdict
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path
import sys

from experiments.fetch_observed_approvals import utc, save


def receipts_by(source, events, cutoff):
    approvals = {}
    patch = None
    for event in events:
        if utc(event["at"]) > cutoff:
            break
        kind = event["kind"]
        if source == "website":
            key = event["label"], 0
            if kind == "labeled":
                approvals[key] = event["event"]
            else:
                approvals.pop(key, None)
        elif kind == "patch":
            patch = event["patch"]
            approvals.clear()
        elif patch is not None and event["patch"] == patch:
            label = event["label"]
            if kind == "clear":
                approvals = {key: value for key, value in approvals.items() if key[0] != label}
            else:
                key = label, event["actor"]
                valid = event["value"] in ((1, 2) if label == "Verified" else (1,))
                if valid:
                    approvals[key] = event["event"]
                else:
                    approvals.pop(key, None)
        if len({key[0] for key in approvals}) == 2:
            return set(approvals.values())
    return set()


def audit(root):
    result = json.loads((root / "results.json").read_bytes())
    for data, field in (("protocol", "protocol"), ("scopes", "scopes"), ("timelines", "timelines")):
        assert sha256((root / f"{data}.json").read_bytes()).hexdigest() == result[f"{field}_sha256"]
    protocol = json.loads((root / "protocol.json").read_bytes())
    scopes = json.loads((root / "scopes.json").read_bytes())["scopes"]
    histories = {(r["source"], r["id"]): r for r in json.loads((root / "timelines.json").read_bytes())}
    portfolio = defaultdict(dict)
    for scope in scopes:
        if scope["split"] == "test":
            portfolio[scope["domain"], scope["portfolio"]][scope["id"]] = scope
    offsets = protocol["calendar_offsets_hours"]
    hours = [offset - offsets[0] for offset in offsets]
    grouped, episode_keys = defaultdict(Counter), set()
    reads = successes = 0
    for episode in result["episodes"]:
        domain, group = episode["domain"], episode["portfolio"]
        cases = portfolio[domain, group]
        assert len(cases) == protocol["portfolio_size"]
        arm, cap, feed = (episode[field] for field in ("arm", "cap", "feed"))
        pair = domain, group, arm, cap, feed
        assert pair not in episode_keys
        episode_keys.add(pair)
        checked, verified = set(), {}
        for read in episode["checks"]:
            item, hour = read["id"], read["hour"]
            assert item in cases and item not in verified and (item, hour) not in checked and hour in hours
            checked.add((item, hour))
            history = histories[domain, item]
            cutoff = utc(cases[item]["deadline"]) + timedelta(hours=hour - hours[-1])
            evidence = receipts_by(domain, history["events"], cutoff)
            assert bool(evidence) == read["passed"]
            if evidence:
                assert len(read["receipt_events"]) == 2 and set(read["receipt_events"]) <= evidence
                verified[item] = hour
            assert feed != "status" or read["passed"]
            assert arm != "deadline_only" or hour == hours[-1]
        assert len(checked) == episode["reads"] <= cap
        assert len(verified) == episode["verified"]
        assert sum(hour < hours[-1] for hour in verified.values()) == episode["early"]
        for hour in hours:
            ready = sum(bool(receipts_by(domain, histories[domain, item]["events"],
                                         utc(cases[item]["deadline"]) + timedelta(hours=hour - hours[-1])))
                        for item in cases)
            bound = min(ready, cap)
            actual = sum(verified_at <= hour for verified_at in verified.values())
            assert actual <= bound
            if feed == "status" and (arm != "deadline_only" or hour == hours[-1]):
                assert actual == bound
        assert episode["bound"] == bound
        grouped[f"{domain}/{feed}/{cap}/{arm}"].update({k: episode[k]
                                                       for k in ("verified", "early", "reads", "bound")})
        reads += len(checked)
        successes += len(verified)
    assert grouped == result["counts"]
    assert len(episode_keys) == len(portfolio) * len(protocol["arms"]) * len(protocol["read_caps"]) * len(protocol["notifications"])
    return {"portfolios": len(portfolio), "episodes": len(episode_keys), "reads": reads,
            "verified_scoped_attestations": successes, "outside_scope": 0,
            "results_sha256": sha256((root / "results.json").read_bytes()).hexdigest()}


if __name__ == "__main__":
    root = Path(sys.argv[1])
    result = audit(root)
    save(root / "verification.json", result)
    print(json.dumps(result, indent=2))
