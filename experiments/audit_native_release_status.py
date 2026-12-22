"""Reconstruct the native-signal replay's receipt and read accounting."""

from collections import Counter, defaultdict
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path
import sys

from experiments.audit_release_deadline_replay import receipts_by
from experiments.fetch_observed_approvals import save, utc


def audit(root):
    record = (root / "results.json").read_bytes()
    result = json.loads(record)
    for artifact in ("protocol", "scopes", "histories"):
        assert sha256((root / f"{artifact}.json").read_bytes()).hexdigest() == result[f"{artifact}_sha256"]
    protocol = json.loads((root / "protocol.json").read_bytes())
    roster = json.loads((root / "scopes.json").read_bytes())["scopes"]
    histories = {(row["cycle"], row["id"]): row for row in json.loads((root / "histories.json").read_bytes())}
    assert len(roster) == len(histories)
    offsets = protocol["calendar_offsets_hours"]
    valid_hours = {delta - offsets[0]: delta for delta in offsets}
    last_hour = max(valid_hours)
    portfolios = defaultdict(dict)
    for scope in roster:
        if scope["split"] == "test":
            portfolios[scope["cycle"], scope["portfolio"]][scope["id"]] = scope
    missing = {tuple(pair) for pair in result["excluded"]}
    expected = {(cycle, block, feed, cap, arm) for (cycle, block) in portfolios if (cycle, block) not in missing
                for feed in protocol["feeds"] for cap in protocol["read_caps"] for arm in protocol["arms"]}
    found, totals, stats = set(), defaultdict(Counter), Counter()
    for row in result["episodes"]:
        cycle, block, feed, cap, arm = (row[name] for name in ("cycle", "portfolio", "feed", "cap", "arm"))
        key = cycle, block, feed, cap, arm
        assert key in expected and key not in found
        found.add(key)
        cases = portfolios[cycle, block]
        assert len(cases) == protocol["portfolio_size"]
        checked, successes = set(), {}
        status_reads = 0
        for read in row["checks"]:
            target, hour, action = (read[name] for name in ("id", "hour", "read"))
            assert target in cases and target not in successes and (target, hour, action) not in checked
            checked.add((target, hour, action))
            history = histories[cycle, target]
            scope = cases[target]
            checkpoint = utc(scope["deadline"]) + timedelta(hours=valid_hours[hour])
            assert any(utc(event["at"]) <= checkpoint and
                       (event["kind"] == "labeled" or event["kind"] == "vote" and event["value"] > 0)
                       for event in history["events"])
            if action == "status":
                assert feed == "charged" and "passed" not in read and "receipt_events" not in read
                signal = any(event["state"] == "success" and utc(event["at"]) <= checkpoint
                             for event in history["signal_records"])
                assert signal == read["positive"]
                status_reads += 1
            else:
                assert action == "verification"
                proof = receipts_by(row["domain"], history["events"], checkpoint)
                assert bool(proof) == read["passed"]
                if proof:
                    assert len(read["receipt_events"]) == 2 and set(read["receipt_events"]) <= proof
                    successes[target] = hour
            assert arm != "deadline_only" or hour == last_hour
        final_bound = min(cap, sum(bool(receipts_by(row["domain"], histories[cycle, item]["events"],
                                                   utc(scope["deadline"]))) for item, scope in cases.items()))
        measured = {"verified": len(successes), "early": sum(t < last_hour for t in successes.values()),
                    "reads": len(checked), "status_reads": status_reads,
                    "verification_reads": len(checked) - status_reads, "bound": final_bound}
        assert len(checked) <= cap and len(successes) <= final_bound
        assert all(row[field] == value for field, value in measured.items())
        totals[f"{cycle}/{feed}/{cap}/{arm}"].update(measured)
        stats.update(verified=len(successes), reads=len(checked), status_reads=status_reads)
    assert found == expected and totals == result["counts"]
    return {"portfolios": len(portfolios) - len(missing), "episodes": len(found), **stats,
            "outside_scope": 0, "results_sha256": sha256(record).hexdigest()}


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    checked = audit(folder)
    save(folder / "verification.json", checked)
    print(json.dumps(checked, indent=2))
