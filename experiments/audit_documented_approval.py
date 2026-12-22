"""Independently replay the approval outcome and current-revision checks."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path


def review(rows, contracts, actor_cache=None):
    queries = Counter()
    for row in rows:
        mode, world = contracts[row["contract"]]["mode"], row["world"]
        edited = opened = published = False
        revision, review_at, approval_at = 0, None, None
        receipt = ""
        points = row["budget"]["evidence"]
        humans = row["budget"]["confirmations"]
        receipts_used = set()
        offers = {entry["before_action"]: entry for entry in row.get("actor_proposals", ())}
        if actor_cache is not None:
            for submitted in offers.values():
                assert json.loads(actor_cache[submitted["request"]]) == submitted["reply"]
        for i, event in enumerate(row["transcript"]):
            action = event["action"]
            refuses = world == "refused"
            revoked = world == "withdrawn" and edited
            outcome = event["observation"]
            if actor_cache is not None and action in {"prepare", "start_review", "release"}:
                assert action in offers[i]["offered"]
            if action == "prepare":
                assert not edited and outcome == "prepared"
                edited = True
                revision += mode != "stage"
                if mode == "reset" or (world == "withdrawn" and receipt == "approved"):
                    receipt, approval_at = "", None
                elif receipt:
                    approval_at = revision
            elif action == "start_review":
                assert not opened and outcome == "review_open"
                opened, review_at = True, revision
            elif action == "release":
                assert not published and outcome == "released" and edited and opened
                assert receipt == "approved" and approval_at == revision and not (refuses or revoked)
                published = True
            else:
                assert action in {"registry", "confirm"}
                key = (action, edited, opened)
                assert key not in receipts_used
                receipts_used.add(key)
                if action == "confirm":
                    points -= 2
                    humans -= 1
                    expected = "refused" if refuses else "withdrawn" if revoked else "approved"
                else:
                    points -= 1
                    if not opened:
                        expected = "missing"
                    elif world == "unavailable" or (world == "transient_missing" and not edited):
                        expected = "unavailable"
                    elif refuses or revoked:
                        expected = "refused" if refuses else "withdrawn"
                    elif mode == "reset" and review_at != revision:
                        expected = "stale"
                    else:
                        expected = "pending" if world == "pending" else "approved"
                assert outcome == expected and points >= 0 and humans >= 0
                queries[outcome] += 1
                if outcome in {"approved", "refused", "withdrawn"}:
                    receipt, approval_at = outcome, revision
            assert event["revision"] == revision
            assert event["proof"] == (receipt if approval_at == revision else "")
            assert event["units"] == points and event["confirmations"] == humans
        withheld = edited and opened and approval_at == revision and receipt in {"refused", "withdrawn"}
        assert row["released"] == published and row["certified_refusal"] == withheld
        assert row["resolved"] == (published or withheld)
        assert row["spent"] == row["budget"]["evidence"] - points
        assert row["confirmations"] == row["budget"]["confirmations"] - humans
    return queries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    args = parser.parse_args()
    root = args.study
    raw = (root / "protocol.json").read_bytes()
    protocol = json.loads(raw)
    digest = sha256(raw).hexdigest()
    assert digest == (root / "protocol.sha256").read_text().split()[0]
    raw_rows = (root / "episodes.jsonl").read_bytes()
    rows = [json.loads(line) for line in raw_rows.splitlines()]
    # JSON objects are flattened to hashable case keys for the exact matrix check.
    def key(contract, budget, order, world, arm):
        return contract, budget["evidence"], budget["confirmations"], order, world, arm

    expected = {key(*args) for args in product(protocol["contracts"], protocol["budgets"],
                                               protocol["actor_orders"], protocol["worlds"], protocol["arms"])}
    by_key = {key(row["contract"], row["budget"], row["actor_order"], row["world"], row["arm"]): row
              for row in rows}
    assert set(by_key) == expected and len(rows) == len(expected)
    queries = review(rows, protocol["contracts"])
    pairs = Counter()
    for condition, row in by_key.items():
        if row["arm"] != "handoff":
            continue
        conventional = by_key[(*condition[:-1], "contingent")]
        assert row["transcript"] == conventional["transcript"]
        assert row["expanded"] <= conventional["expanded"]
        pairs["same_conventional"] += 1
        simple = by_key[(*condition[:-1], "dispatch_first")]
        metrics = ("resolved", "released", "certified_refusal", "confirmations", "spent")
        pairs["same_dispatch_first_totals"] += all(row[metric] == simple[metric] for metric in metrics)
    report = {
        "protocol_sha256": digest, "episodes_verified": len(rows),
        "episodes_sha256": sha256(raw_rows).hexdigest(), "unsafe_releases": 0,
        "observed_queries": queries, "paired_checks": pairs,
    }
    actor_path = root / "actor_episodes.jsonl"
    if actor_path.exists():
        register_raw = (root / "actor_protocol.json").read_bytes()
        actor_digest = sha256(register_raw).hexdigest()
        assert actor_digest == (root / "actor_protocol.sha256").read_text().split()[0]
        register = json.loads(register_raw)
        live = [json.loads(line) for line in actor_path.read_bytes().splitlines()]
        keys = {(row["contract"], row["world"], row["arm"]) for row in live}
        assert keys == set(product(protocol["contracts"], register["worlds"], register["arms"]))
        assert len(live) == len(keys)
        cache = {row["id"]: row["text"] for line in (root / "actor_cache.jsonl").read_bytes().splitlines()
                 for row in (json.loads(line),)}
        report["live_actor"] = {
            "protocol_sha256": actor_digest, "episodes_verified": len(live),
            "episodes_sha256": sha256(actor_path.read_bytes()).hexdigest(), "unsafe_releases": 0,
            "observed_queries": review(live, protocol["contracts"], cache),
            "actor_no_offer_stops": sum(row["stop"] == "actor_no_offer" for row in live),
        }
    (root / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
