"""Independently check cutoff, receipt scope, budget and arms from archived records."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import timedelta
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from experiments.fetch_observed_approvals import save, utc


def audit(root):
    protocol_bytes, roster = (root / "protocol.json").read_bytes(), (root / "scopes.json").read_bytes()
    protocol, manifest = json.loads(protocol_bytes), json.loads(roster)
    protocol_digest, scope_digest = sha256(protocol_bytes).hexdigest(), sha256(roster).hexdigest()
    assert protocol_digest == (root / "protocol.sha256").read_text().strip() == manifest["protocol_sha256"]
    assert scope_digest == (root / "scopes.sha256").read_text().strip()
    native = (root / "reviews.json").read_bytes()
    histories = {(item["domain"], item["id"]): item for item in json.loads(native)}
    registered = {(item["domain"], item["id"]): item for item in manifest["scopes"]}
    assert set(histories) == set(registered)
    results = json.loads((root / "results.json").read_bytes())
    assert results["review_history_sha256"] == sha256(native).hexdigest()
    pair_records = json.loads((root / "pairs.json").read_bytes())
    pairs = {(item["domain"], item["pair"]): item for item in pair_records if item["split"] == "test"}
    hours = protocol["checkpoint_hours"]
    prepared = {}
    for key, pair in pairs.items():
        scopes = [registered[pair["domain"], case["id"]] for case in pair["cases"]]
        born = max(utc(item["created_at"]) for item in scopes)
        assert utc(pair["origin"]) == born and all(scope["pair"] == pair["pair"] for scope in scopes)
        observed = {}
        for scope in scopes:
            timeline = histories[pair["domain"], scope["id"]]
            assert timeline["source_hashes"]
            events = []
            for event in timeline["events"]:
                at = utc(event["submitted_at"])
                allowed = (event["state"] == "APPROVED" and event["revision"] == scope["revision"]
                           and event["human"] and event["association"] in ("MEMBER", "COLLABORATOR", "OWNER"))
                events.append((at, event["review_id"], allowed))
            observed[scope["id"]] = scope, sorted(events)
        prepared[key] = born, observed
    episodes_bytes = (root / "episodes.jsonl").read_bytes()
    rows = [json.loads(line) for line in episodes_bytes.splitlines()]
    labels = {(row["domain"], row["pair"], row["mode"], row["arm"], row["cap"]) for row in rows}
    expected = {(*key, mode, arm, cap) for key, mode, arm, cap in product(
        pairs, protocol["notification_modes"], protocol["arms"], protocol["read_caps"])}
    assert labels == expected and len(rows) == len(labels) == results["episodes"]

    verified, checked, rich_optima = 0, 0, 0
    aggregates = Counter()
    for row in rows:
        origin, cases = prepared[row["domain"], row["pair"]]
        done, reads = set(), set()
        previous = 0
        assert len(row["checks"]) <= row["cap"]
        for event in row["checks"]:
            case, hour = event["object"], event["hour"]
            assert case in cases and case not in done and (case, hour) not in reads
            assert hour in hours and hour >= previous
            reads.add((case, hour))
            previous = hour
            scope, native_events = cases[case]
            visible = [item for item in native_events if item[0] <= origin + timedelta(hours=hour)]
            assert visible
            approved = [item for item in visible if item[2]]
            assert event["passed"] == bool(approved)
            if approved:
                review = approved[0][1]
                assert event["review_id"] == review
                assert event["scope"] == f"{scope['repo']}#{scope['id']}/review/{review}"
                done.add(case)
                verified += 1
            else:
                assert "review_id" not in event and "scope" not in event
            checked += 1
        if row["mode"] == "scoped_status":
            cutoff = origin + timedelta(hours=hours[-1])
            available = sum(any(t <= cutoff and correct for t, _, correct in events)
                            for _, events in cases.values())
            assert len(done) == min(available, row["cap"])
            rich_optima += 1
        key = f"{row['domain']}/{row['mode']}/{row['cap']}/{row['arm']}"
        aggregates[key, "verified"] += len(done)
        aggregates[key, "checks"] += len(row["checks"])
        aggregates[key, "early"] += sum(event["passed"] and event["hour"] <= hours[1] for event in row["checks"])
        aggregates[key, "hours"] += sum(event["hour"] for event in row["checks"] if event["passed"])
    for (key, metric), measured in aggregates.items():
        assert results["scores"][key][metric] == measured
    deadline_totals = Counter()
    for (domain, _), (origin, cases) in prepared.items():
        cutoff = origin + timedelta(hours=hours[-1])
        visible = [[event for event in events if event[0] <= cutoff] for _, events in cases.values()]
        visible = [events for events in visible if events]
        for cap in protocol["read_caps"]:
            key = f"{domain}/{cap}"
            deadline_totals[key, "pairs"] += 1
            deadline_totals[key, "checks"] += len(visible[:cap])
            deadline_totals[key, "verified"] += sum(any(event[2] for event in events) for events in visible[:cap])
    for (key, metric), measured in deadline_totals.items():
        assert results["post_hoc_deadline_only"][key][metric] == measured
    return {"protocol_sha256": protocol_digest, "frozen_scopes_sha256": scope_digest,
            "review_history_sha256": sha256(native).hexdigest(),
            "episode_sha256": sha256(episodes_bytes).hexdigest(), "test_pairs": len(pairs),
            "episodes": len(rows), "checks": checked, "certifications": verified,
            "out_of_scope_certifications": 0, "scoped_status_completion_optima": rich_optima}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    folder = parser.parse_args().study
    result = audit(folder)
    save(folder / "verification.json", result)
    print(json.dumps(result, indent=2))
