"""Check the scope and chronology of a completed public approval-feed pilot."""

from __future__ import annotations

import argparse
from datetime import timedelta
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from experiments.audit_observed_approvals import receipt_time
from experiments.fetch_observed_approvals import save, utc


def case_key(case):
    return case["source"], case["id"]


def audit(root):
    protocol_bytes = (root / "pilot_protocol.json").read_bytes()
    enrollment_bytes = (root / "scopes.json").read_bytes()
    observations_bytes = (root / "observations.json").read_bytes()
    protocol = json.loads(protocol_bytes)
    enrollment = json.loads(enrollment_bytes)
    observations = json.loads(observations_bytes)
    results = json.loads((root / "pilot_results.json").read_bytes())
    protocol_digest = sha256(protocol_bytes).hexdigest()
    assert protocol_digest == (root / "pilot_protocol.sha256").read_text().strip()
    assert enrollment["protocol_sha256"] == protocol_digest
    assert results["enrollment_sha256"] == sha256(enrollment_bytes).hexdigest()
    start = utc(enrollment["enrolled_at"])
    offsets = protocol["observation_offsets_seconds"]
    cutoff = start + timedelta(seconds=offsets[-1])
    assert utc(results["source_cutoff"]) == cutoff
    scopes = {case_key(scope): scope for scope in enrollment["scopes"]}
    assert all(utc(scope["created"]) <= start for scope in scopes.values())
    assert set((case_key(row), row["checkpoint_seconds"]) for row in observations) == set(product(scopes, offsets))
    assert len(observations) == len(scopes) * len(offsets) == results["observation_rows"]

    invalidated = set()
    positive_events = set()
    received = {}
    preexisting = set()
    errors = 0
    for row in observations:
        key = case_key(row)
        assert utc(row["received_at"]) >= start + timedelta(seconds=row["checkpoint_seconds"])
        if "error" in row:
            errors += 1
            continue
        through = utc(row["source_through"])
        assert through <= cutoff and through <= utc(row["received_at"])
        assert row["source_hashes"] and all(utc(event["at"]) <= through for event in row["events"])
        for event in row["events"]:
            positive = event["kind"] == "labeled" or event["kind"] == "vote" and event["value"] > 0
            if positive and start < utc(event["at"]) <= cutoff:
                positive_events.add((*key, event["event"], event["label"]))
        if not row["same_revision"]:
            invalidated.add(key)
            continue
        at, patch = receipt_time(row["source"], row["events"])
        if at and utc(at) <= start:
            preexisting.add(key)
        elif at and (row["source"] == "website" or patch == scopes[key]["patch"]):
            received.setdefault(key, (at, row["received_at"]))

    eligible = set(received) - invalidated - preexisting
    triggered = {case_key(item): item for item in results["event_triggered_observations"]}
    assert set(triggered) == eligible
    for key, item in triggered.items():
        assert item["revision"] == scopes[key]["revision"]
        assert (item["milestone"]["at"], item["received_at"]) == received[key]
    assert results["human_requests"] == results["dispatched_effects"] == 0
    return {
        "protocol_sha256": protocol_digest,
        "enrollment_sha256": results["enrollment_sha256"],
        "observations_sha256": sha256(observations_bytes).hexdigest(),
        "audited_scopes": len(scopes),
        "audited_observations": len(observations),
        "source_errors": errors,
        "positive_post_enrollment_events": {site: sum(key[0] == site for key in positive_events)
                                            for site in protocol["sites"]},
        "new_scoped_milestones": len(eligible),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    folder = parser.parse_args().study
    result = audit(folder)
    save(folder / "pilot_verification.json", result)
    print(json.dumps(result, indent=2))
