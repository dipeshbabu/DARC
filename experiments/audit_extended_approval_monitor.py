"""Check that extended evidence is timestamped and remains in the frozen scopes."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path

from experiments.audit_observed_approvals import receipt_time
from experiments.fetch_observed_approvals import save, utc


def identify(item):
    return item["source"], item["id"]


def audit(root):
    protocol_raw = (root / "extended_protocol.json").read_bytes()
    original = (root / "scopes.json").read_bytes()
    extension = (root / "extended_observations.json").read_bytes()
    protocol = json.loads(protocol_raw)
    enrollment = json.loads(original)
    summary = json.loads((root / "extended_results.json").read_bytes())
    enrollment_digest = sha256(original).hexdigest()
    assert enrollment_digest == summary["enrollment_sha256"] == protocol["enrollment_sha256"]
    assert sha256(protocol_raw).hexdigest() == summary["protocol_sha256"]
    scopes = {identify(scope): scope for scope in enrollment["scopes"]}
    pilot = json.loads((root / "observations.json").read_bytes())
    extra = json.loads(extension)
    start = utc(enrollment["enrolled_at"])
    end = utc(summary["observed_through"])
    deadline = start + timedelta(hours=protocol["horizon_hours_since_enrollment"])
    assert end <= deadline == utc(summary["deadline"])
    assert all(utc(row["source_through"]) <= end for row in extra if "error" not in row)
    assert summary["human_requests"] == summary["dispatched_effects"] == 0

    retired = {identify(row) for row in pilot + extra if row.get("same_revision") is False}
    eligible = set(scopes) - retired
    latest = {}
    for row in pilot + extra:
        case = identify(row)
        if case in eligible and row.get("same_revision") is True:
            recorded_through = utc(row["source_through"])
            latest[case] = max(recorded_through, latest.get(case, start))
    checked_at_end = {case for case, through in latest.items() if through == end}
    common_coverage = min(latest.values()).isoformat() if latest and latest.keys() == eligible else None
    expected_receipts, expected_markers = {}, {}
    errors = Counter()
    for row in pilot + extra:
        case = identify(row)
        scope = scopes[case]
        if "error" in row:
            errors[row["source"]] += 1
            continue
        received_at = utc(row["received_at"])
        through = utc(row["source_through"])
        assert through <= received_at and through <= end
        assert row["source_hashes"] and all(utc(event["at"]) <= through for event in row["events"])
        if case in retired:
            continue
        for event in row["events"]:
            if not start < utc(event["at"]) <= end:
                continue
            if row["source"] == "website":
                accepted = event["kind"] == "labeled" and event["label"] in ("lgtm", "approved")
                meaning = "approval"
            else:
                allowed = {"Verified": (1, 2), "Workflow": (1,)}
                accepted = event["kind"] == "vote" and event["patch"] == scope["patch"] and (
                    event["value"] in allowed[event["label"]]
                )
                meaning = "ci" if event.get("label") == "Verified" else "approval"
            if accepted:
                expected_receipts.setdefault((*case, event["event"], event["label"]),
                                             (event["at"], meaning, row["received_at"]))
        at, patch = receipt_time(row["source"], row["events"])
        if at and start < utc(at) <= end and (row["source"] == "website" or patch == scope["patch"]):
            expected_markers.setdefault(case, (at, row["received_at"]))

    actual_receipts = {}
    for entry in summary["receipts"]:
        case = identify(entry)
        assert entry["revision"] == scopes[case]["revision"]
        event = entry["event"]
        actual_receipts[(*case, event["event"], event["label"])] = (
            event["at"], entry["type"], entry["first_collected_at"])
    assert len(actual_receipts) == len(summary["receipts"])
    assert expected_receipts == actual_receipts
    markers = {}
    for entry in summary["milestones"]:
        case = identify(entry)
        assert entry["revision"] == scopes[case]["revision"]
        markers[case] = entry["milestone"]["at"], entry["first_collected_at"]
    assert len(markers) == len(summary["milestones"])
    assert markers == expected_markers

    site_counts = {}
    for site, row in summary["counts"].items():
        metrics = {
            "approval_receipts": sum(key[0] == site and value[1] == "approval"
                                     for key, value in actual_receipts.items()),
            "ci_receipts": sum(key[0] == site and value[1] == "ci"
                               for key, value in actual_receipts.items()),
            "complete_milestones": sum(case[0] == site for case in markers),
            "source_errors": errors[site],
            "retired_revisions": sum(case[0] == site for case in retired),
        }
        assert all(row.get(name, 0) == value for name, value in metrics.items())
        site_counts[site] = metrics
    return {"enrollment_sha256": enrollment_digest, "extended_observations_sha256": sha256(extension).hexdigest(),
            "audited_scopes": len(scopes), "audited_extended_observations": len(extra), "status": summary["status"],
            "observed_through": summary["observed_through"], "counts": site_counts,
            "common_timeline_coverage_through": common_coverage,
            "eligible_scopes_checked_at_cutoff": sorted(checked_at_end),
            "eligible_scopes_missing_at_cutoff": sorted(eligible - checked_at_end)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    folder = parser.parse_args().study
    result = audit(folder)
    save(folder / "extended_verification.json", result)
    print(json.dumps(result, indent=2))
