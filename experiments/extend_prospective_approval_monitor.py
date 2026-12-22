"""Continue reading approval events on the original public pilot scopes."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path
from time import sleep

from experiments.fetch_observed_approvals import GERRIT, fetch, project_gerrit_events, save, utc
from experiments.observed_approval_study import earliest
from experiments.prospective_approval_pilot import now, observe


def key(item):
    return item["source"], item["id"]


def receipt_type(scope, event):
    if scope["source"] == "website":
        if event["kind"] == "labeled":
            return "approval"
    elif event["kind"] == "vote" and event["patch"] == scope["patch"]:
        if event["label"] == "Workflow" and event["value"] == 1:
            return "approval"
        if event["label"] == "Verified" and event["value"] in (1, 2):
            return "ci"
    return None


def recover_nova_at_cutoff(scope, cutoff, projection):
    """Bind the recorded votes and current patch set from one Gerrit snapshot."""
    for attempt in range(3):
        try:
            case, digest, _ = fetch(f"{GERRIT}/changes/{scope['id']}/detail", {
                "o": ["ALL_REVISIONS", "MESSAGES", "DETAILED_ACCOUNTS", "CURRENT_REVISION"],
            })
            events = project_gerrit_events(scope, cutoff, projection["nova"], case)
            return {"source": scope["source"], "id": scope["id"], "received_at": now().isoformat(),
                    "source_through": cutoff.isoformat(), "events": events, "source_hashes": [digest],
                    "same_revision": scope["revision"] == case["current_revision"],
                    "transport": "gerrit_atomic_snapshot"}
        except (OSError, ValueError, KeyError) as error:
            if attempt == 2:
                return {"source": scope["source"], "id": scope["id"], "received_at": now().isoformat(),
                        "error": type(error).__name__, "transport": "gerrit_atomic_snapshot"}


def summarize(enrollment, observations, deadline):
    start = utc(enrollment["enrolled_at"])
    scopes = {key(scope): scope for scope in enrollment["scopes"]}
    retired, seen = set(), set()
    receipts, milestones = {}, {}
    counts = {site: Counter(enrolled=sum(scope["source"] == site for scope in scopes.values()))
              for site in ("website", "nova")}

    for row in observations:
        identity = key(row)
        scope = scopes[identity]
        group = counts[row["source"]]
        if "error" in row:
            group["source_errors"] += 1
            continue
        group["successful_observations"] += 1
        seen.add(identity)
        if not row["same_revision"]:
            retired.add(identity)
            continue
        if identity in retired:
            continue
        for event in row["events"]:
            if not start < utc(event["at"]) <= deadline:
                continue
            meaning = receipt_type(scope, event)
            if meaning:
                receipt_id = (*identity, event["event"], event["label"])
                receipts.setdefault(receipt_id, {
                    "source": row["source"], "id": row["id"], "type": meaning,
                    "revision": scope["revision"], "event": event,
                    "first_collected_at": row["received_at"], "url": scope["url"],
                })
        complete = earliest(scope, row["events"])
        if complete and start < utc(complete["at"]) <= deadline and (
            scope["source"] == "website" or complete["patch"] == scope["patch"]
        ):
            milestones.setdefault(identity, {
                "source": row["source"], "id": row["id"], "revision": scope["revision"],
                "milestone": complete, "first_collected_at": row["received_at"], "url": scope["url"],
            })

    retained_receipts = [value for identity, value in receipts.items() if identity[:2] not in retired]
    retained_milestones = [value for identity, value in milestones.items() if identity not in retired]
    for site, group in counts.items():
        group["observed_objects"] = len([item for item in seen if item[0] == site])
        group["retired_revisions"] = len([item for item in retired if item[0] == site])
        group["approval_receipts"] = sum(item["source"] == site and item["type"] == "approval"
                                         for item in retained_receipts)
        group["ci_receipts"] = sum(item["source"] == site and item["type"] == "ci"
                                   for item in retained_receipts)
        group["complete_milestones"] = sum(item["source"] == site for item in retained_milestones)
    return counts, retained_receipts, retained_milestones, retired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root = args.study
    protocol_bytes = (root / "extended_protocol.json").read_bytes()
    protocol = json.loads(protocol_bytes)
    raw = (root / "scopes.json").read_bytes()
    assert sha256(raw).hexdigest() == protocol["enrollment_sha256"]
    enrollment = json.loads(raw)
    deadline = utc(enrollment["enrolled_at"]) + timedelta(hours=protocol["horizon_hours_since_enrollment"])
    projection = json.loads((root.parent / "observed_approvals_20261209" / "source_projection.json").read_bytes())
    pilot = json.loads((root / "observations.json").read_bytes())
    captured = root / "extended_observations.json"
    previous = json.loads(captured.read_bytes()) if captured.exists() else []

    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        while True:
            _, _, _, retired = summarize(enrollment, pilot + previous, deadline)
            cutoff = min(now(), deadline)
            active = [scope for scope in enrollment["scopes"] if key(scope) not in retired]
            if cutoff == deadline:
                verified = {key(row) for row in previous if row.get("same_revision") is True
                            and utc(row["source_through"]) == deadline}
                active = [scope for scope in active if key(scope) not in verified]
            def read(scope):
                if cutoff == deadline and scope["source"] == "nova":
                    return recover_nova_at_cutoff(scope, cutoff, projection)
                return observe(scope, cutoff, projection)

            previous.extend(workers.map(read, active))
            save(captured, previous)
            counts, receipts, milestones, retired = summarize(enrollment, pilot + previous, deadline)
            if all(group["approval_receipts"] for group in counts.values()):
                status = "approval_receipts_in_both_domains"
            elif any(group["retired_revisions"] == group["enrolled"] for group in counts.values()):
                status = "no_eligible_revision_in_a_domain"
            elif cutoff >= deadline:
                status = "deadline_reached"
            else:
                status = "monitoring"
            data = {
                "protocol_sha256": sha256(protocol_bytes).hexdigest(),
                "enrollment_sha256": protocol["enrollment_sha256"],
                "status": status, "enrolled_at": enrollment["enrolled_at"],
                "observed_through": cutoff.isoformat(), "deadline": deadline.isoformat(),
                "counts": counts, "receipts": receipts, "milestones": milestones,
                "human_requests": 0, "dispatched_effects": 0,
            }
            save(root / "extended_results.json", data)
            print(json.dumps({"status": status, "observed_through": cutoff.isoformat(), "counts": counts}), flush=True)
            if args.once or status != "monitoring":
                return
            next_poll = min(now() + timedelta(seconds=protocol["poll_interval_seconds"]), deadline)
            while now() < next_poll:
                sleep(min(30, max(0, (next_poll - now()).total_seconds())))


if __name__ == "__main__":
    main()
