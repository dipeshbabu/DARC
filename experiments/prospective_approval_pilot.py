"""Observe new public approval receipts on preregistered, read-only scopes."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
from subprocess import CalledProcessError, TimeoutExpired, run
from time import sleep

from experiments.fetch_observed_approvals import GERRIT, fetch, gerrit_events, github_events, save, utc
from experiments.observed_approval_study import earliest


def now():
    return datetime.now(timezone.utc)


def github(endpoint):
    response = run(["rtk", "proxy", "gh", "api", "--method", "GET", endpoint],
                   capture_output=True, timeout=40, check=True)
    return json.loads(response.stdout)


def enroll(protocol, digest):
    website = protocol["sites"]["website"]
    nova = protocol["sites"]["nova"]
    pulls = github(f"/repos/{website}/pulls?state=open&sort=created&direction=desc&per_page=40")
    changes, _, _ = fetch(f"{GERRIT}/changes/", {
        "q": f"project:{nova} branch:master status:open -is:wip", "n": 40, "o": "CURRENT_REVISION",
    })
    sources = {
        "website": [{"source": "website", "project": website, "id": item["number"],
                     "url": item["html_url"], "revision": item["head"]["sha"],
                     "created": utc(item["created_at"]).isoformat(), "receipts": ["lgtm", "approved"]}
                    for item in pulls if not item["draft"]],
        "nova": [{"source": "nova", "project": nova, "id": item["_number"],
                  "url": f"{GERRIT}/c/{nova}/+/{item['_number']}", "revision": item["current_revision"],
                  "patch": item.get("current_revision_number")
                  or item["revisions"][item["current_revision"]]["_number"],
                  "created": utc(item["created"]).isoformat(), "receipts": ["Verified", "Workflow"]}
                 for item in changes],
    }
    scopes = []
    for source, entries in sources.items():
        entries.sort(key=lambda item: (item["created"], item["id"]), reverse=True)
        selected = entries[:protocol["objects_per_site"]]
        if len(selected) != protocol["objects_per_site"]:
            raise RuntimeError(f"Too few open objects in {source}")
        scopes.extend(selected)
    return {"protocol_sha256": digest, "enrolled_at": now().isoformat(), "scopes": scopes}


def revision(scope):
    if scope["source"] == "website":
        result = github(f"/repos/{scope['project']}/pulls/{scope['id']}")
        return result["head"]["sha"]
    details, _, _ = fetch(f"{GERRIT}/changes/{scope['id']}/detail", {"o": "CURRENT_REVISION"})
    assert details["project"] == scope["project"]
    return details["current_revision"]


def observe(scope, cutoff, projection):
    identity = {"source": scope["source"], "id": scope["id"]}
    try:
        before = revision(scope)
        if scope["source"] == "website":
            records, digests = github_events(scope, cutoff, projection["website"], github_cli=True)
        else:
            records, digests = gerrit_events(scope, cutoff, projection["nova"])
        after = revision(scope)
        return {**identity, "received_at": now().isoformat(), "source_through": cutoff.isoformat(),
                "same_revision": before == scope["revision"] == after, "events": records,
                "source_hashes": digests}
    except (OSError, ValueError, KeyError, CalledProcessError, TimeoutExpired) as error:
        return {**identity, "received_at": now().isoformat(), "error": type(error).__name__}


def summarize(root, enrollment, cutoff, observations):
    born = utc(enrollment["enrolled_at"])
    scopes = {(case["source"], case["id"]): case for case in enrollment["scopes"]}
    counts = {site: Counter(enrolled=sum(case["source"] == site for case in scopes.values()))
              for site in ("website", "nova")}
    latest = {}
    triggered = {}
    arrived = set()
    invalidated = set()
    preexisting = set()
    for item in observations:
        key = item["source"], item["id"]
        scope = scopes[key]
        site = counts[item["source"]]
        if "error" in item:
            site["poll_errors"] += 1
            continue
        site["successful_polls"] += 1
        latest[key] = item
        if not item["same_revision"]:
            invalidated.add(key)
        if any(born < utc(event["at"]) <= cutoff for event in item["events"]
               if event["kind"] in {"labeled", "vote"}):
            arrived.add(key)
        if not item["same_revision"]:
            continue
        milestone = earliest(scope, item["events"])
        if not milestone:
            continue
        at = utc(milestone["at"])
        if at <= born:
            preexisting.add(key)
        elif at <= cutoff and (key[0] == "website" or milestone["patch"] == scope["patch"]):
            triggered.setdefault(key, {
                "source": key[0], "id": key[1], "revision": scope["revision"],
                "milestone": milestone, "received_at": item["received_at"],
            })
    valid = [item for key, item in triggered.items() if key not in invalidated and key not in preexisting]
    for site, census in counts.items():
        census["observed_objects"] = sum(key[0] == site for key in latest)
        census["objects_with_new_receipt_event"] = sum(key[0] == site for key in arrived)
        census["preexisting_milestone"] = sum(key[0] == site for key in preexisting)
        census["revision_changed"] = sum(key[0] == site for key in invalidated)
        census["new_scoped_milestones"] = sum(item["source"] == site for item in valid)
    data = {"enrollment_sha256": sha256((root / "scopes.json").read_bytes()).hexdigest(),
            "enrolled_at": enrollment["enrolled_at"], "source_cutoff": cutoff.isoformat(),
            "observation_rows": len(observations), "counts": counts, "event_triggered_observations": valid,
            "human_requests": 0, "dispatched_effects": 0}
    save(root / "pilot_results.json", data)
    print(json.dumps(data, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    root = parser.parse_args().study
    protocol_blob = (root / "pilot_protocol.json").read_bytes()
    digest = sha256(protocol_blob).hexdigest()
    assert digest == (root / "pilot_protocol.sha256").read_text().strip()
    protocol = json.loads(protocol_blob)
    projection = json.loads(
        (root.parent / "observed_approvals_20261209" / "source_projection.json").read_bytes())
    enrollment_path = root / "scopes.json"
    assert not enrollment_path.exists(), "This pilot already enrolled its cohort"
    enrollment = enroll(protocol, digest)
    save(enrollment_path, enrollment)
    print("Frozen", len(enrollment["scopes"]), "public scopes at", enrollment["enrolled_at"], flush=True)

    start = utc(enrollment["enrolled_at"])
    cutoff = start + timedelta(seconds=protocol["observation_offsets_seconds"][-1])
    observations = []
    with ThreadPoolExecutor(max_workers=4) as workers:
        for offset in protocol["observation_offsets_seconds"]:
            due = start + timedelta(seconds=offset)
            while now() < due:
                sleep(min(15, max(0, (due - now()).total_seconds())))
            through = min(now(), cutoff)
            for row in workers.map(lambda scope: observe(scope, through, projection), enrollment["scopes"]):
                observations.append({"checkpoint_seconds": offset, **row})
            save(root / "observations.json", observations)
            print("Checkpoint", offset, "rows", len(observations), flush=True)
    summarize(root, enrollment, cutoff, observations)


if __name__ == "__main__":
    main()
