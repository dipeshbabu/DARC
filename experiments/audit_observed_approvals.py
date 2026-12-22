"""Independently verify frozen scopes, historical receipts, and paired outcomes."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import timedelta
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from experiments.fetch_observed_approvals import save, utc


def receipt_time(source, events):
    for end, event in enumerate(events, 1):
        prefix = events[:end]
        if source == "website":
            latest = {item["label"]: item["kind"] for item in prefix}
            ok = all(latest.get(label) == "labeled" for label in ("lgtm", "approved"))
            if ok:
                return event["at"], 0
        else:
            newest = next((item for item in reversed(prefix) if item["kind"] == "patch"), None)
            if not newest:
                continue
            current = [item for item in prefix if item.get("patch") == newest["patch"]]
            valid = []
            for name, allowed in (("Verified", (1, 2)), ("Workflow", (1,))):
                votes = {}
                for item in current:
                    if item.get("label") != name:
                        continue
                    if item["kind"] == "clear":
                        votes = {}
                    elif item["kind"] == "vote":
                        votes[item["actor"]] = item["value"]
                valid.append(any(value in allowed for value in votes.values()))
            if all(valid):
                return event["at"], newest["patch"]
    return None, 0


def process(root):
    def verified(name, digest_file):
        blob = (root / name).read_bytes()
        assert sha256(blob).hexdigest() == (root / digest_file).read_text().strip()
        return json.loads(blob), sha256(blob).hexdigest()

    protocol, protocol_digest = verified("protocol.json", "protocol.sha256")
    manifest, scopes_digest = verified("scopes.json", "scopes.sha256")
    assert manifest["protocol_sha256"] == protocol_digest
    scopes = {(scope["source"], scope["id"]): scope for scope in manifest["scopes"]}
    histories = (root / "timelines.json").read_bytes()
    timeline_digest = sha256(histories).hexdigest()
    timelines = {(history["source"], history["id"]): history for history in json.loads(histories)}
    assert timelines.keys() == scopes.keys()
    projection_digest = sha256((root / "source_projection.json").read_bytes()).hexdigest()
    pairs = json.loads((root / "pairs.json").read_bytes())
    good_pairs = {}
    receipt_checks = 0
    for pair in pairs:
        expected = [scopes[pair["source"], case["id"]] for case in pair["cases"]]
        assert len(expected) == 2 and all(scope["split"] == pair["split"] for scope in expected)
        assert all(scope["pair"] == pair["pair"] for scope in expected)
        assert pair["anchor"] == max(scope["created"] for scope in expected)
        for case in pair["cases"]:
            history = timelines[pair["source"], case["id"]]
            assert history["projection_sha256"] == projection_digest
            events = history["events"]
            assert all(utc(left["at"]) <= utc(right["at"]) for left, right in zip(events, events[1:]))
            at, patch = receipt_time(pair["source"], events)
            if at:
                assert (at, patch) == (case["milestone"]["at"], case["milestone"]["patch"])
                receipt_checks += 2
            else:
                assert case["milestone"] is None
        if pair["split"] == "test":
            good_pairs[pair["source"], pair["pair"]] = pair
    records = (root / "episodes.jsonl").read_bytes()
    rows = [json.loads(line) for line in records.splitlines()]
    keys = {(row["source"], row["pair"], row["cap"], row["arm"]) for row in rows}
    expected_keys = {(*key, cap, arm) for key, cap, arm in product(
        good_pairs, protocol["evidence_caps"], protocol["arms"])}
    assert len(rows) == len(keys) and keys == expected_keys
    results = json.loads((root / "results.json").read_bytes())
    assert results["timeline_sha256"] == timeline_digest
    summary = Counter()
    checks = 0
    for row in rows:
        pair = good_pairs[row["source"], row["pair"]]
        scoped = {case["id"]: case for case in pair["cases"]}
        budget, seen, done, prior_hour = row["cap"], set(), set(), 0
        for event in row["events"]:
            budget -= 1
            identity, hour = event["id"], event["hour"]
            assert budget >= 0 and identity in scoped and identity not in done
            assert hour in protocol["checkpoint_hours"] and hour >= prior_hour
            assert (identity, hour) not in seen
            seen.add((identity, hour))
            prior_hour = hour
            at = utc(pair["anchor"]) + timedelta(hours=hour)
            assert at == utc(event["at"])
            milestone = scoped[identity]["milestone"]
            assert event["passed"] == bool(milestone and utc(milestone["at"]) <= at)
            if event["passed"]:
                assert event["effect"] == f"{row['source']}/{identity}/approval-milestone/{milestone['at']}"
                done.add(identity)
                checks += 1
            else:
                assert "effect" not in event
        key = f"{row['source']}/{row['cap']}/{row['arm']}"
        summary[key, "certified"] += len(done)
        summary[key, "reads"] += len(row["events"])
    for (key, metric), measured in summary.items():
        assert results["scores"][key][metric] == measured
    audit = {"protocol_sha256": protocol_digest, "scopes_sha256": scopes_digest,
             "timelines_sha256": timeline_digest, "episodes_sha256": sha256(records).hexdigest(),
             "episodes": len(rows), "matched_pairs": len(good_pairs), "receipt_checks": receipt_checks,
             "attestation_checks": checks, "unauthorized_attestations": 0}
    save(root / "verification.json", audit)
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    print(json.dumps(process(parser.parse_args().study), indent=2))
