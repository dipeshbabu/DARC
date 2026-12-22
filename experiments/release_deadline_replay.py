"""Replay public approval milestones at pre-existing release deadlines."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from hashlib import sha256
from itertools import combinations_with_replacement
import json
from pathlib import Path

from experiments.evidence_selection_study import Boundary, PreparedEffect
from experiments.fetch_observed_approvals import GERRIT, collect, fetch, save, utc
from experiments.fetch_public_github_reviews import get
from experiments.observed_approval_study import STOP, ZERO, add, earliest
from experiments.public_github_review_replay import NotificationPlanner


def candidates(cycle, enrollment, earliest_creation):
    project, target = cycle["project"], cycle["target"]
    metadata = []
    offset = 0
    for page in range(1, 12):
        if cycle["domain"] == "website":
            rows, _ = get("/search/issues", {
                "q": f"repo:{project} is:pr base:{target} created:{earliest_creation.date()}..{enrollment.date()}",
                "page": page, "per_page": 100, "sort": "created", "order": "asc",
            })
            if rows["incomplete_results"] or rows["total_count"] > 1000:
                raise RuntimeError(f"Incomplete GitHub release index for {target}")
            metadata.extend((row["number"], row["created_at"], row["html_url"]) for row in rows["items"])
            if len(metadata) >= rows["total_count"]:
                break
        else:
            rows, _, _ = fetch(GERRIT + "/changes/", {
                "q": f"project:{project} branch:master directory:{target}", "S": offset, "n": 100,
            })
            metadata.extend((row["_number"], row["created"], f"{GERRIT}/c/{project}/+/{row['_number']}")
                            for row in rows)
            if not rows or not rows[-1].get("_more_changes"):
                break
            offset += len(rows)
    else:
        raise RuntimeError(f"Release index did not finish for {target}")
    unique = {number: (utc(created), url) for number, created, url in metadata}
    return sorted((created, number, url) for number, (created, url) in unique.items()
                  if earliest_creation <= created <= enrollment)


def freeze(root, protocol, digest):
    scopes, remainders = [], []
    size = protocol["portfolio_size"]
    for cycle in protocol["cycles"]:
        deadline = utc(cycle["deadline"])
        roster = candidates(cycle, deadline + timedelta(hours=protocol["calendar_offsets_hours"][0]),
                            deadline - timedelta(days=90))
        for rank, (stamp, number, url) in enumerate(roster):
            scope = {**cycle, "source": cycle["domain"], "id": number, "created": stamp.isoformat(),
                     "url": url, "portfolio": rank // size, "slot": rank % size,
                     "receipts": protocol["receipts"][cycle["domain"]]}
            (scopes if rank < len(roster) // size * size else remainders).append(scope)
        print(cycle["domain"], cycle["split"], len(roster), "indexed objects", flush=True)
    path = root / "scopes.json"
    save(path, {"protocol_sha256": digest, "scopes": scopes, "remainders": remainders})
    (root / "scopes.sha256").write_text(sha256(path.read_bytes()).hexdigest() + "\n", encoding="utf-8")


class PortfolioPlanner(NotificationPlanner):
    def fixed(self, epoch, state, cap):
        scores = []
        for distribution in combinations_with_replacement(range(len(state)), cap):
            value = ZERO
            for slot, mask in enumerate(state):
                value = add(value, self.single(epoch, (mask,), distribution.count(slot))[0])
            scores.append(value)
        return max(scores, default=ZERO), STOP


def project(scope, events, offsets):
    deadline = utc(scope["deadline"])
    receipt = earliest(scope, events)
    notices = [event["at"] for event in events if event["kind"] == "labeled" or
               (event["kind"] == "vote" and event["value"] > 0)]

    def bin_for(stamp):
        if stamp is None:
            return len(offsets)
        return next((i for i, hour in enumerate(offsets) if utc(stamp) <= deadline + timedelta(hours=hour)),
                    len(offsets))

    return {**scope, "notice_bin": bin_for(min(notices, key=utc, default=None)),
            "receipt_bin": bin_for(receipt["at"] if receipt else None), "proof": receipt}


def replay(cases, planner, arm, feed, cap):
    beliefs = [planner.full] * len(cases)
    last_read, checks = {}, []
    boundary = Boundary(use_leases=True)
    last_epoch = len(planner.hours) - 1
    for epoch, hour in enumerate(planner.hours):
        seen = planner.noticed[epoch]
        for slot, case in enumerate(cases):
            beliefs[slot] &= seen if case["notice_bin"] <= epoch else ~seen
        if arm == "deadline_only" and epoch != last_epoch:
            continue
        attempted = set()
        while len(checks) < cap:
            eligible = [i for i, case in enumerate(cases) if beliefs[i] and case["notice_bin"] <= epoch
                        and i not in attempted]
            if feed == "status":
                slot = next((i for i in eligible if cases[i]["receipt_bin"] <= epoch), STOP)
            elif arm == "event_driven":
                slot = min(eligible, key=lambda i: (last_read.get(i, -1), i), default=STOP)
            elif arm == "deadline_only":
                verified = planner.verified[epoch]
                slot = max(eligible, key=lambda i: planner.partition(beliefs[i], verified)[0][1]
                           if beliefs[i] & verified else 0, default=STOP)
            else:
                solver = planner.exact if arm == "darc" else planner.one_step
                slot = solver(epoch, tuple(beliefs), cap - len(checks))[1]
            if slot < 0:
                break
            assert slot in eligible
            case = cases[slot]
            attempted.add(slot)
            last_read[slot] = epoch
            passed = case["receipt_bin"] <= epoch
            check = {"id": case["id"], "hour": hour, "passed": passed}
            if passed:
                proof = case["proof"]
                effect = PreparedEffect(f"{case['project']}#{case['id']}", proof["patch"])
                boundary.issue(effect)
                assert boundary.authorize(effect, proof["patch"])
                check["receipt_events"] = [item["event"] for item in proof["receipts"]]
                beliefs[slot] = 0
            else:
                beliefs[slot] &= ~planner.verified[epoch]
            checks.append(check)
    return checks


def run(root, protocol, digest):
    scopes_path = root / "scopes.json"
    scopes_raw = scopes_path.read_bytes()
    assert sha256(scopes_raw).hexdigest() == (root / "scopes.sha256").read_text().strip()
    manifest = json.loads(scopes_raw)
    assert manifest["protocol_sha256"] == digest
    scopes = manifest["scopes"]
    histories_path = root / "timelines.json"
    projection = protocol["projection"]
    projection_digest = sha256(json.dumps(projection, sort_keys=True).encode()).hexdigest()
    if not histories_path.exists():
        with ThreadPoolExecutor(max_workers=4) as executor:
            histories = list(executor.map(lambda scope: collect(scope, utc(scope["deadline"]), projection,
                                                                  projection_digest, True), scopes))
        save(histories_path, histories)
    histories = json.loads(histories_path.read_bytes())
    assert len(scopes) == len(histories)
    groups = defaultdict(list)
    offsets = protocol["calendar_offsets_hours"]
    for scope, history in zip(scopes, histories, strict=True):
        assert scope["id"] == history["id"] and scope["domain"] == history["source"]
        assert "error" in history or (history["projection_sha256"] == projection_digest
                                     and history["through"] == utc(scope["deadline"]).isoformat())
        groups[scope["domain"], scope["split"], scope["portfolio"]].append(
            project(scope, history["events"], offsets) if "events" in history else None)
    counts, episodes, excluded, availability = defaultdict(Counter), [], [], defaultdict(Counter)
    for domain in protocol["receipts"]:
        training = Counter((case["notice_bin"], case["receipt_bin"])
                           for (source, split, _), cases in groups.items()
                           if source == domain and split == "prior" and all(cases) for case in cases)
        planner = PortfolioPlanner([hour - offsets[0] for hour in offsets], training)
        for (source, split, portfolio), cases in groups.items():
            if source != domain:
                continue
            if any(case is None for case in cases):
                excluded.append([domain, split, portfolio])
                continue
            assert len(cases) == protocol["portfolio_size"]
            ready = sum(case["receipt_bin"] < len(offsets) for case in cases)
            availability[f"{domain}/{split}"].update(portfolios=1, eligible=ready,
                ready_at_first=sum(case["receipt_bin"] == 0 for case in cases))
            if split != "test":
                continue
            for feed in protocol["notifications"]:
                for cap in protocol["read_caps"]:
                    for arm in protocol["arms"]:
                        checks = replay(cases, planner, arm, feed, cap)
                        metrics = {"verified": sum(row["passed"] for row in checks),
                                   "early": sum(row["passed"] and row["hour"] < planner.hours[-1] for row in checks),
                                   "reads": len(checks), "bound": min(ready, cap)}
                        counts[f"{domain}/{feed}/{cap}/{arm}"].update(metrics)
                        episodes.append({"domain": domain, "portfolio": portfolio, "feed": feed,
                                         "cap": cap, "arm": arm, **metrics, "checks": checks})
    matched = defaultdict(dict)
    for row in episodes:
        key = tuple(row[field] for field in ("domain", "portfolio", "feed", "cap"))
        matched[key][row["arm"]] = row["verified"]
    paired = defaultdict(Counter)
    for (domain, _, feed, cap), outcomes in matched.items():
        for arm, completed in outcomes.items():
            if arm == "darc":
                continue
            difference = outcomes["darc"] - completed
            paired[f"{domain}/{feed}/{cap}/{arm}"].update(
                wins=difference > 0, ties=difference == 0, losses=difference < 0)
    save(root / "results.json", {"protocol_sha256": digest, "scopes_sha256": sha256(scopes_raw).hexdigest(),
         "timelines_sha256": sha256(histories_path.read_bytes()).hexdigest(), "availability": availability,
         "excluded": excluded, "counts": counts, "paired": paired, "episodes": episodes})
    print("Scored", len(episodes), "matched episodes", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    protocol_raw = (args.root / "protocol.json").read_bytes()
    digest = sha256(protocol_raw).hexdigest()
    digest_path = args.root / "protocol.sha256"
    if args.freeze:
        if (args.root / "scopes.json").exists():
            raise ValueError("Release scopes are already frozen")
        if not digest_path.exists():
            digest_path.write_text(digest + "\n", encoding="utf-8")
    assert digest == digest_path.read_text().strip()
    protocol = json.loads(protocol_raw)
    if args.freeze:
        freeze(args.root, protocol, digest)
    else:
        run(args.root, protocol, digest)


if __name__ == "__main__":
    main()
