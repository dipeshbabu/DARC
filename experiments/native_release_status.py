"""Evaluate dated, native release-status signals with an explicit read budget."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from fractions import Fraction
from functools import cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from urllib.error import HTTPError, URLError

from experiments.evidence_selection_study import Boundary, PreparedEffect
from experiments.fetch_observed_approvals import collect, save, utc
from experiments.fetch_public_github_reviews import get
from experiments.observed_approval_study import STOP, ZERO, add
from experiments.release_deadline_replay import PortfolioPlanner, candidates, project


PREVIOUS = Path("research_assets/release_deadlines_20261211")
UNAVAILABLE = (HTTPError, URLError, TimeoutError, ValueError, KeyError, RuntimeError)


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def scope_key(scope):
    return scope["cycle"], scope["id"]


def freeze(root, protocol, protocol_digest):
    previous = json.loads((PREVIOUS / "scopes.json").read_bytes())
    scopes = [{**case, "cycle": "kubernetes-1.36" if case["domain"] == "website" else "nova-gazpacho",
               "split": "prior"} for case in previous["scopes"] if case["split"] == "test"]
    remainders = []
    size = protocol["portfolio_size"]
    for cycle in protocol["cycles"]:
        cutoff = utc(cycle["deadline"])
        enrolled = cutoff + timedelta(hours=protocol["calendar_offsets_hours"][0])
        roster = candidates(cycle, enrolled, cutoff - timedelta(days=90))
        print(cycle["cycle"], len(roster), "metadata matches", flush=True)
        for rank, (created, number, url) in enumerate(roster):
            case = {**cycle, "source": cycle["domain"], "id": number, "created": created.isoformat(),
                    "url": url, "portfolio": rank // size, "slot": rank % size,
                    "receipts": protocol["receipts"][cycle["domain"]]}
            (scopes if rank < len(roster) // size * size else remainders).append(case)

    def head(case):
        if case["source"] != "website":
            return case
        try:
            metadata, digest = get(f"/repos/{case['project']}/pulls/{case['id']}")
            return {**case, "archived_head": metadata["head"]["sha"], "head_metadata_sha256": digest}
        except UNAVAILABLE as error:
            return {**case, "head_error": type(error).__name__}

    with ThreadPoolExecutor(max_workers=6) as workers:
        scopes = list(workers.map(head, scopes))
    path = root / "scopes.json"
    save(path, {"protocol_sha256": protocol_digest, "prior_scopes_sha256": fingerprint(PREVIOUS / "scopes.json"),
                "scopes": scopes, "remainders": remainders})
    (root / "scopes.sha256").write_text(fingerprint(path) + "\n", encoding="utf-8")
    print("Frozen", len(scopes), "calibration and evaluation scopes", flush=True)


def tide_history(scope):
    if "archived_head" not in scope:
        return {"signal_error": "archived_head_unavailable", "signal_records": [], "status_pages": []}
    statuses, pages = [], []
    first, cutoff = utc(scope["created"]), utc(scope["deadline"])
    endpoint = f"/repos/{scope['project']}/commits/{scope['archived_head']}/statuses"
    for number in range(1, 31):
        found, digest = get(endpoint, {"per_page": 100, "page": number})
        pages.append(digest)
        statuses.extend({"at": row["created_at"], "state": row["state"], "event": row["id"]}
                        for row in found if row["context"] == "tide" and first <= utc(row["created_at"]) <= cutoff)
        if len(found) < 100:
            return {"signal_records": sorted(statuses, key=lambda row: (utc(row["at"]), row["event"])),
                    "status_pages": pages}
    raise ValueError("Tide status pagination limit reached")


def signals(scope, events):
    if scope["domain"] == "website":
        try:
            return tide_history(scope)
        except UNAVAILABLE as error:
            return {"signal_error": type(error).__name__, "signal_records": [], "status_pages": []}
    current = None
    records = []
    for event in events:
        if event["kind"] == "patch":
            current = event["patch"]
        elif (event["kind"] == "vote" and event["patch"] == current and event["label"] == "Verified"):
            records.append({"at": event["at"], "state": "success" if event["value"] > 0 else "nonpositive",
                            "event": event["event"], "patch": current})
    return {"signal_records": records, "status_pages": []}


def archive(root, scopes, protocol, retry):
    path = root / "histories.json"
    old = {(row["cycle"], row["id"]): row for row in json.loads(path.read_bytes())} if path.exists() else {}
    previous = {(r["source"], r["id"]): r for r in json.loads((PREVIOUS / "timelines.json").read_bytes())}
    projection = protocol["projection"]
    projection_digest = sha256(json.dumps(projection, sort_keys=True).encode()).hexdigest()

    def one(scope):
        prior = old.get(scope_key(scope))
        if prior and (not retry or "error" not in prior and "signal_error" not in prior):
            return prior
        cutoff = utc(scope["deadline"])
        if scope["split"] == "prior":
            history = previous[scope["source"], scope["id"]]
            assert history["through"] == cutoff.isoformat()
        elif prior and "events" in prior:
            history = {k: v for k, v in prior.items() if k not in ("signal_error", "status_pages", "signal_records")}
        else:
            history = collect(scope, cutoff, projection, projection_digest, True)
        return {**history, "cycle": scope["cycle"], **signals(scope, history.get("events", []))}

    with ThreadPoolExecutor(max_workers=6) as workers:
        histories = list(workers.map(one, scopes))
    candidate = path.with_suffix(".json.tmp")
    save(candidate, histories)
    candidate.replace(path)
    if retry:
        failures = []
        for history in histories:
            key = history["cycle"], history["id"]
            original = old[key]
            if "error" in original or "signal_error" in original:
                failures.append({"cycle": key[0], "id": key[1],
                    "previous_errors": {field: original[field] for field in ("error", "signal_error")
                                        if field in original},
                    "receipt_recovered": "error" not in history,
                    "status_recovered": "signal_error" not in history})
        save(root / "collection_retry.json", failures)
    print("Archived", len(histories), "histories;", sum("error" in h for h in histories), "receipt errors;",
          sum("signal_error" in h for h in histories), "status errors", flush=True)


def project_status(scope, history, offsets):
    case = project(scope, history["events"], offsets)
    deadline = utc(scope["deadline"])
    when = next((utc(row["at"]) for row in history["signal_records"] if row["state"] == "success"), None)
    bucket = next((i for i, offset in enumerate(offsets) if when is not None
                   and when <= deadline + timedelta(hours=offset)), len(offsets))
    return {**case, "signal_bin": bucket, "signal_count": len(history["signal_records"])}


class StatusPlanner(PortfolioPlanner):
    """Add a native-status observation to the same finite-horizon planner."""

    def __init__(self, hours, counts, feed):
        self.hours, self.feed = tuple(hours), feed
        n = len(self.hours)
        self.worlds = tuple((notice, receipt, status) for notice in range(n + 1)
                            for receipt in range(notice, n + 1) for status in range(n + 1))
        self.weights = tuple(len(self.worlds) * counts[world] + 1 for world in self.worlds)
        self.full = (1 << len(self.worlds)) - 1
        self.noticed, self.verified, self.positive = (
            tuple(sum(1 << i for i, world in enumerate(self.worlds) if world[field] <= epoch)
                  for epoch in range(n)) for field in range(3))
        self.mass, self.single, self.fixed, self.exact, self.one_step = (
            cache(method) for method in (self.mass, self.single, self.fixed, self.exact, self.one_step))

    def wait(self, epoch, state, cap, continuation):
        if self.feed != "delivered":
            return super().wait(epoch, state, cap, continuation)
        if epoch + 1 == len(self.hours):
            return ZERO
        seen, ready = self.noticed[epoch + 1], self.positive[epoch + 1]
        observations = [tuple((result, p * q) for part, p in self.partition(mask, seen)
                              for result, q in self.partition(part, ready)) for mask in state]
        value = ZERO
        for branch in product(*observations):
            states, weights = zip(*branch, strict=True)
            weight = Fraction(1)
            for p in weights:
                weight *= p
            next_value = continuation(epoch + 1, states, cap)[0]
            value = add(value, tuple(weight * metric for metric in next_value))
        return value

    def choose(self, epoch, state, cap, continuation):
        best = super().choose(epoch, state, cap, continuation)
        if self.feed != "charged" or cap < 2:
            return best
        positive = self.positive[epoch]
        for slot, mask in enumerate(state):
            if not (mask & self.noticed[epoch] and mask & positive and mask & ~positive):
                continue
            value = (Fraction(0), Fraction(0), Fraction(-1))
            for branch, weight in self.partition(mask, positive):
                updated = state[:slot] + (branch,) + state[slot + 1:]
                future = continuation(epoch, updated, cap - 1)[0]
                value = add(value, tuple(weight * metric for metric in future))
            if value > best[0]:
                best = value, len(state) + slot
        return best


def decisions(cases, planner, arm, cap):
    beliefs = [planner.full] * len(cases)
    spent, last_verified_check = [], {}
    boundary = Boundary(use_leases=True)
    last = len(planner.hours) - 1
    for epoch, hour in enumerate(planner.hours):
        noticed, positive = planner.noticed[epoch], planner.positive[epoch]
        for i, case in enumerate(cases):
            if case.get("retired_bin", last + 1) <= epoch:
                beliefs[i] = 0
                continue
            beliefs[i] &= noticed if case["notice_bin"] <= epoch else ~noticed
            if planner.feed == "delivered":
                beliefs[i] &= positive if case["signal_bin"] <= epoch else ~positive
        if arm == "deadline_only" and epoch != last:
            continue
        verified_here, status_here = set(), set()
        while len(spent) < cap:
            eligible = [i for i, case in enumerate(cases) if beliefs[i] and case["notice_bin"] <= epoch
                        and i not in verified_here]
            if arm == "deadline_only":
                slot = max(eligible, default=STOP, key=lambda i: Fraction(
                    planner.mass(beliefs[i] & planner.verified[epoch]), planner.mass(beliefs[i])))
            elif arm == "event_driven":
                if planner.feed == "delivered" and epoch != last:
                    eligible = [i for i in eligible if cases[i]["signal_bin"] <= epoch]
                slot = min(eligible, key=lambda i: (last_verified_check.get(i, -1), i), default=STOP)
            else:
                select = planner.exact if arm == "darc" else planner.one_step
                slot = select(epoch, tuple(beliefs), cap - len(spent))[1]
            if slot < 0:
                break
            if slot >= len(cases):
                slot -= len(cases)
                assert planner.feed == "charged" and slot not in status_here and beliefs[slot]
                status_here.add(slot)
                case = cases[slot]
                status = case["signal_bin"] <= epoch
                beliefs[slot] &= positive if status else ~positive
                spent.append({"id": case["id"], "hour": hour, "read": "status", "positive": status})
                continue
            assert slot in eligible
            case = cases[slot]
            verified_here.add(slot)
            last_verified_check[slot] = epoch
            passed = case["receipt_bin"] <= epoch
            read = {"id": case["id"], "hour": hour, "read": "verification", "passed": passed}
            if passed:
                proof = case["proof"]
                effect = PreparedEffect(f"{case['project']}#{case['id']}", proof["patch"])
                boundary.issue(effect)
                assert boundary.authorize(effect, proof["patch"])
                read["receipt_events"] = [item["event"] for item in proof["receipts"]]
                beliefs[slot] = 0
            else:
                beliefs[slot] &= ~planner.verified[epoch]
            spent.append(read)
    return spent


def score(root, protocol, registry):
    histories = {(r["cycle"], r["id"]): r for r in json.loads((root / "histories.json").read_bytes())}
    offsets = protocol["calendar_offsets_hours"]
    hours = [offset - offsets[0] for offset in offsets]
    groups, errors, availability, collection = defaultdict(list), [], defaultdict(Counter), defaultdict(Counter)
    for scope in registry["scopes"]:
        history = histories[scope_key(scope)]
        assert scope["domain"] == history["source"]
        collection[scope["cycle"]].update(objects=1, status_pages=len(history["status_pages"]),
            receipt_pages=len(history.get("source_hashes",[])), status_errors="signal_error" in history,
            receipt_errors="error" in history, head_metadata="archived_head" in scope)
        case = project_status(scope, history, offsets) if "events" in history else None
        groups[scope["cycle"], scope["domain"], scope["split"], scope["portfolio"]].append(case)
    counts, episodes = defaultdict(Counter), []
    for domain in protocol["receipts"]:
        training = Counter((case["notice_bin"], case["receipt_bin"], case["signal_bin"])
                           for (_, source, split, _), cases in groups.items()
                           if domain == source and split == "prior" and all(cases) for case in cases)
        planners = {feed: StatusPlanner(hours, training, feed) for feed in protocol["feeds"]}
        for (cycle, source, split, block), cases in groups.items():
            if domain != source:
                continue
            if any(case is None for case in cases):
                errors.append([cycle, block])
                continue
            assert len(cases) == protocol["portfolio_size"]
            deadline = len(offsets) - 1
            eligible = sum(case["receipt_bin"] <= deadline for case in cases)
            available = availability[cycle]
            available.update(portfolios=1, objects=len(cases), eligible=eligible,
                             source_status_events=sum(case["signal_count"] for case in cases))
            for case in cases:
                for epoch in range(len(offsets)):
                    status = case["signal_bin"] <= epoch
                    ready = case["receipt_bin"] <= epoch
                    available.update(status_checkpoint_positive=status, milestone_checkpoint_positive=ready,
                                     both_checkpoint_positive=status and ready,
                                     status_without_milestone=status and not ready)
                available.update(native_positive=case["signal_bin"] <= deadline,
                                 eligible_with_native_positive=max(case["signal_bin"], case["receipt_bin"]) <= deadline,
                                 positive_before_milestone=case["signal_bin"] < case["receipt_bin"])
            if split != "test":
                continue
            for feed, planner in planners.items():
                for cap in protocol["read_caps"]:
                    for arm in protocol["arms"]:
                        reads = decisions(cases, planner, arm, cap)
                        passed = [read for read in reads if read.get("passed")]
                        status_count = sum(x["read"] == "status" for x in reads)
                        totals = {"verified": len(passed), "early": sum(x["hour"] < hours[-1] for x in passed),
                                  "reads": len(reads), "status_reads": status_count,
                                  "verification_reads": len(reads) - status_count, "bound": min(eligible, cap)}
                        counts[f"{cycle}/{feed}/{cap}/{arm}"].update(totals)
                        episodes.append({"cycle": cycle, "domain": domain, "portfolio": block, "feed": feed,
                                         "arm": arm, "cap": cap, **totals, "checks": reads})
        for planner in planners.values():
            for method in (planner.mass, planner.exact, planner.one_step, planner.single, planner.fixed):
                method.cache_clear()
    save(root / "results.json", {"protocol_sha256": fingerprint(root / "protocol.json"),
         "scopes_sha256": fingerprint(root / "scopes.json"), "histories_sha256": fingerprint(root / "histories.json"),
         "availability": availability, "archive_collection": collection, "excluded": errors,
         "counts": counts, "episodes": episodes})
    print("Scored", len(episodes), "matched episodes", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=("freeze", "collect", "retry", "score"))
    args = parser.parse_args()
    root = args.root
    protocol_path = root / "protocol.json"
    protocol = json.loads(protocol_path.read_bytes())
    digest = fingerprint(protocol_path)
    digest_path = root / "protocol.sha256"
    if args.action == "freeze":
        if (root / "scopes.json").exists():
            raise ValueError("Scopes already frozen")
        if not digest_path.exists():
            digest_path.write_text(digest + "\n", encoding="utf-8")
        assert digest == digest_path.read_text().strip()
        freeze(root, protocol, digest)
        return
    assert digest == digest_path.read_text().strip()
    assert fingerprint(root / "scopes.json") == (root / "scopes.sha256").read_text().strip()
    registry = json.loads((root / "scopes.json").read_bytes())
    assert registry["protocol_sha256"] == digest
    if args.action in ("collect", "retry"):
        archive(root, registry["scopes"], protocol, args.action == "retry")
    else:
        score(root, protocol, registry)


if __name__ == "__main__":
    main()
