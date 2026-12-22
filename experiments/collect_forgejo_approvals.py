"""Freeze and archive public Codeberg Forgejo pull request histories."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import sys
from urllib.error import URLError

from experiments.collect_expiring_approvals import digest, load
from experiments.collect_gitlab_approvals import request
from experiments.fetch_observed_approvals import save, utc


API = "https://codeberg.org/api/v1"
PAGE_SIZE = 50
UNAVAILABLE = (URLError, TimeoutError, ValueError, KeyError)


def pages(path, log, kind, *, oldest=None, **filters):
    rows = []
    for page in range(1, 101):
        batch, _, links = request(path, log, kind, api=API, limit=PAGE_SIZE, page=page, **filters)
        if not isinstance(batch, list):
            raise ValueError("expected list response")
        rows.extend(batch)
        if oldest and batch and min(utc(row["created_at"]) for row in batch) < oldest:
            return rows
        if 'rel="next"' not in links:
            return rows
    raise ValueError("pagination exceeded 100 pages")


def freeze(root, protocol, signature):
    path = root/"scopes.json"
    assert not path.exists()
    index_requests, scopes, counts = [], [], {}
    oldest = min(utc(start+"T00:00:00Z") for start, _, _ in protocol["creation_windows_utc"].values())
    for project in protocol["projects"]:
        rows = pages(f"/repos/{project}/pulls", index_requests, "index", oldest=oldest, state="all", sort="newest")
        times = [utc(row["created_at"]) for row in rows]
        if any(a < b for a, b in zip(times, times[1:])):
            raise ValueError("index not ordered by descending creation time")
        for split, (first, end, cap) in protocol["creation_windows_utc"].items():
            start, stop = utc(first+"T00:00:00Z"), utc(end+"T00:00:00Z")
            creation = {row["number"]: when for row, when in zip(rows, times) if start <= when < stop}
            candidates = sorted(creation, key=lambda iid: (creation[iid], iid))
            count = min(cap, len(candidates))
            chosen = [candidates[(2*i+1)*len(candidates)//(2*count)] for i in range(count)]
            counts[f"{project}/{split}"] = {"candidates": len(candidates), "selected": count-count%3}
            for block in range(count//3):
                trio = chosen[3*block:3*block+3]
                origin = max(creation[iid] for iid in trio).isoformat()
                scopes.extend({"project": project, "id": iid, "created": creation[iid].isoformat(),
                               "origin": origin, "split": split, "block": block, "slot": slot}
                              for slot, iid in enumerate(trio))
            print(project, split, counts[f"{project}/{split}"], flush=True)
    save(path, {"protocol_sha256": signature, "frozen_at": datetime.now(timezone.utc).isoformat(),
                "scopes": scopes, "counts": counts, "index_requests": index_requests})
    (root/"scopes.sha256").write_text(digest(path)+"\n", encoding="utf-8")


def history(scope):
    project, iid = scope["project"], scope["id"]
    ident = {"project": project, "id": iid}
    repo = f"/repos/{project}"
    pull = f"{repo}/pulls/{iid}"
    cutoff = utc(scope["origin"]) + timedelta(hours=168)
    log = []
    for attempt in (1, 2):
        try:
            meta, _, _ = request(pull, log, "lifecycle", api=API)
            assert meta["number"] == iid
            timeline = pages(f"{repo}/issues/{iid}/timeline", log, "timeline")
            reviews = pages(pull+"/reviews", log, "reviews")
            break
        except UNAVAILABLE as error:
            if attempt == 2:
                return {**ident, "error": f"{type(error).__name__}: {error}", "requests": log}

    pushes = sorted((row for row in timeline if row["type"] == "pull_push"),
                    key=lambda row: (utc(row["created_at"]), row["id"]))
    final_head = (meta.get("head") or {}).get("sha")
    versions = []
    for push in pushes:
        at = utc(push["created_at"])
        if at > cutoff:
            continue
        try:
            ids = json.loads(push["body"])["commit_ids"] or []
        except (KeyError, TypeError, ValueError):
            ids = []
        ids = [sha for sha in ids if re.fullmatch(r"[0-9a-f]{40}", sha)]
        sha = ids[0] if len(ids) == 1 else None
        if push is pushes[-1] and final_head in ids:
            sha = final_head
        versions.append({"id": push["id"], "at": at.isoformat(), "head": sha})

    states = [(utc(row["created_at"]), {"close": "closed", "merge_pull": "merged", "reopen": "reopened"}[row["type"]])
              for row in timeline if row["type"] in {"close", "merge_pull", "reopen"}]
    states.extend((utc(meta[field]), state) for field, state in (("merged_at", "merged"), ("closed_at", "closed"))
                  if meta.get(field))
    if meta["state"] == "closed" and not states:
        return {**ident, "error": "closed request without closure timestamp", "requests": log}
    dismissals = {}
    for event in timeline:
        if event["type"] in {"review_dismissed", "dismiss_review"} and event.get("review_id"):
            review_id, when = event["review_id"], utc(event["created_at"])
            dismissals[review_id] = min(dismissals.get(review_id, when), when)
    actors, notes = {}, []
    for order, review in enumerate(reviews):
        if not review.get("submitted_at") or utc(review["submitted_at"]) > cutoff:
            continue
        at, review_id = utc(review["submitted_at"]), review["id"]
        user = (review.get("user") or {}).get("id")
        actor = actors.setdefault(user, len(actors)+1) if user else None
        kind = {"APPROVED": "approve", "REQUEST_CHANGES": "withdraw", "CHANGES_REQUESTED": "withdraw"}.get(
            review["state"], "other") if actor else "other"
        until = dismissals.get(review_id)
        if review.get("dismissed") and until is None:
            until = at
        notes.append({"id": review_id, "at": at.isoformat(), "kind": kind, "actor": actor,
                      "order": order, "head": review.get("commit_id"), "dismissed_at": until.isoformat() if until else None})

    ci, missing = [], 0
    dated_heads = {version["head"] for version in versions if version["head"]}
    for sha in sorted(dated_heads):
        try:
            statuses = pages(f"{repo}/commits/{sha}/statuses", log, "ci_status")
        except UNAVAILABLE:
            missing += 1
            continue
        for status in statuses:
            if status["status"] != "success":
                continue
            when = max(utc(status[key]) for key in ("created_at", "updated_at") if status.get(key))
            if when <= cutoff:
                ci.append({"id": status["id"], "at": when.isoformat(), "head": sha})
    return {**ident, "versions": versions, "notes": notes, "ci": ci, "ci_missing": missing,
            "states": [{"at": when.isoformat(), "state": state} for when, state in sorted(set(states)) if when <= cutoff],
            "review_page_size": PAGE_SIZE, "requests": log}


def collect(root, registry):
    path = root/"histories.jsonl"
    previous = {(row["project"], row["id"]) for row in
                (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines())} if path.exists() else set()
    pending = [scope for scope in registry["scopes"] if (scope["project"], scope["id"]) not in previous]
    with ThreadPoolExecutor(max_workers=8) as pool, path.open("a", encoding="utf-8") as stream:
        jobs = [pool.submit(history, scope) for scope in pending]
        for number, job in enumerate(as_completed(jobs), 1):
            stream.write(json.dumps(job.result())+"\n")
            stream.flush()
            if number % 20 == 0:
                print("Archived", number, "of", len(pending), flush=True)


if __name__ == "__main__":
    study, stage = Path(sys.argv[1]), sys.argv[2]
    signature = digest(study/"protocol.json")
    assert signature == (study/"protocol.sha256").read_text().strip()
    if stage == "freeze":
        freeze(study, load(study/"protocol.json"), signature)
    else:
        assert stage == "collect"
        scopes = load(study/"scopes.json")
        assert signature == scopes["protocol_sha256"]
        assert digest(study/"scopes.json") == (study/"scopes.sha256").read_text().strip()
        collect(study, scopes)
