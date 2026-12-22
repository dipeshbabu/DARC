"""Freeze selected public review scopes and collect timestamped receipt events."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from subprocess import TimeoutExpired, run
from time import sleep, time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


GITHUB = "https://api.github.com"
GERRIT = "https://review.opendev.org"
VOTE = re.compile(r"(?<![\w-])(Verified|Workflow)([+-]\d+|\b0\b)")
RESET = re.compile(r"(?<!\w)-(Verified|Workflow)(?![\w+-])")
PATCH = re.compile(r"^Patch Set (\d+):([^\n]*)")


def utc(value):
    stamp = datetime.fromisoformat(value)
    return stamp if stamp.tzinfo else stamp.replace(tzinfo=timezone.utc)


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def fetch(url, params=None):
    if params:
        url += "?" + urlencode(params, doseq=True)
    request = Request(url, headers={"Accept": "application/json", "User-Agent": "DARC-public-review-replay"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=40) as response:
                payload = response.read()
                more = 'rel="next"' in response.headers.get("Link", "")
            break
        except HTTPError as error:
            reset = error.headers.get("X-RateLimit-Reset")
            if error.code not in (403, 429) or error.headers.get("X-RateLimit-Remaining") != "0" or not reset:
                raise
            pause = max(1, float(reset) - time() + 1)
            if attempt == 2 or pause > 65:
                raise
            sleep(pause)
    body = payload.split(b"\n", 1)[1] if payload.startswith(b")]}'") else payload
    return json.loads(body), sha256(payload).hexdigest(), more


def github_candidates(project, first, stop):
    last = date.fromisoformat(stop) - timedelta(days=1)
    query = f"repo:{project} is:pr created:{first}..{last}"
    found = []
    for page in range(1, 11):
        result, _, more = fetch(f"{GITHUB}/search/issues", {
            "q": query, "sort": "created", "order": "asc", "per_page": 100, "page": page,
        })
        if result["incomplete_results"] or result["total_count"] > 1000:
            raise RuntimeError(f"Incomplete GitHub candidate listing for {first}")
        found.extend({"id": item["number"], "created": utc(item["created_at"]).isoformat(),
                      "url": item["html_url"]} for item in result["items"])
        if not more:
            return found
    raise RuntimeError(f"GitHub candidate pagination did not finish for {first}")


def gerrit_candidates(project, first):
    found = []
    start = 0
    while True:
        page, _, _ = fetch(f"{GERRIT}/changes/", {
            "q": f"project:{project} branch:master after:{first}",
            "n": 200, "S": start,
        })
        found.extend({"id": item["_number"], "created": utc(item["created"]).isoformat(),
                      "url": f"{GERRIT}/c/{project}/+/{item['_number']}"} for item in page)
        if not page or not page[-1].get("_more_changes"):
            return found
        start += len(page)


def freeze_scopes(root, protocol, digest):
    candidates = {}
    scopes = []
    for name, project in protocol["projects"].items():
        if name == "nova":
            first = min(protocol["sample"][split][0] for split in ("prior", "test"))
            entries = gerrit_candidates(project["project"], first)
        for split in ("prior", "test"):
            first, stop, limit = protocol["sample"][split]
            if name == "website":
                entries = github_candidates(project["project"], first, stop)
            matching = sorted({(item["created"], item["id"]): item for item in entries
                               if first <= item["created"][:10] < stop}.values(),
                              key=lambda item: (item["created"], item["id"]))
            count = min(limit, len(matching))
            selected = [matching[(2 * i + 1) * len(matching) // (2 * count)] for i in range(count)]
            candidates[f"{name}/{split}"] = len(matching)
            for index, item in enumerate(selected):
                scopes.append({**item, "source": name, "project": project["project"],
                               "split": split, "pair": index // 2, "slot": index % 2,
                               "receipts": project["required"]})
            print(name, split, len(matching), count, flush=True)
    manifest = {"protocol_sha256": digest, "candidate_counts": candidates, "scopes": scopes}
    path = root / "scopes.json"
    save(path, manifest)
    (root / "scopes.sha256").write_text(sha256(path.read_bytes()).hexdigest() + "\n", encoding="utf-8")
    return manifest


def github_events(scope, end, projection, github_cli=False):
    events = []
    digests = []

    def pages():
        endpoint = f"/repos/{scope['project']}/issues/{scope['id']}/timeline"
        if github_cli:
            result = run(["rtk", "proxy", "gh", "api", "--method", "GET", "--paginate", "--slurp",
                          endpoint + "?per_page=100"], capture_output=True, timeout=90)
            if result.returncode:
                raise ValueError("Authenticated GitHub CLI timeline request failed")
            for rows in json.loads(result.stdout):
                digest = sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
                yield rows, digest
            return
        for page in range(1, 101):
            rows, digest, more = fetch(GITHUB + endpoint, {"per_page": 100, "page": page})
            yield rows, digest
            if not more:
                return
        raise ValueError("Timeline pagination exceeded 100 pages")

    for rows, digest in pages():
        digests.append(digest)
        for item in rows:
            label = item.get("label", {}).get("name")
            action = item.get("event")
            if action not in ("labeled", "unlabeled") or label not in scope["receipts"]:
                continue
            at = utc(item["created_at"])
            actor = (item.get("actor") or {}).get("login", "")
            if at <= end and (action == "unlabeled" or actor in projection["accepted_prow_bots"]):
                events.append({"at": at.isoformat(), "kind": action, "label": label, "event": item["id"]})
    events.sort(key=lambda event: (event["at"], event["event"]))
    return events, digests


def gerrit_events(scope, end, projection):
    case, digest, _ = fetch(f"{GERRIT}/changes/{scope['id']}/detail", {
        "o": ["ALL_REVISIONS", "MESSAGES", "DETAILED_ACCOUNTS"],
    })
    return project_gerrit_events(scope, end, projection, case), [digest]


def project_gerrit_events(scope, end, projection, case):
    assert case["_number"] == scope["id"] and case["project"] == scope["project"]
    events = []
    for revision in case["revisions"].values():
        at = utc(revision["created"])
        if at <= end:
            events.append({"at": at.isoformat(), "kind": "patch", "patch": revision["_number"]})
    actors = {}
    for item in case["messages"]:
        at = utc(item["date"])
        if at > end:
            continue
        patch = item.get("_revision_number")
        text = item["message"]
        vote_line = PATCH.match(text)
        if vote_line and int(vote_line[1]) == patch:
            author = item.get("author") or {}
            account = author.get("_account_id")
            votes = VOTE.findall(vote_line[2]) + [(name, "0") for name in RESET.findall(vote_line[2])]
            for name, value in votes:
                if account is None or (name == "Verified" and author.get("username") != projection["verified_voter"]):
                    continue
                actor = actors.setdefault(account, len(actors) + 1)
                events.append({"at": at.isoformat(), "kind": "vote", "event": item["id"],
                               "patch": patch, "actor": actor, "label": name, "value": int(value)})
        if "deletevote" in item.get("tag", "").casefold() or text.startswith("Removed "):
            for label in ("Verified", "Workflow"):
                if label in text:
                    events.append({"at": at.isoformat(), "kind": "clear", "event": item["id"],
                                   "patch": patch, "label": label})
    events.sort(key=lambda event: (event["at"], event["kind"] != "patch"))
    return events


def collect(scope, end, projection, projection_digest, github_cli):
    try:
        if scope["source"] == "website":
            events, source_hashes = github_events(scope, end, projection["website"], github_cli)
        else:
            events, source_hashes = gerrit_events(scope, end, projection["nova"])
        return {"source": scope["source"], "id": scope["id"], "events": events,
                "source_hashes": source_hashes, "through": end.isoformat(), "projection_sha256": projection_digest}
    except (HTTPError, URLError, TimeoutError, TimeoutExpired, KeyError, ValueError) as error:
        return {"source": scope["source"], "id": scope["id"],
                "error": f"{type(error).__name__}: {error}"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--scopes-only", action="store_true")
    parser.add_argument("--project", choices=("website", "nova"))
    parser.add_argument("--github-cli", action="store_true", help="Read public GitHub timelines with an existing gh login")
    args = parser.parse_args()
    root = args.study
    raw = (root / "protocol.json").read_bytes()
    digest = sha256(raw).hexdigest()
    assert digest == (root / "protocol.sha256").read_text().strip()
    protocol = json.loads(raw)
    projection_raw = (root / "source_projection.json").read_bytes()
    projection = json.loads(projection_raw)
    assert projection["protocol_sha256"] == digest
    projection_digest = sha256(projection_raw).hexdigest()
    if not (root / "scopes.json").exists():
        freeze_scopes(root, protocol, digest)
    if args.scopes_only:
        return

    raw = (root / "scopes.json").read_bytes()
    assert sha256(raw).hexdigest() == (root / "scopes.sha256").read_text().strip()
    scopes = json.loads(raw)
    assert scopes["protocol_sha256"] == digest
    cases = scopes["scopes"]
    anchors = {}
    for scope in cases:
        key = scope["source"], scope["split"], scope["pair"]
        anchors[key] = max(utc(scope["created"]), anchors.get(key, datetime.min.replace(tzinfo=timezone.utc)))
    horizon = timedelta(hours=max(protocol["checkpoint_hours"]))
    path = root / "timelines.json"
    prior = json.loads(path.read_bytes()) if path.exists() else []
    by_case = {(row["source"], row["id"]): row for row in prior}
    pending = [scope for scope in cases if (args.project is None or scope["source"] == args.project)
               and by_case.get((scope["source"], scope["id"]), {}).get("projection_sha256") != projection_digest]
    ends = [anchors[case["source"], case["split"], case["pair"]] + horizon for case in pending]
    with ThreadPoolExecutor(max_workers=4) as workers:
        for row in workers.map(collect, pending, ends, [projection] * len(pending), [projection_digest] * len(pending),
                               [args.github_cli] * len(pending)):
            by_case[row["source"], row["id"]] = row
            if "error" in row:
                print(row, flush=True)
    save(path, [by_case[key] for case in cases if (key := (case["source"], case["id"])) in by_case])
    print("Timeline status", dict(Counter((row["source"], "error" not in row) for row in by_case.values())))


if __name__ == "__main__":
    main()
