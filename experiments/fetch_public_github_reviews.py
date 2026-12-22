"""Collect a frozen cohort and native review histories using only public GET endpoints."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from hashlib import sha256
import json
from pathlib import Path
from subprocess import TimeoutExpired, run
from urllib.parse import urlencode

from experiments.fetch_observed_approvals import save, utc


def get(path, params=None):
    endpoint = path + ("?" + urlencode(params) if params else "")
    for _ in range(3):
        try:
            payload = run(["rtk", "proxy", "gh", "api", "--method", "GET", endpoint],
                          capture_output=True, timeout=35)
        except TimeoutExpired:
            continue
        if payload.returncode == 0:
            return json.loads(payload.stdout), sha256(payload.stdout).hexdigest()
    raise RuntimeError("GitHub GET failed after three attempts")


def candidates(repo, first, stop):
    start, end = date.fromisoformat(first), date.fromisoformat(stop)
    found = {}
    while start < end:
        next_start = min(start + timedelta(days=5), end)
        q = f"repo:{repo} is:pr created:{start}..{next_start - timedelta(days=1)}"
        for page in range(1, 11):
            result, _ = get("/search/issues", {
                "q": q, "sort": "created", "order": "asc", "per_page": 100, "page": page})
            if result["incomplete_results"] or result["total_count"] > 1000:
                raise RuntimeError(f"Incomplete public candidate index for {repo} at {start}")
            for item in result["items"]:
                found[item["number"]] = {"id": item["number"], "created_at": item["created_at"],
                                         "url": item["html_url"]}
            if len(result["items"]) < 100 or page * 100 >= result["total_count"]:
                break
        start = next_start
    return sorted(found.values(), key=lambda item: (utc(item["created_at"]), item["id"]))


def spaced(items, count):
    size = min(len(items), count)
    return [items[(2 * i + 1) * len(items) // (2 * size)] for i in range(size)]


def metadata(candidate, project):
    endpoint = f"/repos/{project['repo']}/pulls/{candidate['id']}"
    try:
        case, digest = get(endpoint)
        source_hashes = [digest]
        scopes = project["paths"]
        match = None
        for page in range(1, 31):
            files, digest = get(endpoint + "/files", {"per_page": 100, "page": page})
            source_hashes.append(digest)
            match = next((item["filename"] for item in files
                          if any(item["filename"].startswith(prefix) for prefix in scopes)), None)
            if match or len(files) < 100:
                break
        if match is None:
            return {**candidate, "excluded": "no_matching_path"}
        assert case["number"] == candidate["id"]
        assert case["base"]["repo"]["full_name"].casefold() == project["repo"].casefold()
        return {**candidate, "revision": case["head"]["sha"], "path_witness": match, "source_hashes": source_hashes}
    except (RuntimeError, KeyError, ValueError) as error:
        return {**candidate, "excluded": "metadata_unavailable", "error": type(error).__name__}


def freeze(root, protocol, digest, workers):
    roster, counts = [], {}
    indexed = {}
    for domain, project in protocol["projects"].items():
        for split, (first, stop, target) in protocol["cohorts"].items():
            index = candidates(project["repo"], first, stop)
            selected = spaced(index, target * 3 // 2)
            metadata_rows = list(workers.map(lambda item: metadata(item, project), selected))
            eligible = [item for item in metadata_rows if "excluded" not in item]
            cases = spaced(eligible, target)
            name = f"{domain}/{split}"
            indexed[name] = metadata_rows
            counts[name] = {"in_index": len(index), "screened": len(selected), "matched_paths": len(eligible),
                            "selected": len(cases), "excluded": dict(Counter(row["excluded"] for row in metadata_rows
                                                                           if "excluded" in row))}
            print(name, counts[name], flush=True)
            roster.extend({**case, "domain": domain, "split": split, "repo": project["repo"],
                           "pair": i // 2, "slot": i % 2} for i, case in enumerate(cases))
            save(root / "metadata_screen.json", indexed)
    record = {"protocol_sha256": digest, "scopes": roster, "counts": counts}
    path = root / "scopes.json"
    save(path, record)
    (root / "scopes.sha256").write_text(sha256(path.read_bytes()).hexdigest() + "\n", encoding="utf-8")


def review_records(scope):
    key = {"domain": scope["domain"], "id": scope["id"]}
    endpoint = f"/repos/{scope['repo']}/pulls/{scope['id']}/reviews"
    records, source_hashes = [], []
    try:
        for page in range(1, 101):
            rows, digest = get(endpoint, {"per_page": 100, "page": page})
            source_hashes.append(digest)
            records.extend({"review_id": row["id"], "submitted_at": row["submitted_at"],
                            "state": row["state"], "revision": row.get("commit_id"),
                            "human": (row.get("user") or {}).get("type") == "User",
                            "association": row["author_association"]}
                           for row in rows if row.get("submitted_at"))
            if len(rows) < 100:
                return {**key, "events": records, "source_hashes": source_hashes}
        raise RuntimeError("Incomplete review history")
    except (RuntimeError, KeyError, ValueError) as error:
        return {**key, "error": type(error).__name__}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--scopes-only", action="store_true")
    args = parser.parse_args()
    root = args.study
    blob = (root / "protocol.json").read_bytes()
    digest = sha256(blob).hexdigest()
    assert digest == (root / "protocol.sha256").read_text().strip()
    scope_path = root / "scopes.json"
    with ThreadPoolExecutor(max_workers=6) as workers:
        if not scope_path.exists():
            freeze(root, json.loads(blob), digest, workers)
        if args.scopes_only:
            return
        frozen = scope_path.read_bytes()
        assert sha256(frozen).hexdigest() == (root / "scopes.sha256").read_text().strip()
        manifest = json.loads(frozen)
        assert manifest["protocol_sha256"] == digest
        history_path = root / "reviews.json"
        captured = json.loads(history_path.read_bytes()) if history_path.exists() else []
        by_case = {(row["domain"], row["id"]): row for row in captured}
        pending = [scope for scope in manifest["scopes"]
                   if "events" not in by_case.get((scope["domain"], scope["id"]), {})]
        for row in workers.map(review_records, pending):
            by_case[row["domain"], row["id"]] = row
            if "error" in row:
                print("Review history unavailable", row["domain"], row["id"], flush=True)
            if len(by_case) % 12 == 0:
                save(history_path, list(by_case.values()))
        save(history_path, list(by_case.values()))
        print("Review histories", dict(Counter((row["domain"], "events" in row) for row in by_case.values())))


if __name__ == "__main__":
    main()
