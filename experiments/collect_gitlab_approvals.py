"""Freeze and collect public GitLab review histories for a matched replay."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
from threading import Lock
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlencode, urlsplit
from urllib.request import Request, urlopen

from experiments.collect_expiring_approvals import digest, load
from experiments.fetch_observed_approvals import save, utc


API = "https://gitlab.com/api/v4"
PACE = Lock()
next_request = 0.0


def request(path, log, kind, *, web=False, api=API, **params):
    global next_request
    while True:
        with PACE:
            delay = next_request-monotonic()
            if delay <= 0:
                next_request = monotonic() + 0.20
                break
        sleep(delay)
    query = "?" + urlencode(params) if params else ""
    origin = "https://gitlab.com" if web else api
    req = Request(origin+path+query, headers={"Accept":"application/json", "User-Agent":"DARC-public-review-replay"})
    start = monotonic()
    row = {"kind":kind, "path":path, "page":params.get("page",1)}
    if "diff_id" in params:
        row["diff_id"] = params["diff_id"]
    try:
        with urlopen(req, timeout=25) as response:
            payload = response.read()
            row.update(code=response.status, bytes=len(payload), sha256=sha256(payload).hexdigest())
            return json.loads(payload), response.headers.get("X-Next-Page", ""), response.headers.get("Link", "")
    except HTTPError as error:
        row["code"] = error.code
        if error.code == 429:
            received = monotonic()
            try:
                delay = int(error.headers.get("Retry-After", "30"))
            except ValueError:
                delay = 30
            row["retry_after_seconds"] = delay
            with PACE:
                next_request = max(next_request, received+max(1,delay))
        raise
    finally:
        row["seconds"] = round(monotonic()-start, 4)
        log.append(row)


def pages(path, log, kind, *, page_limit=40, **params):
    output = []
    for page in range(1, page_limit + 1):
        batch, next_page, links = request(path, log, kind, per_page=100, page=page, **params)
        if not isinstance(batch, list):
            raise ValueError("expected a paginated list")
        output.extend(batch)
        if not next_page and 'rel="next"' not in links and len(batch) < 100:
            return output
    raise ValueError(f"pagination exceeded {page_limit} pages")


def freeze(root, protocol, signature):
    scopes, counts, requests = [], {}, []
    windows = [(project, number, split, first, end, cap)
               for project, number in protocol["projects"].items()
               for split, (first, end, cap) in protocol["creation_windows_utc"].items()]

    def index_window(window):
        _, number, _, first, end, _ = window
        return pages(f"/projects/{number}/merge_requests", requests, "index", page_limit=100,
                     scope="all", state="all", created_after=f"{first}T00:00:00Z",
                     created_before=f"{end}T00:00:00Z", order_by="created_at", sort="asc")

    with ThreadPoolExecutor(max_workers=len(windows)) as pool:
        for (project, number, split, first, end, cap), index in zip(windows, pool.map(index_window,windows)):
            unique = {item["iid"]:item for item in index if first <= item["created_at"][:10] < end}
            candidates = sorted(unique.values(), key=lambda item:(utc(item["created_at"]),item["iid"]))
            count = min(cap,len(candidates))
            chosen = [candidates[(2*i+1)*len(candidates)//(2*count)] for i in range(count)]
            counts[f"{project}/{split}"] = {"candidates":len(candidates),"selected":count-count%3}
            for block in range(count//3):
                trio = chosen[3*block:3*block+3]
                origin = max(utc(item["created_at"]) for item in trio).isoformat()
                for slot,item in enumerate(trio):
                    scopes.append({"project":project,"project_id":number,"id":item["iid"],
                                   "created":item["created_at"],"origin":origin,"split":split,"block":block,"slot":slot})
            print(project,split,counts[f"{project}/{split}"],flush=True)
    path = root/"scopes.json"
    save(path,{"protocol_sha256":signature,"frozen_at":datetime.now(timezone.utc).isoformat(),
               "scopes":scopes,"counts":counts,"index_requests":requests})
    (root/"scopes.sha256").write_text(digest(path)+"\n",encoding="utf-8")


def approval_notes(raw, end):
    annotations, actors = [], {}
    for note in raw:
        at = utc(note["created_at"])
        if at > end:
            continue
        kind, actor = "other", None
        if note.get("system"):
            message = note["body"].strip().casefold()
            if message in {"approved this merge request", "unapproved this merge request"}:
                user = (note.get("author") or {}).get("id")
                if user is not None:
                    actor = actors.setdefault(user,len(actors)+1)
                    kind = "approve" if message.startswith("approved") else "withdraw"
            elif message.startswith(("reset approvals", "reset the approvals", "removed all approvals")):
                kind = "reset"
        annotations.append({"id":note["id"],"at":at.isoformat(),"kind":kind,"actor":actor})
    return sorted(annotations,key=lambda row:(utc(row["at"]),row["id"]))


def public_history(scope, meta, end, log):
    endpoint = f"/{scope['project']}/-/merge_requests/{scope['id']}"
    diff_path = endpoint+"/diffs"
    payload, _, _ = request(diff_path, log, "web_versions", web=True)
    versions = []
    for version in payload["merge_request_diffs"]:
        at = utc(version["created_at"])
        if at > end:
            continue
        address = urlsplit(version["version_path"])
        if address.path != diff_path:
            raise ValueError("unexpected version URL in public diff list")
        ident = int(parse_qs(address.query)["diff_id"][0])
        head = (meta.get("diff_refs") or {}).get("head_sha") if version["latest"] else None
        short = version["short_commit_sha"] or ""
        if head and (not short or not head.startswith(short)):
            head = None
        versions.append({"id": ident, "at": at.isoformat(), "head": head, "short": short})
    discussions, _, links = request(endpoint+"/discussions.json", log, "web_discussions", web=True)
    if not isinstance(discussions, list) or 'rel="next"' in links:
        raise ValueError("incomplete public discussion archive")
    raw = {note["id"]: {**note, "body": note["note"]} for thread in discussions for note in thread["notes"]
           if note.get("system") and not note.get("internal") and not note.get("confidential")
           and note.get("noteable_type") == "MergeRequest" and note.get("noteable_iid") == scope["id"]}
    states = [(utc(note["created_at"]), note["body"].strip().casefold()) for note in raw.values()
              if note["body"].strip().casefold() in {"closed", "reopened", "merged"}]
    return versions, states, approval_notes(raw.values(), end)


def history(scope):
    ident = {"project":scope["project"],"id":scope["id"]}
    endpoint = f"/projects/{scope['project_id']}/merge_requests/{scope['id']}"
    diff_path = f"/{scope['project']}/-/merge_requests/{scope['id']}/diffs"
    end = utc(scope["origin"]) + timedelta(hours=168)
    log = []
    unavailable = (URLError, TimeoutError, ValueError, KeyError)
    for attempt in (1,2):
        try:
            meta,_,_ = request(endpoint,log,"lifecycle")
            assert meta["iid"] == scope["id"] and meta["project_id"] == scope["project_id"]
            versions, states, notes = public_history(scope, meta, end, log)
            if not versions:
                raise ValueError("no diff version in horizon")
            versions.sort(key=lambda row:(utc(row["at"]),row["id"]))
            states.extend((utc(meta[field]), state) for field,state in (("merged_at","merged"),("closed_at","closed"))
                          if meta.get(field))
            if meta["state"] in {"merged","closed"} and not any(state in {"merged","closed"} for _,state in states):
                raise ValueError("closed request without closure timestamp")
            break
        except unavailable as error:
            if attempt == 2:
                return {**ident,"error":f"{type(error).__name__}: {error}","requests":log}
    ci, missing = [], 0
    try:
        listed = pages(endpoint+"/pipelines",log,"pipeline_list")
    except unavailable:
        listed = []
        missing += 1
    success_heads = {row["sha"] for row in listed if row.get("status") == "success" and row.get("sha")}
    for version in versions:
        if version["head"]:
            continue
        if version["short"] and not any(sha.startswith(version["short"]) for sha in success_heads):
            continue
        try:
            detail, _, _ = request(diff_path, log, "web_version_detail", web=True, diff_id=version["id"])
            refs = {file.get("diff_refs", {}).get("head_sha") for file in detail.get("diff_files", [])
                    if file.get("diff_refs")}
            refs.discard(None)
            if (len(refs) == 1 and utc(detail["merge_request_diff"]["created_at"]) == utc(version["at"])
                    and next(iter(refs)).startswith(version["short"])):
                version["head"] = refs.pop()
            else:
                missing += 1
        except unavailable:
            missing += 1
    heads = {row["head"] for row in versions}
    for row in listed:
        if row.get("sha") not in heads or row.get("status") != "success":
            continue
        if row.get("created_at") and utc(row["created_at"]) > end:
            continue
        try:
            pipeline,_,_ = request(f"/projects/{int(row.get('project_id') or scope['project_id'])}/pipelines/{int(row['id'])}",log,"pipeline")
            finish = pipeline.get("finished_at")
            if pipeline.get("status") == "success" and pipeline.get("sha") == row["sha"] and finish and utc(finish) <= end:
                ci.append({"id":pipeline["id"],"at":utc(finish).isoformat(),"head":row["sha"]})
        except unavailable:
            missing += 1
    return {**ident,"versions":versions,"notes":notes,"ci":ci,"ci_missing":missing,
            "states":[{"at":when.isoformat(),"state":state} for when,state in sorted(set(states)) if when<=end],
            "requests":log}


def collect(root, registry):
    path = root/"histories.jsonl"
    previous = set()
    if path.exists():
        previous = {(row["project"],row["id"]) for row in (json.loads(line) for line in path.read_text().splitlines())}
    pending = [s for s in registry["scopes"] if (s["project"],s["id"]) not in previous]
    with ThreadPoolExecutor(max_workers=12) as pool, path.open("a",encoding="utf-8") as stream:
        for number,row in enumerate(pool.map(history,pending),1):
            stream.write(json.dumps(row)+"\n")
            stream.flush()
            if number%20==0:
                print("Archived",number,"of",len(pending),flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("stage",choices=("freeze","collect"))
    args=cli.parse_args()
    root=args.root
    signature=digest(root/"protocol.json")
    assert signature==(root/"protocol.sha256").read_text().strip()
    if args.stage=="freeze":
        assert not (root/"scopes.json").exists()
        freeze(root,load(root/"protocol.json"),signature)
    else:
        registry=load(root/"scopes.json")
        assert signature==registry["protocol_sha256"]
        assert digest(root/"scopes.json")== (root/"scopes.sha256").read_text().strip()
        assert digest(root/"archive_amendment.json") == (root/"archive_amendment.sha256").read_text().strip()
        collect(root,registry)


if __name__=="__main__":
    main()
