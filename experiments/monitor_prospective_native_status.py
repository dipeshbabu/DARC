"""Enroll public PRs and record native status and review events without writes."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
from subprocess import run
from threading import Lock
from time import perf_counter, sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from experiments.fetch_observed_approvals import save, utc


def now():
    return datetime.now(timezone.utc)


class PublicReads:
    def __init__(self, limit):
        result = run(["gh", "auth", "token"], capture_output=True, text=True, timeout=12)
        if result.returncode:
            raise RuntimeError("Authenticated GitHub read access unavailable")
        self._headers = {"Authorization": "Bearer " + result.stdout.strip(),
                         "Accept": "application/vnd.github+json", "User-Agent": "DARC-prospective-observer"}
        self.limit, self.count, self.lock = limit, 0, Lock()

    def read(self, path, kind, log, **query):
        assert path.startswith("/repos/")
        with self.lock:
            if self.count >= self.limit:
                raise ValueError("collection request cap reached")
            self.count += 1
        request = Request("https://api.github.com" + path + ("?" + urlencode(query) if query else ""),
                          headers=self._headers, method="GET")
        start, began = now(), perf_counter()
        trace = {"kind": kind, "started_at": start.isoformat(), "page": query.get("page", 1)}
        try:
            with urlopen(request, timeout=12) as response:
                payload = response.read()
                trace.update(code=response.status, bytes=len(payload), sha256=sha256(payload).hexdigest())
                return json.loads(payload)
        except HTTPError as error:
            trace["code"] = error.code
            raise ValueError(f"HTTP {error.code}") from error
        except (URLError, TimeoutError) as error:
            trace["error"] = type(error).__name__
            raise ValueError(type(error).__name__) from error
        finally:
            trace.update(received_at=now().isoformat(), elapsed_seconds=round(perf_counter()-began, 6))
            log.append(trace)

    def pages(self, path, kind, log, limit, field=None, **query):
        records = []
        for page in range(1, limit + 1):
            response = self.read(path, kind, log, per_page=100, page=page, **query)
            entries = response if field is None else response[field]
            records.extend(entries)
            if len(entries) < 100:
                return records
        raise ValueError(f"{kind} pagination exceeded frozen limit")


def enroll(api, protocol, path, digest):
    scopes, requests = [], []
    for domain, source in protocol["projects"].items():
        selected = []
        for page in range(1, protocol["max_pages_per_resource"] + 1):
            records = api.read(f"/repos/{source['repo']}/pulls", "enrollment", requests, state="open",
                               sort="created", direction="desc", per_page=100, page=page)
            selected.extend(item for item in records if not item["draft"])
            if len(selected) >= 24 or len(records) < 100:
                break
        selected = selected[:24]
        size = protocol["portfolio_size"]
        for rank, item in enumerate(selected[:len(selected)//size*size]):
            scopes.append({**source, "domain": domain, "id": item["number"], "head": item["head"]["sha"],
                           "created": item["created_at"], "portfolio": rank//size, "slot": rank%size})
        print(domain, len(selected)//size*size, "frozen heads", flush=True)
    start = now()
    cutoff = start + timedelta(seconds=protocol["observation_seconds"])
    evidence = {"protocol_sha256": digest, "enrolled_at": start.isoformat(), "cutoff": cutoff.isoformat(),
                "scopes": scopes, "enrollment_requests": requests}
    save(path, evidence)
    path.with_suffix(".sha256").write_text(sha256(path.read_bytes()).hexdigest()+"\n", encoding="utf-8")
    return evidence


def capture(api, scope, protocol, cutoff):
    resource = f"/repos/{scope['repo']}"
    pull = f"{resource}/pulls/{scope['id']}"
    frozen = scope["head"]
    pages = protocol["max_pages_per_resource"]
    calls, errors = [], {}
    row = {"domain": scope["domain"], "id": scope["id"], "requests": calls, "errors": errors}

    def observe(kind, action):
        if now() >= cutoff:
            errors[kind] = "cutoff reached"
            return None
        try:
            return action()
        except (ValueError, KeyError) as error:
            errors[kind] = str(error) if isinstance(error, ValueError) else "invalid response schema"
            return None

    current = observe("head", lambda: api.read(pull, "head", calls))
    if current is None:
        return row
    row.update(observed_head=current["head"]["sha"], head_observed_at=calls[-1]["received_at"])
    if row["observed_head"] != frozen:
        return row

    status_path = f"{resource}/commits/{frozen}"
    if scope["signal"] == "tide":
        statuses = observe("status", lambda: api.pages(status_path+"/statuses", "status", calls, pages))
        if statuses is not None:
            row["signals"] = [{"event": str(item["id"]), "at": item["created_at"]}
                              for item in statuses if item["context"] == "tide" and item["state"] == "success"]
            row["status_observed_at"] = calls[-1]["received_at"]
    else:
        statuses = observe("status", lambda: api.pages(status_path+"/check-runs", "status", calls, pages,
                                                      field="check_runs", filter="all"))
        if statuses is not None:
            row["signals"] = [{"event": str(item["id"]), "at": item["completed_at"]}
                              for item in statuses if item.get("completed_at") and item["conclusion"] == "success"
                              and (item.get("app") or {}).get("slug") == "github-actions"]
            row["status_observed_at"] = calls[-1]["received_at"]

    if scope["receipt"] == "prow_labels":
        events = observe("receipt", lambda: api.pages(f"{resource}/issues/{scope['id']}/timeline", "receipt", calls, pages))
        if events is not None:
            row["receipts"] = [{"event": str(item["id"]), "at": item["created_at"], "kind": item["event"],
                                "label": item["label"]["name"]}
                               for item in events if item.get("event") in ("labeled", "unlabeled")
                               and item.get("label", {}).get("name") in ("approved", "lgtm")
                               and (item["event"] == "unlabeled" or (item.get("actor") or {}).get("login") in protocol["prow_bots"])]
            row["receipt_observed_at"] = calls[-1]["received_at"]
    else:
        reviews = observe("receipt", lambda: api.pages(pull+"/reviews", "receipt", calls, pages))
        if reviews is not None:
            row["receipts"] = [{"event": str(item["id"]), "at": item["submitted_at"],
                                "eligible": item["state"] == "APPROVED" and item["author_association"] in protocol["roles"]}
                               for item in reviews if item.get("submitted_at") and item.get("commit_id") == frozen
                               and (item.get("user") or {}).get("type") == "User"]
            row["receipt_observed_at"] = calls[-1]["received_at"]
    return row


def monitor(root):
    protocol_path = root / "protocol.json"
    digest = sha256(protocol_path.read_bytes()).hexdigest()
    digest_path = root / "protocol.sha256"
    if not digest_path.exists():
        digest_path.write_text(digest+"\n", encoding="utf-8")
    assert digest == digest_path.read_text().strip()
    protocol = json.loads(protocol_path.read_bytes())
    scope_file = root / "scopes.json"
    journal = root / "observations.jsonl"
    if scope_file.exists():
        assert sha256(scope_file.read_bytes()).hexdigest() == scope_file.with_suffix(".sha256").read_text().strip()
        enrollment = json.loads(scope_file.read_bytes())
        assert enrollment["protocol_sha256"] == digest
        prior = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()] if journal.exists() else []
    else:
        api = PublicReads(protocol["max_collection_requests"])
        enrollment = enroll(api, protocol, scope_file, digest)
        prior = []
    api = PublicReads(protocol["max_collection_requests"])
    api.count = len(enrollment["enrollment_requests"]) + sum(len(item["requests"]) for item in prior)
    start, cutoff = utc(enrollment["enrolled_at"]), utc(enrollment["cutoff"])
    retired = {(r["domain"], r["id"]) for r in prior if r.get("observed_head") and r["observed_head"] !=
               next(s["head"] for s in enrollment["scopes"] if (s["domain"], s["id"]) == (r["domain"], r["id"]))}
    previous_rounds = {r["scheduled_seconds"] for r in prior}
    print("Enrolled", len(enrollment["scopes"]), "objects. Fixed cutoff", cutoff.isoformat(), flush=True)
    with ThreadPoolExecutor(max_workers=12) as workers, journal.open("a", encoding="utf-8") as stream:
        for offset in range(0, protocol["observation_seconds"], protocol["poll_period_seconds"]):
            if offset in previous_rounds:
                continue
            due = start+timedelta(seconds=offset)
            if offset and now() > due+timedelta(seconds=protocol["poll_period_seconds"]):
                continue
            if now() < due:
                sleep((due-now()).total_seconds())
            if now() >= cutoff:
                break
            active = [s for s in enrollment["scopes"] if (s["domain"],s["id"]) not in retired]
            for scope, row in zip(active, workers.map(lambda s: capture(api,s,protocol,cutoff),active),strict=True):
                if row.get("observed_head") and row["observed_head"] != scope["head"]:
                    retired.add((scope["domain"],scope["id"]))
                stream.write(json.dumps({"scheduled_seconds": offset, **row})+"\n")
                stream.flush()
            print("Poll",offset,"seconds;",len(active),"scopes;",len(retired),"retired;",api.count,"requests",flush=True)
    duration=(cutoff-now()).total_seconds()
    if duration>0:
        sleep(duration)
    save(root / "collection_complete.json", {"cutoff": cutoff.isoformat(), "completed_at": now().isoformat(),
         "scope_sha256": sha256(scope_file.read_bytes()).hexdigest(),
         "observations_sha256": sha256(journal.read_bytes()).hexdigest(), "requests":api.count})


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    monitor(cli.parse_args().root)
