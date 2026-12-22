"""Observe public GitHub state and receipts for the fixed prospective study."""

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from threading import Lock
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from experiments.collect_expiring_approvals import digest, load
from experiments.fetch_observed_approvals import save, utc
from experiments.monitor_prospective_native_status import now


STATUS = "number state isDraft headRefOid commits(last:1){nodes{commit{oid statusCheckRollup{state}}}}"
REVIEWS = "latestOpinionatedReviews(first:30,writersOnly:true){pageInfo{hasNextPage} nodes{id state submittedAt commit{oid}}}"


class PublicQueries:
    def __init__(self, cap):
        result = subprocess.run(["gh", "auth", "token", "--hostname", "github.com"], capture_output=True,
                                text=True, timeout=12, creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        if result.returncode or not result.stdout.strip():
            raise RuntimeError("Authenticated GitHub public read access unavailable")
        self.headers = {"Authorization": "Bearer "+result.stdout.strip(), "Content-Type": "application/json",
                        "User-Agent": "DARC-prospective-shadow"}
        self.cap, self.count, self.next_at, self.lock = cap, 0, 0.0, Lock()

    def query(self, selection, limit):
        while now() < limit:
            with self.lock:
                delay = self.next_at - monotonic()
                if delay <= 0:
                    if self.count >= self.cap:
                        return None, None
                    self.count += 1
                    self.next_at = monotonic() + 0.20
                    break
            sleep(min(max(0, (limit-now()).total_seconds()), delay))
        else:
            return None, None
        document = "query {"+selection+" rateLimit{cost remaining resetAt} }"
        body = json.dumps({"query": document}).encode()
        request = Request("https://api.github.com/graphql", data=body, headers=self.headers, method="POST")
        trace = {"started_at": now().isoformat(), "query_sha256": sha256(body).hexdigest()}
        data = None
        try:
            with urlopen(request, timeout=18) as response:
                payload = response.read()
                trace.update(code=response.status, bytes=len(payload), body_sha256=sha256(payload).hexdigest())
                parsed = json.loads(payload)
                data = parsed.get("data")
                if parsed.get("errors"):
                    trace["graphql_errors"] = len(parsed["errors"])
                if data:
                    trace["quota"] = data.get("rateLimit")
        except HTTPError as error:
            trace["code"] = error.code
            retry = error.headers.get("Retry-After")
            exhausted = error.headers.get("X-RateLimit-Remaining") == "0"
            if error.code == 429 or error.code == 403 and (retry or exhausted):
                seconds = 60
                if retry and retry.isdigit():
                    seconds = int(retry)
                if exhausted and error.headers.get("X-RateLimit-Reset", "").isdigit():
                    seconds = max(seconds, int(error.headers["X-RateLimit-Reset"])-int(now().timestamp())+1)
                trace["backoff_seconds"] = seconds
                with self.lock:
                    self.next_at = max(self.next_at, monotonic()+seconds)
        except (URLError, OSError, ValueError) as error:
            trace["error"] = type(error).__name__
        trace["received_at"] = now().isoformat()
        return data, trace


def repo_query(project, selection):
    owner, repo = project.split("/")
    return f"repository(owner:{json.dumps(owner)},name:{json.dumps(repo)}){{isPrivate {selection}}}"


def enroll(api, protocol, signature, path):
    scopes, requests = [], []
    for split, projects in protocol["projects"].items():
        for project in projects:
            selection = "pullRequests(states:OPEN,first:70,orderBy:{field:UPDATED_AT,direction:DESC}){nodes{number isDraft updatedAt}}"
            reply, trace = api.query(repo_query(project,selection), now()+timedelta(seconds=60))
            requests.append({"project": project, **(trace or {})})
            repo = (reply or {}).get("repository")
            if not repo or repo["isPrivate"] or not repo.get("pullRequests"):
                print("Enrollment unavailable",project,flush=True)
                continue
            rows = sorted((row for row in repo["pullRequests"]["nodes"] if not row["isDraft"]),
                          key=lambda row: (utc(row["updatedAt"]), row["number"]),reverse=True)
            size = protocol["portfolio_size"]
            count = min(len(rows), protocol["max_objects_per_project"])
            for rank, row in enumerate(rows[:count-count%size]):
                scopes.append({"split":split,"project":project,"number":row["number"],"portfolio":rank//size,
                               "slot":rank%size,"last_update_at_enrollment":row["updatedAt"]})
            print(split,project,count-count%size,"enrolled",flush=True)
    start = now()+timedelta(seconds=30)
    cutoff = start+timedelta(seconds=protocol["observation_seconds"])
    registry = {"protocol_sha256":signature,"scopes":scopes,"enrollment_requests":requests,
                "enrollment_sealed_at":now().isoformat(),"start":start.isoformat(),"cutoff":cutoff.isoformat()}
    save(path,registry)
    path.with_suffix(".sha256").write_text(digest(path)+"\n",encoding="utf-8")
    return registry


def normalize(row, verification):
    commit = ((row.get("commits") or {}).get("nodes") or [{}])[-1].get("commit") or {}
    head = row["headRefOid"]
    status = (commit.get("statusCheckRollup") or {}).get("state") if head==commit.get("oid") else None
    state = {"head":head,"open":row["state"]=="OPEN" and not row["isDraft"],"ci":status}
    if verification:
        reviews = row.get("latestOpinionatedReviews")
        complete = reviews is not None and not reviews["pageInfo"]["hasNextPage"]
        state.update(reviews_complete=complete, approvals=[{"id":review["id"],"at":review["submittedAt"],
                      "head":(review.get("commit") or {}).get("oid")} for review in reviews["nodes"]
                     if review["state"]=="APPROVED" and review.get("submittedAt")] if complete else [])
    return state


def observe(api, project, scopes, limit, verification, *, milestone=None):
    fields = STATUS+" "+REVIEWS if verification else STATUS
    if milestone is not None:
        fields += " milestone{number dueOn}"
    selection = " ".join(f"p{scope['number']}:pullRequest(number:{scope['number']}){{{fields}}}" for scope in scopes)
    if milestone is not None:
        selection += f" selectedMilestone:milestone(number:{milestone}){{number dueOn state}}"
    traces, snapshots = [], {}
    metadata = None
    for _ in range(1 if verification else 2):
        data, trace = api.query(repo_query(project,selection),limit)
        if trace is None:
            break
        traces.append(trace)
        repo = (data or {}).get("repository")
        if repo and not repo["isPrivate"] and utc(trace["received_at"]) <= limit:
            metadata = repo.get("selectedMilestone")
            for scope in scopes:
                row = repo.get(f"p{scope['number']}")
                if row and row.get("number")==scope["number"]:
                    snapshot = normalize(row,verification)
                    if milestone is not None:
                        assignment = row.get("milestone") or {}
                        snapshot.update(milestone=assignment.get("number"),published_due=assignment.get("dueOn"))
                        snapshot["open"] = snapshot["open"] and snapshot["milestone"]==milestone
                    snapshots[str(scope["number"])] = snapshot
            break
        if trace.get("code") in {401,403,404} and "backoff_seconds" not in trace:
            break
    response = {"requests":traces,"snapshots":snapshots}
    if milestone is not None:
        response["milestone_metadata"] = metadata
    return response


def collect(root):
    protocol_path = root/"protocol.json"
    signature = digest(protocol_path)
    assert signature == (root/"protocol.sha256").read_text().strip()
    protocol = load(protocol_path)
    api = PublicQueries(protocol["collection_request_cap"])
    roster = root/"scopes.json"
    journals = {split:root/f"{split}.jsonl" for split in protocol["projects"]}
    if roster.exists():
        assert digest(roster) == roster.with_suffix(".sha256").read_text().strip()
        registry = load(roster)
        assert registry["protocol_sha256"] == signature
    else:
        registry = enroll(api,protocol,signature,roster)
    prior = {split:{row["offset"]:row for row in (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines())}
             if path.exists() else {} for split,path in journals.items()}
    api.count = sum("started_at" in row for row in registry["enrollment_requests"])+sum(
        len(item["requests"]) for rounds in prior.values() for row in rounds.values() for item in row["batches"])
    start, cutoff = utc(registry["start"]),utc(registry["cutoff"])
    print("Frozen",len(registry["scopes"]),"scopes;",start.isoformat(),"to",cutoff.isoformat(),flush=True)
    groups = {}
    projects = {}
    for scope in registry["scopes"]:
        split, project, portfolio = scope["split"],scope["project"],scope["portfolio"]
        groups.setdefault((split,project,portfolio),[]).append(scope)
        projects.setdefault((split,project),[]).append(scope)
    with ThreadPoolExecutor(max_workers=8) as executor:
        for offset in range(0,protocol["observation_seconds"],protocol["poll_period_seconds"]):
            missing = [split for split in journals if offset not in prior[split]]
            if not missing:
                continue
            due = start+timedelta(seconds=offset)
            limit = min(cutoff,due+timedelta(seconds=protocol["poll_timeout_seconds"]))
            if now() < due:
                sleep((due-now()).total_seconds())
            batches = {split:[] for split in missing}
            if now() < limit:
                pending = {key:executor.submit(observe,api,key[1],members,limit,False)
                           for key,members in groups.items() if key[0] in missing}
                for (split,project,portfolio), task in pending.items():
                    batches[split].append({"kind":"status","project":project,"portfolio":portfolio,**task.result()})
                pending = {key:executor.submit(observe,api,key[1],members,limit,True)
                           for key,members in projects.items() if key[0] in missing}
                for (split,project), task in pending.items():
                    batches[split].append({"kind":"verification_archive","project":project,**task.result()})
            for split in missing:
                with journals[split].open("a",encoding="utf-8") as stream:
                    stream.write(json.dumps({"offset":offset,"due":due.isoformat(),"limit":limit.isoformat(),
                                             "completed_at":now().isoformat(),"batches":batches[split]})+"\n")
            print("Poll",offset//60,"min;",api.count,"physical queries",flush=True)
    if now() < cutoff:
        sleep((cutoff-now()).total_seconds())
    save(root/"collection_complete.json",{"protocol_sha256":signature,"scopes_sha256":digest(roster),
         "completed_at":now().isoformat(),"journal_sha256":{split:digest(path) for split,path in journals.items()},
         "physical_requests":api.count})


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
