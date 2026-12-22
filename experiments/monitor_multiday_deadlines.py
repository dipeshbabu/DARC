"""Collect checkpointed, read-only observations around public milestone deadlines."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import json
import os
from pathlib import Path
import sys

from experiments.collect_expiring_approvals import digest, load
from experiments.fetch_observed_approvals import utc
from experiments.monitor_prospective_native_status import now
from experiments.monitor_prospective_request_cost import PublicQueries, observe, repo_query


def store(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(value,indent=2)+"\n",encoding="utf-8")
    os.replace(temp,path)


def config(root):
    path = root/"protocol.json"
    signature = digest(path)
    assert signature==(root/"protocol.sha256").read_text().strip()
    return load(path),signature


def analysis_inputs(root, output):
    protocol, signature = config(root)
    manifest = output/"collection_complete.json"
    completed = load(manifest)
    assert completed["protocol_sha256"]==signature
    if output!=root:
        plan_path = root/"interim_plan.json"
        assert digest(plan_path)==(root/"interim_plan.sha256").read_text().strip()
        plan = load(plan_path)
        cutoff = completed["interim_cutoff"]
        assert plan["protocol_sha256"]==signature and cutoff in plan["cutoffs_utc"]
        assert completed["interim_plan_sha256"]==digest(plan_path)
        assert utc(completed["completed_at"])>=utc(cutoff)
        protocol = {**protocol,"milestones":[m for m in protocol["milestones"] if m["split"]!="test"
                                              or utc(m["due"])<=utc(cutoff)]}
        assert completed["projects"]==[m["project"] for m in protocol["milestones"]]
        closed_dirs = {cycle_path(root,m).relative_to(root).as_posix() for m in protocol["milestones"]}
        assert all(path.rsplit("/",1)[0] in closed_dirs for path in completed["inputs"])
    else:
        assert "interim_cutoff" not in completed
    assert utc(completed["completed_at"])>=max(utc(m["due"]) for m in protocol["milestones"])
    return protocol,signature,manifest,completed


def offsets(protocol):
    duration = protocol["observation_seconds"]
    final = duration-protocol["last_poll_before_cutoff_seconds"]
    return tuple(range(0,final,protocol["poll_period_seconds"]))+(final,)


def cycle_path(root, milestone):
    return root/"cycles"/(milestone["project"].replace("/","--")+f"--{milestone['number']}")


def window(protocol, milestone):
    cutoff = utc(milestone["due"])
    return cutoff-timedelta(seconds=protocol["observation_seconds"]),cutoff


def poll_path(path, offset):
    return path/f"poll-{offset:06}.json"


def enroll(api, path, milestone, protocol, signature, start, at):
    ledger_path = path/"enrollment_attempts.json"
    ledger = load(ledger_path) if ledger_path.exists() else []
    registrar = {"milestone":milestone,"protocol_sha256":signature,"start":start.isoformat(),"cutoff":milestone["due"],
                 "enrollment_sealed_at":now().isoformat(),"scopes":[]}
    limit = start+timedelta(seconds=protocol["poll_timeout_seconds"])
    if at>=limit:
        return {**registrar,"reason":"enrollment window elapsed without a valid response"}
    if ledger and now()-utc(ledger[-1]["received_at"])<timedelta(minutes=4):
        return None
    # GitHub can reject UPDATED_AT ordering on the milestone connection.
    # Fetch the complete open set before applying the registered rank locally.
    rows, cursors = {},set()
    after, expected_total = "",None
    while now()<limit:
        selection = (f"milestone(number:{milestone['number']})"+"{number title dueOn state "
                     f"pullRequests(first:100,states:OPEN{after})"+"{totalCount pageInfo{hasNextPage endCursor} "
                     "nodes{number isDraft updatedAt}}}")
        reply, request = api.query(repo_query(milestone["project"],selection),limit)
        if not request:
            return None
        ledger.append(request)
        store(ledger_path,ledger)
        repo = (reply or {}).get("repository")
        entry = repo.get("milestone") if repo and not repo["isPrivate"] else None
        if not entry or not entry.get("pullRequests") or utc(request["received_at"])>=limit:
            return None
        registrar.update(observed_due=entry["dueOn"],observed_state=entry["state"])
        if not entry["dueOn"] or utc(entry["dueOn"])!=utc(milestone["due"]) or entry["state"]!="OPEN":
            return {**registrar,"enrollment_sealed_at":now().isoformat(),
                    "reason":"milestone closed or published due date changed before enrollment"}
        connection = entry["pullRequests"]
        if expected_total is None:
            expected_total = connection["totalCount"]
        if connection["totalCount"]!=expected_total:
            return None
        for pr in connection["nodes"]:
            if pr["number"] in rows:
                return None
            rows[pr["number"]] = pr
        page = connection["pageInfo"]
        if not page["hasNextPage"]:
            break
        cursor = page["endCursor"]
        if not cursor or cursor in cursors:
            return None
        cursors.add(cursor)
        after = ",after:"+json.dumps(cursor)
    else:
        return None
    if len(rows)!=expected_total:
        return None
    ranked = sorted(rows.values(),key=lambda pr:(utc(pr["updatedAt"]),pr["number"]),reverse=True)[:100]
    size = protocol["portfolio_size"]
    rows = [pr for pr in ranked if not pr["isDraft"]][:protocol["max_objects_per_project"]]
    tail = len(rows)%size
    if 0<tail<protocol["minimum_portfolio_size"]:
        rows = rows[:-tail]
    registrar["scopes"] = [{"project":milestone["project"],"split":milestone["split"],"number":pr["number"],
                            "portfolio":i//size,"slot":i%size,"last_update_at_enrollment":pr["updatedAt"]}
                           for i,pr in enumerate(rows)]
    registrar["enrollment_sealed_at"] = now().isoformat()
    if not rows:
        registrar["reason"] = "no eligible portfolio at frozen enrollment"
    return registrar


def capture(api, registry, offset, due, limit):
    milestone = registry["milestone"]
    project, number = milestone["project"],milestone["number"]
    groups = defaultdict(list)
    scopes = registry["scopes"]
    for scope in scopes:
        groups[scope["portfolio"]].append(scope)
    batches = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = [pool.submit(observe,api,project,members,limit,False,milestone=number) for members in groups.values()]
        for portfolio, job in zip(groups,jobs):
            batches.append({"kind":"status","project":project,"portfolio":portfolio,**job.result()})
    if scopes:
        batches.append({"kind":"verification_archive","project":project,
                        **observe(api,project,scopes,limit,True,milestone=number)})
    return {"offset":offset,"due":due.isoformat(),"limit":limit.isoformat(),"batches":batches}


def stored_requests(root):
    total = 0
    for path in (root/"cycles").glob("*/enrollment_attempts.json"):
        total += len(load(path))
    for path in (root/"cycles").glob("*/poll-*.json"):
        total += sum(len(batch["requests"]) for batch in load(path)["batches"])
    return total


def sweep(root):
    protocol, signature = config(root)
    timestamp = now()
    ticks = offsets(protocol)
    api = None
    summary = []

    def client():
        nonlocal api
        if api is None:
            api = PublicQueries(protocol["collection_request_cap"])
            api.count = stored_requests(root)
        return api

    for milestone in protocol["milestones"]:
        start, cutoff = window(protocol,milestone)
        path = cycle_path(root,milestone)
        roster = path/"roster.json"
        registry = load(roster) if roster.exists() else None
        eligible_to_enroll = timestamp >= start-timedelta(seconds=protocol["enrollment_lead_seconds"])
        if registry is None and eligible_to_enroll:
            active = timestamp<start+timedelta(seconds=protocol["poll_timeout_seconds"])
            registry = enroll(client() if active else None,path,milestone,protocol,signature,start,timestamp)
            if registry is not None:
                store(roster,registry)
                (path/"roster.sha256").write_text(digest(roster)+"\n",encoding="utf-8")
                print(project_label(milestone),len(registry["scopes"]),registry.get("reason","enrolled"),flush=True)
        if registry:
            assert registry["protocol_sha256"]==signature
            assert digest(roster)==(path/"roster.sha256").read_text().strip()
            if registry["scopes"]:
                for offset in ticks:
                    due = start+timedelta(seconds=offset)
                    limit = min(cutoff,due+timedelta(seconds=protocol["poll_timeout_seconds"]))
                    destination = poll_path(path,offset)
                    if now()<due or destination.exists():
                        continue
                    if now()<limit:
                        row = capture(client(),registry,offset,due,limit)
                    else:
                        row = {"offset":offset,"due":due.isoformat(),"limit":limit.isoformat(),
                               "batches":[],"missing":"scheduled collection window elapsed"}
                    store(destination,row)
                    print(project_label(milestone),offset,"recorded",flush=True)
        summary.append({"project":milestone["project"],"split":milestone["split"],"milestone":milestone["number"],
                        "window_start":start.isoformat(),"deadline":cutoff.isoformat(),
                        "enrolled":len(registry["scopes"]) if registry is not None else None,
                        "reason":registry.get("reason") if registry else None,
                        "polls_recorded":len(list(path.glob("poll-*.json")))})
    store(root/"progress.json",{"updated_at":now().isoformat(),"protocol_sha256":signature,"milestones":summary})
    if now()>=max(utc(m["due"]) for m in protocol["milestones"]):
        include = list((root/"cycles").glob("*/*.json"))
        manifest = {"protocol_sha256":signature,"completed_at":now().isoformat(),"requests":stored_requests(root),
                    "inputs":{file.relative_to(root).as_posix():digest(file) for file in include}}
        if not (root/"collection_complete.json").exists():
            store(root/"collection_complete.json",manifest)


def project_label(milestone):
    return f"{milestone['project']} milestone {milestone['number']}"


if __name__=="__main__":
    sweep(Path(sys.argv[1]))
