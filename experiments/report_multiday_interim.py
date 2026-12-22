"""Publish descriptive reports using only closed, registered milestone windows."""

from datetime import datetime, timezone
from pathlib import Path
import sys

from experiments.audit_multiday_deadlines import audit
from experiments.collect_expiring_approvals import digest, load
from experiments.fetch_observed_approvals import utc
from experiments.monitor_multiday_deadlines import config, cycle_path, offsets, poll_path, store
from experiments.score_multiday_deadlines import score
from experiments.score_prospective_request_cost import ARMS, CONDITIONS


LABELS = dict(zip(ARMS,("Forecasting","CI-delay","One-step")))


def make_manifest(root, protocol, signature, cutoff, through):
    cutoff_at = utc(cutoff)
    milestones = [m for m in protocol["milestones"] if m["split"]!="test" or utc(m["due"])<=cutoff_at]
    if through<max(utc(m["due"]) for m in milestones):
        return None
    inputs, requests = {},0
    for milestone in milestones:
        directory = cycle_path(root,milestone)
        roster_path = directory/"roster.json"
        seal = directory/"roster.sha256"
        if not roster_path.is_file() or not seal.is_file():
            return None
        saved = load(roster_path)
        assert saved["protocol_sha256"]==signature and saved["milestone"]==milestone
        assert digest(roster_path)==seal.read_text().strip()
        names = [roster_path]
        enrollment = directory/"enrollment_attempts.json"
        if enrollment.is_file():
            requests += len(load(enrollment))
            names.append(enrollment)
        if saved["scopes"]:
            polls = [poll_path(directory,offset) for offset in offsets(protocol)]
            if not all(p.is_file() for p in polls):
                return None
            for poll in polls:
                requests += sum(len(batch["requests"]) for batch in load(poll)["batches"])
            names.extend(polls)
        inputs.update({path.relative_to(root).as_posix():digest(path) for path in names})
    return {"protocol_sha256":signature,"interim_plan_sha256":digest(root/"interim_plan.json"),
            "interim_cutoff":cutoff,"completed_at":through.isoformat(),"requests":requests,
            "projects":[m["project"] for m in milestones],"inputs":inputs}


def report_text(result, selection, audit_report):
    assert audit_report["passed"]
    cutoff = utc(result["interim_cutoff"]).strftime("%d %B %Y at %H:%M UTC")
    n = result["conditions"]["new"]["portfolios"]
    delay = selection["selected_ci_delay_ticks"]
    lines = [f"# Interim comparison through {cutoff}","",
             f"This descriptive report covers {n} held-out portfolios whose registered windows have closed. "
             f"Validation selected a CI delay of {delay} checkpoints for every comparison. "
             "The remaining cohorts will enter the final analysis on their registered deadlines.","",
             "| Project | Published cutoff (UTC) | Enrolled PRs | Polls with status | Newly eligible PRs |",
             "|---|---|---:|---:|---:|"]
    for project, data in result["projects"].items():
        milestone = data["milestone"]
        eligible = result["conditions"]["new"]["availability"].get(project,{}).get("eligible",0)
        due = utc(milestone["due"]).strftime("%d %B %Y %H:%M")
        lines.append(f"| [{project}]({milestone['url']}) | {due} | {data['enrolled']} | {data['polls_with_status']} | {eligible} |")
    for project,data in result["projects"].items():
        if data["exclusion"]:
            lines+= ["",f"{project} enrollment record — {data['exclusion']}."]
        if data["observed_due_change"]:
            lines+= ["",f"{project} showed a revised due date. A sensitivity analysis in the results excludes that milestone."]
    for comparison, heading in (("fixed","Equal request cost"),("capped","Capped request cost")):
        lines += ["",f"## {heading}","",
                  "| Approval condition | Policy | Actions / eligible PRs | Total requests | Mean wait through deadline (hours) |",
                  "|---|---|---:|---:|---:|"]
        for condition in CONDITIONS:
            outcome = result["conditions"][condition][comparison]
            label = "New approvals" if condition=="new" else "All recent approvals"
            for arm in ARMS:
                totals = outcome["totals"].get(arm,{})
                found,eligible = totals.get("actions",0),totals.get("eligible",0)
                wait = totals.get("mean_deadline_limited_wait_hours")
                wait_text = f"{wait:.2f}" if wait is not None else "—"
                lines.append(f"| {label} | {LABELS[arm]} | {found} / {eligible} | {totals.get('total_requests',0)} | {wait_text} |")
    lines += ["", "Fixed cost charges the recorded status polls and two modeled verification reads per portfolio. "
              "Delay starts at the first observed eligible checkpoint and runs through the deadline for missed opportunities. "
              "An em dash indicates an empty eligibility denominator."]
    if result["sparse_primary"]:
        lines += ["", "Primary eligibility is below the study's registered floor of 24 pull requests."]
    lines += ["", "[Per-project and paired results](results.json) · [Receipt and request audit](verification.json) · "
              "[Frozen input manifest](collection_complete.json).", ""]
    return "\n".join(lines)


def run_interims(root):
    protocol, signature = config(root)
    addendum = root/"interim_plan.json"
    assert digest(addendum)==(root/"interim_plan.sha256").read_text().strip()
    plan = load(addendum)
    assert plan["protocol_sha256"]==signature
    known = sorted({m["due"] for m in protocol["milestones"] if m["split"]=="test"})
    assert plan["cutoffs_utc"]==known[:-1]
    through = datetime.now(timezone.utc)
    statuses = []
    for cutoff in plan["cutoffs_utc"]:
        out = root/"interim"/cutoff[:10]
        report = out/"report.md"
        state = "scheduled"
        if through>=utc(cutoff):
            state = "awaiting sealed collection"
            if not report.is_file():
                manifest = make_manifest(root,protocol,signature,cutoff,through)
                if manifest:
                    manifest_path = out/"collection_complete.json"
                    if manifest_path.exists():
                        assert {k:v for k,v in manifest.items() if k!="completed_at"}=={
                            k:v for k,v in load(manifest_path).items() if k!="completed_at"}
                    else:
                        store(manifest_path,manifest)
                    data = score(root,output_dir=out)
                    verified = audit(root,output_dir=out)
                    draft = out/"report.md.tmp"
                    draft.write_text(report_text(data,load(root/"selection.json"),verified),encoding="utf-8")
                    draft.replace(report)
            if report.is_file():
                state = "reported"
        statuses.append({"cutoff_utc":cutoff,"state":state,
                         "report":report.relative_to(root).as_posix() if state=="reported" else None})
    store(root/"interim"/"status.json",{"updated_at":datetime.now(timezone.utc).isoformat(),"reports":statuses})
    index = ["# Interim reports","", "Reports are cumulative and descriptive. The final analysis keeps its original deadline.","",
             "| Cutoff (UTC) | Report |","|---|---|"]
    for row in statuses:
        link = f"[Read report]({row['report'].removeprefix('interim/')})" if row["report"] else row["state"].capitalize()
        index.append(f"| {row['cutoff_utc']} | {link} |")
    index+= ["", "[Interim reporting plan](../interim_plan.json) · [Frozen study protocol](../protocol.json).", ""]
    (root/"interim"/"README.md").write_text("\n".join(index),encoding="utf-8")
    return statuses


if __name__=="__main__":
    for row in run_interims(Path(sys.argv[1])):
        print(row["cutoff_utc"],row["state"])
