"""Reproduce equal-cost baseline comparisons and trace their disputed approvals."""

import argparse
from collections import Counter, defaultdict
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path

from experiments import expiring_approval_replay as gerrit
from experiments import lookahead_tiebreak as factorial
from experiments import request_cost_replay as archive
from experiments import score_prospective_request_cost as github
from experiments.audit_expiring_approvals import validity
from experiments.collect_expiring_approvals import digest, load
from experiments.fetch_observed_approvals import utc


BUDGET = 2
FULL = ("full", "earlier", "free")
SHORT = ("short", "earlier", "free")
FORECAST = "full_earlier"
NEUTRON = "openstack/neutron"


def key(portfolio):
    return portfolio.project, portfolio.number


def audit_checks(portfolio, ticks, checks):
    return factorial.audited_outcome(portfolio, checks, BUDGET, ticks)


def run_arm(portfolio, ticks, model, arm, observed=None):
    if arm in {FORECAST, "short_earlier"}:
        variant = FULL if arm == FORECAST else SHORT
        checks = factorial.run_policy(portfolio, ticks, model, BUDGET, variant, reset_on_revision=observed is not None)
    else:
        slots = {m.id: slot for slot, m in enumerate(portfolio.members)}
        if observed is None:
            members = [({"project":portfolio.project,"id":m.id},m.frames) for m in portfolio.members]
            hours = [tick//3600 for tick in ticks]
            result = gerrit.replay(members, hours, model, arm, BUDGET, fixed_spend=True)
            checks = [{"id":r["id"],"slot":slots[r["id"]],"tick":hours.index(r["hour"]),"patch":r["patch"],
                       "proof":r["receipt_events"],"forced":r.get("closed_fallback",False)} for r in result["checks"]]
        else:
            members = observed[key(portfolio)]
            delay = int(arm[-1]) if arm.startswith("ci_delay_") else 0
            rule = "ci_delay" if arm.startswith("ci_delay_") else arm
            result = github.replay(members, ticks, model, rule, delay, BUDGET, exact=True)
            checks = []
            for r in result["reads"]:
                slot, tick = slots[r["number"]],ticks.index(r["offset"])
                assert slot==r["slot"]
                checks.append({"id":r["number"],"slot":slot,"tick":tick,
                               "patch":portfolio.members[slot].frames[tick].patch,
                               "proof":r["proof"],"forced":r["filler"]})
    return audit_checks(portfolio,ticks,checks)


def evaluate(portfolios, ticks, model, arms, observed=None):
    rows = []
    for p in portfolios:
        scores = {arm:run_arm(p,ticks,model,arm,observed) for arm in arms}
        assert {score["requests"] for score in scores.values()}=={BUDGET+p.status_requests}
        rows.append({"project":p.project,"portfolio":p.number,"policies":scores})
    return rows


def rank(rows, candidates):
    # max preserves the fixed candidate order on exact ties.
    def outcome(arm):
        scores = [row["policies"][arm] for row in rows]
        return sum(s["coverage"] for s in scores),-sum(s["wait_seconds"] for s in scores)
    return max(candidates,key=outcome)


def gerrit_validation(assets, condition, ticks):
    root = assets/factorial.STUDIES["Gerrit"]
    protocol, registry, histories, _ = archive.study_inputs(root)
    grouped = defaultdict(list)
    for scope in registry["scopes"]:
        if scope["split"]=="validation":
            grouped[scope["project"],scope["block"]].append(scope)
    age = None if condition=="native" else 24
    approval = protocol["approval_label"]
    hours = protocol["checkpoints_hours"]
    validation = []
    for (project, number),scopes in grouped.items():
        if any("error" in histories[project,s["id"]] for s in scopes):
            continue
        members = []
        for s in scopes:
            events = histories[project,s["id"]]["events"]
            frames = gerrit.timeline(s,events,hours,age,approval)
            proofs = []
            for hour in hours:
                seen = utc(s["origin"])+timedelta(hours=hour)
                opened,patch,allowed = validity(events,seen,condition,approval)
                proofs.append((opened,patch or 0,tuple(allowed.values())))
            members.append(factorial.Member(s["id"],frames,ticks,tuple(proofs)))
        validation.append(factorial.Portfolio(project,number,tuple(members),ticks[-1]))
    return validation


def trace_loss(p, ticks, actor, other, slot):
    member = p.members[slot]
    eligible = [t for t,(_,_,proof) in enumerate(member.proof_options) if proof]
    reads = [c["tick"] for c in other["checks"] if c["slot"]==slot]
    if not reads:
        reason = "other_targets"
    elif max(reads)<eligible[0]:
        reason = "before_first_eligibility"
    elif min(reads)>eligible[-1]:
        reason = "after_last_eligibility"
    else:
        reason = "other_ineligible_checks"
    got = next(c for c in actor["checks"] if c["slot"]==slot and c["proof"])
    start = end = got["tick"]
    frame = member.frames[start]
    while start and member.frames[start-1].proof and member.frames[start-1].patch==frame.patch:
        start-=1
    while end+1<len(ticks) and member.frames[end+1].proof and member.frames[end+1].patch==frame.patch:
        end+=1
    window_end = "deadline"
    if end+1<len(ticks):
        next_frame = member.frames[end+1]
        if not next_frame.open:
            window_end = "closure"
        elif next_frame.patch!=frame.patch:
            window_end = "revision"
        else:
            window_end = "same_head_evidence_loss"
    return {"target":member.id,"reason":reason,"verified_at_s":ticks[got["tick"]],
            "eligible_checkpoints_s":[ticks[t] for t in eligible],"same_head_window_s":[ticks[start],ticks[end]],
            "window_end":window_end,"window_end_observed_at_s":ticks[end+1] if end+1<len(ticks) else p.cutoff_seconds,
            "other_target_reads_s":[ticks[t] for t in reads],"head":got["patch"]}


def compare(portfolios, rows, ticks, baseline):
    indexed = {key(p):p for p in portfolios}
    contrast = {"baseline":baseline,"gains":0,"losses":0,"pair_wins":0,"pair_ties":0,"pair_losses":0,
                "jointly_verified":0,"gain_reasons":Counter(),"loss_reasons":Counter(),"traces":[]}
    common_wait = 0.0
    for row in rows:
        p = indexed[row["project"],row["portfolio"]]
        forecast,other = (row["policies"][name] for name in (FORECAST,baseline))
        a,b = ({r["slot"]:r["tick"] for r in s["checks"] if r["proof"]} for s in (forecast,other))
        gain,loss = sorted(a.keys()-b.keys()),sorted(b.keys()-a.keys())
        contrast["gains"]+=len(gain)
        contrast["losses"]+=len(loss)
        diff = len(a)-len(b)
        contrast["pair_wins" if diff>0 else "pair_losses" if diff<0 else "pair_ties"]+=1
        for slot in sorted(a.keys()&b.keys()):
            times = p.members[slot].observed_seconds
            common_wait += times[a[slot]]-times[b[slot]]
            contrast["jointly_verified"]+=1
        if gain or loss:
            gained = [trace_loss(p,ticks,forecast,other,slot) for slot in gain]
            lost = [trace_loss(p,ticks,other,forecast,slot) for slot in loss]
            contrast["gain_reasons"].update(r["reason"] for r in gained)
            contrast["loss_reasons"].update(r["reason"] for r in lost)
            reads = {arm:[{"target":r["id"],"at_s":ticks[r["tick"]],"verified":bool(r["proof"]),"forced":r["forced"]}
                          for r in row["policies"][arm]["checks"]] for arm in (FORECAST,baseline)}
            divergence = next((i+1 for i,(first,second) in enumerate(zip(*reads.values(),strict=True))
                               if (first["target"],first["at_s"])!=(second["target"],second["at_s"])),None)
            assert divergence is not None
            contrast["traces"].append({"project":p.project,"portfolio":p.number,"first_differing_read":divergence,
                                       "forecast_only":gained,"baseline_only":lost,"reads":reads})
    n = contrast["jointly_verified"]
    contrast["mean_joint_wait_difference_hours"] = round(common_wait/(3600*n),5) if n else None
    contrast["net_coverage"] = contrast["gains"]-contrast["losses"]
    return contrast


def summary(label, condition, subset, portfolios, ticks, rows, controls, selected):
    totals = factorial.summarize(rows)
    observed_best = rank(rows,controls)
    comparisons = dict.fromkeys(["short_earlier", *selected.values(), observed_best])
    contrasts = {baseline:compare(portfolios,rows,ticks,baseline) for baseline in comparisons}
    for baseline,delta in contrasts.items():
        assert delta["net_coverage"]==totals[FORECAST]["coverage"]-totals[baseline]["coverage"]
    projects = {p:factorial.summarize([c for c in rows if c["project"]==p]) for p in dict.fromkeys(r["project"] for r in rows)}
    return {"study":label,"condition":condition,"subset":subset,"budget":BUDGET,"portfolios":len(rows),
            "totals":totals,"projects":projects,"selected":selected,"held_out_best":observed_best,
            "comparisons":contrasts,"cases":rows}


def archived_checks(label, ticks, result):
    records = result["checks"]
    if label=="GitHub":
        return [(r["id"],ticks[r["tick"]],r["proof"],r["forced"]) for r in records]
    return [(r["id"],ticks[r["tick"]],r["proof"],r["forced"]) for r in records if label!="Gerrit" or not r["forced"]]


def gerrit_reports(assets, outcomes, audit_counts):
    root = assets/factorial.STUDIES["Gerrit"]
    history = factorial.original(root)
    selected = load(root/"baseline_selection.json")
    assert digest(root/"baseline_selection.json")==history["baseline_selection_sha256"]
    controls = (*gerrit.BASELINES,"short_earlier")
    for condition, budget, ticks, model, portfolios, _ in factorial.archive_studies(assets,"Gerrit"):
        if budget!=BUDGET:
            continue
        validation = gerrit_validation(assets,condition,ticks)
        held_out = evaluate(portfolios,ticks,model,(FORECAST,*controls))
        legacy = {(episode["project"],episode["block"],episode["arm"]):episode for episode in history["episodes"]
                  if episode["condition"]==condition and episode["budget"]==budget and episode["arm"] in gerrit.BASELINES}
        for row in held_out:
            for arm in gerrit.BASELINES:
                observed = archived_checks("Gerrit",ticks,row["policies"][arm])
                assert observed==factorial.legacy_checks("Gerrit",ticks,legacy[row["project"],row["portfolio"],arm])
                audit_counts["original_control_traces"]+=1
        valid_rows = evaluate(validation,ticks,model,controls)
        original_baseline = selected["selected"][f"{condition}/{budget}"]
        valid_totals = factorial.summarize(valid_rows)
        matched = rank(valid_rows,controls)
        chosen = {"original_validation_choice":original_baseline,"matched_validation_choice":matched}
        main = summary("Gerrit",condition,"all",portfolios,ticks,held_out,controls,chosen)
        main["validation"] = valid_totals
        audit_counts["validation_reads"]+=len(validation)*len(controls)*budget
        outcomes.append(main)

        kept = [p for p in portfolios if p.project!=NEUTRON]
        retained = [row for row in held_out if row["project"]!=NEUTRON]
        without = summary("Gerrit",condition,"omit_neutron_test",kept,ticks,retained,controls,chosen)
        outcomes.append(without)
        training = [(scope,series) for scope,series in model.training if scope!=NEUTRON]
        refit = gerrit.Forecast([(None,[({"project":project},frames) for project,frames in training])])
        valid_without = [p for p in validation if p.project!=NEUTRON]
        refit_validation = evaluate(valid_without,ticks,refit,controls)
        refit_totals = factorial.summarize(refit_validation)
        refit_choice = rank(refit_validation,controls)
        repeated = evaluate(kept,ticks,refit,(FORECAST,*controls))
        robustness = summary("Gerrit",condition,"refit_without_neutron",kept,ticks,repeated,controls,
                             {"matched_validation_choice":refit_choice})
        robustness["validation"],robustness["fit_members"] = refit_totals,len(training)
        audit_counts["validation_reads"]+=len(valid_without)*len(controls)*budget
        outcomes.append(robustness)


def forgejo_reports(assets, outcomes, audit_counts):
    history = factorial.original(assets/factorial.STUDIES["Forgejo"])
    controls = ("event","reserve_050","deadline","one_step","short_earlier")
    for condition,budget,ticks,model,portfolios,_ in factorial.archive_studies(assets,"Forgejo"):
        if budget!=BUDGET:
            continue
        prior = next(row for row in history["conditions"][condition]["comparisons"] if row["fixed_spend"] and row["budget"]==budget)
        fixed = {(row["project"],row["block"]):row["policies"] for row in prior["cases"]}
        rows = evaluate(portfolios,ticks,model,(FORECAST,*controls))
        for row in rows:
            for arm in ("event","reserve_050"):
                original = fixed[row["project"],row["portfolio"]][arm]
                assert archived_checks("Forgejo",ticks,row["policies"][arm])==factorial.legacy_checks("Forgejo",ticks,original)
                audit_counts["original_control_traces"]+=1
        outcomes.append(summary("Forgejo",condition,"all",portfolios,ticks,rows,controls,
                                {"original_ci_control":"event","original_reserve_control":"reserve_050"}))


def github_reports(assets, outcomes, audit_counts):
    root = assets/factorial.STUDIES["GitHub"]
    protocol,registry,complete = github.inputs(root)
    ticks = github.checkpoints(protocol)
    rounds = github.read_rounds(root,"test",complete,ticks)
    history = factorial.original(root)
    choice = history["ci_delay_ticks"]
    assert digest(root/"selection.json")==history["selection_sha256"]
    controls = (f"ci_delay_{choice}","one_step","short_earlier","deadline",*(f"ci_delay_{d}" for d in github.DELAYS if d!=choice))
    for condition,budget,_,model,portfolios,legacy in factorial.shadow_studies(assets):
        assert budget==BUDGET
        observed = {key:members for key,members,_ in github.reconstruct(rounds,registry,"test",ticks,condition)}
        prior = {(c["project"],c["portfolio"]):c["policies"] for c in history["results"][condition]["fixed"]["cases"]}
        rows = evaluate(portfolios,ticks,model,(FORECAST,*controls),observed)
        for row in rows:
            reference = prior[row["project"],row["portfolio"]]
            for arm,historic in ((f"ci_delay_{choice}","ci_delay"),("one_step","one_step")):
                assert archived_checks("GitHub",ticks,row["policies"][arm])==factorial.legacy_checks("GitHub",ticks,reference[historic])
                audit_counts["original_control_traces"]+=1
        outcomes.append(summary("GitHub",condition,"all",portfolios,ticks,rows,controls,{"original_validation_choice":f"ci_delay_{choice}"}))


def generate(out):
    assets = out.parent
    rows,counts = [],Counter()
    for study in (gerrit_reports,forgejo_reports,github_reports):
        study(assets,rows,counts)
    counts["new_test_reads"] = sum(len(score["checks"])
                                   for r in rows if r["subset"]!="omit_neutron_test"
                                   for c in r["cases"] for score in c["policies"].values())
    source_files = ("protocol.json","scopes.json","results.json","verification.json")
    sources = {label:{filename:digest(assets/name/filename) for filename in source_files}
               for label,name in factorial.STUDIES.items()}
    result = {"analysis_sha256":digest(out/"protocol.json"),"sources":sources,"outcomes":rows}
    body = json.dumps(result,ensure_ascii=False,indent=2)+"\n"
    audit = {"passed":True,"results_sha256":sha256(body.encode("utf-8")).hexdigest(),
             "match":"identical charges per portfolio",**counts}
    traces = render_traces(rows)
    audit["traces_sha256"] = sha256(traces.encode("utf-8")).hexdigest()
    return body, json.dumps(audit,indent=2)+"\n", traces


def render_traces(rows):
    lines = ["# Disputed verification outcomes","",
             "Each entry lists targets verified by only one policy. Times use the archived checkpoints. "
             "The detailed records include all eligible checkpoints and both policies' reads.",""]
    for row in rows:
        lines.extend([f"## {row['study']}, {row['condition']}, {row['subset'].replace('_',' ')}",""])
        for baseline, comparison in row["comparisons"].items():
            lines.extend([f"### Full lookahead versus `{baseline}`", "",
                          f"Lookahead verifies {comparison['gains']} targets only it finds. "
                          f"The baseline verifies {comparison['losses']} targets only it finds.", ""])
            for trace in comparison["traces"]:
                for field,label in (("forecast_only","Lookahead"),("baseline_only","Baseline")):
                    for item in trace[field]:
                        start,end = (t/3600 for t in item["same_head_window_s"])
                        checked = ', '.join(f'{t/3600:g}' for t in item["other_target_reads_s"])
                        reads = f"Other policy checked this target at hour {checked}." if checked else "Other policy checked other targets."
                        lines.append(f"- {trace['project']} portfolio {trace['portfolio']}, target {item['target']}. "
                                     f"{label} verified at hour {item['verified_at_s']/3600:g}. {reads} "
                                     f"The observed same-head window spans hours {start:g} to {end:g}.")
            lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--check",action="store_true",help="Regenerate in memory and verify the recorded results and audit")
    args = parser.parse_args()
    result,audit,traces = generate(args.output)
    for name,body in (("results.json",result),("verification.json",audit),("traces.md",traces)):
        path = args.output/name
        if args.check:
            assert path.read_bytes()==body.encode("utf-8"),name
        else:
            path.write_bytes(body.encode("utf-8"))
    print(audit,end="")


if __name__=="__main__":
    main()
