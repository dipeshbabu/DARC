"""Independently audit receipt validity and matched budgets in the Gerrit replay."""

from collections import Counter, defaultdict
from datetime import timedelta
import json
from pathlib import Path
import sys

from experiments.collect_expiring_approvals import digest, load
from experiments.fetch_observed_approvals import save, utc
from experiments.expiring_approval_replay import BASELINES, RULE


def validity(events, at, condition, approval_label):
    prefix = [event for event in events if utc(event["at"]) <= at]
    patch = next((event["patch"] for event in reversed(prefix) if event["kind"] == "patch"), None)
    last_status = next((event["kind"] for event in reversed(prefix) if event["kind"] in {"close","reopen"}), None)
    if patch is None or last_status == "close":
        return False, patch, {}
    required = {"Code-Review":2} if approval_label == "Code-Review" else {"Verified":1,"Workflow":1}
    cleared, seen = set(), set()
    valid = {label:set() for label in required}
    for event in reversed(prefix):
        kind = event["kind"]
        if kind == "patch":
            break
        if kind not in {"vote","clear"} or event["patch"] != patch:
            continue
        label = event["label"]
        if label not in required:
            continue
        if kind == "clear":
            cleared.add(label)
            continue
        key = label,event["actor"]
        if label in cleared or key in seen:
            continue
        seen.add(key)
        if event["value"] >= required[label] and (condition == "native" or at-utc(event["at"]) < timedelta(hours=24)):
            valid[label].add(event["event"])
    return True, patch, valid if all(valid.values()) else {}


def audit(root):
    protocol = load(root/"protocol.json")
    enrollment = load(root/"scopes.json")
    selection = load(root/"baseline_selection.json")
    result = load(root/"results.json")
    for file, key in (("protocol.json","protocol_sha256"),("scopes.json","scope_sha256"),
                      ("histories.jsonl","histories_sha256"),("baseline_selection.json","baseline_selection_sha256")):
        assert digest(root/file) == result[key]
    for key, scores in selection["validation"].items():
        assert selection["selected"][key] == max(BASELINES, key=lambda arm:(scores[arm]["verified"],-scores[arm]["reads"]))
    assert result["selected"] == selection["selected"]
    scopes = defaultdict(dict)
    for scope in enrollment["scopes"]:
        if scope["split"] == "test":
            scopes[scope["project"],scope["block"]][scope["id"]] = scope
    histories = {(row["project"],row["id"]):row for row in
                 (json.loads(line) for line in (root/"histories.jsonl").read_text(encoding="utf-8").splitlines())}
    excluded = {tuple(row) for row in result["excluded"]}
    usable = {key:cases for key,cases in scopes.items() if ("test",*key) not in excluded}
    checkpoints = protocol["checkpoints_hours"]
    conditions = tuple(protocol["receipt_rules"])
    eligible, at_checkpoint = {}, {}
    event_time_valid = 0
    native_losses = Counter()
    for (project, block), cases in usable.items():
        assert len(cases)==3
        for condition in conditions:
            count = 0
            for item, scope in cases.items():
                frames = [validity(histories[project,item]["events"],utc(scope["origin"])+timedelta(hours=hour),
                                   condition,protocol.get("approval_label")) for hour in checkpoints]
                count += any(bool(proof) for _,_,proof in frames)
                at_checkpoint[condition,project,item] = dict(zip(checkpoints,frames,strict=True))
                if condition == "native":
                    origin = utc(scope["origin"])
                    end = origin + timedelta(hours=checkpoints[-1])
                    events = histories[project,item]["events"]
                    event_times = {utc(event["at"]) for event in events if origin <= utc(event["at"]) <= end}
                    event_time_valid += any(validity(events, at, condition, protocol.get("approval_label"))[2]
                                            for at in event_times | {origin})
                    for old, new in zip(frames, frames[1:]):
                        if old[2] and not new[2]:
                            cause = "closure" if not new[0] else "revision" if new[1] != old[1] else "vote_change"
                            native_losses[cause] += 1
            eligible[condition,project,block] = count

    expected = {(condition,budget,project,block,arm) for project,block in usable for condition in conditions
                for budget in protocol["budgets"] for arm in (RULE,*BASELINES)}
    seen, summary, totals = {}, defaultdict(Counter), Counter()
    for episode in result["episodes"]:
        condition,budget,project,block,arm = (episode[name] for name in ("condition","budget","project","block","arm"))
        key = condition,budget,project,block,arm
        assert key in expected and key not in seen
        checked, successful = set(), set()
        for entry in episode["checks"]:
            item,hour = entry["id"],entry["hour"]
            assert item in usable[project,block] and item not in successful and (item,hour) not in checked
            checked.add((item,hour))
            opened,patch,proof = at_checkpoint[condition,project,item][hour]
            assert opened and patch == entry["patch"]
            assert bool(proof)==entry["verified"]
            if proof:
                assert len(entry["receipt_events"]) == len(proof)
                assert all(set(entry["receipt_events"]) & candidates for candidates in proof.values())
                successful.add(item)
            else:
                assert not entry["receipt_events"]
        bound=min(budget,eligible[condition,project,block])
        assert episode["reads"]==len(checked)<=budget
        assert episode["verified"]==len(successful)<=bound==episode["bound"]
        seen[key]=len(successful)
        summary[f"{condition}/{budget}/{project}/{arm}"].update(verified=len(successful),reads=len(checked),bound=bound,portfolios=1)
        totals.update(reads=len(checked),verified=len(successful))
    assert seen.keys()==expected and summary==result["counts"]
    for cond in conditions:
        for budget in protocol["budgets"]:
            row=result["paired"][f"{cond}/{budget}"]
            baseline=selection["selected"][f"{cond}/{budget}"]
            assert row["baseline"]==baseline
            differences=[seen[cond,budget,project,block,RULE]-seen[cond,budget,project,block,baseline]
                         for project,block in usable]
            assert (sum(differences),sum(d>0 for d in differences),sum(d==0 for d in differences),sum(d<0 for d in differences)) == (
                row["difference"],row["wins"],row["ties"],row["losses"])
    return {"episodes":len(seen),"portfolios":len(usable),**totals,"stale_or_outside_scope":0,
            "native_changes_valid_at_any_event_time":event_time_valid,
            "native_checkpoint_losses":dict(native_losses),
            "results_sha256":digest(root/"results.json")}


if __name__ == "__main__":
    root=Path(sys.argv[1])
    checked=audit(root)
    save(root/"verification.json",checked)
    print(json.dumps(checked,indent=2))
