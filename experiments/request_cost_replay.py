"""Score frozen review histories at fixed and capped request spend."""

from collections import Counter, defaultdict
from datetime import timedelta
import json
from pathlib import Path
import sys

from experiments.collect_expiring_approvals import digest, load
from experiments.expiring_approval_replay import Forecast, RULE, Snapshot, paired_interval, replay
from experiments.fetch_observed_approvals import save, utc


ARMS = (RULE, "reserve_050", "event")
VALIDITY = {"current": None, "age24": timedelta(hours=24)}
OPEN_STATES = {"open", "opened", "reopen", "reopened"}


def frames(scope, history, checkpoints, max_age):
    versions = [(utc(row["at"]), row) for row in history["versions"]]
    states = sorted(((utc(row["at"]), row["state"]) for row in history["states"]),
                    key=lambda item: (item[0], item[1] not in OPEN_STATES))
    notes = sorted(((utc(row["at"]), row) for row in history["notes"]), key=lambda item: (item[0], item[1]["id"]))
    pipelines = [(utc(row["at"]), row["head"]) for row in history["ci"]]
    page_size = history.get("review_page_size")
    origin = utc(scope["origin"])
    snapshots = []
    for hour in checkpoints:
        now = origin + timedelta(hours=hour)
        state = next((state for when, state in reversed(states) if when <= now), "opened")
        opened = state in OPEN_STATES
        current = next(((when, row) for when, row in reversed(versions) if when <= now), None)
        if current is None:
            snapshots.append(Snapshot(opened, 0, False, False, ()))
            continue
        version_at, version = current
        hint = opened and any(version_at <= when <= now and head == version["head"]
                              for when, head in pipelines)
        votes = {}
        if opened:
            visible = [(when, row) for when, row in notes if when <= now]
            if page_size:
                page = sorted(visible, key=lambda item: item[1]["order"])[:page_size]
                visible = sorted(page, key=lambda item: (item[0], item[1]["id"]))
            else:
                visible = visible[-100:]
            for when, note in visible:
                if when <= version_at:
                    continue
                if page_size and (not version["head"] or note["head"] != version["head"]):
                    continue
                if note.get("dismissed_at") and utc(note["dismissed_at"]) <= now:
                    continue
                if note["kind"] == "reset":
                    votes.clear()
                elif note["kind"] == "withdraw":
                    votes.pop(note["actor"], None)
                elif note["kind"] == "approve" and (max_age is None or now - when < max_age):
                    votes[note["actor"]] = (when, note["id"])
        receipt = (str(max(votes.values())[1]),) if votes else ()
        snapshots.append(Snapshot(opened, version["id"], now-version_at <= timedelta(hours=12),
                                  hint, receipt))
    return tuple(snapshots)


def study_inputs(root):
    names = ("protocol", "scopes")
    if (root/"archive_amendment.json").exists():
        names += ("archive_amendment",)
    signatures = {name: digest(root/f"{name}.json") for name in names}
    for name, signature in signatures.items():
        assert signature == (root/f"{name}.sha256").read_text().strip()
    protocol, registry = (load(root/f"{name}.json") for name in ("protocol", "scopes"))
    assert registry["protocol_sha256"] == signatures["protocol"]
    archive = root/"histories.jsonl"
    signatures["histories"] = digest(archive)
    if (root/"rest_attempts.jsonl").exists():
        signatures["rest_attempts"] = digest(root/"rest_attempts.jsonl")
    histories = {}
    for line in archive.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key = row["project"], row["id"]
        assert key not in histories, key
        histories[key] = row
    roster = {(scope["project"], scope["id"]) for scope in registry["scopes"]}
    assert len(roster) == len(registry["scopes"])
    assert histories.keys() == roster, f"Histories outstanding: {len(roster - histories.keys())}"
    return protocol, registry, histories, signatures


def summarize(rows, protocol):
    totals = {arm: {name: sum(row["policies"][arm][name] for row in rows)
                    for name in ("verified", "reads", "closed_reads")} for arm in ARMS}
    project_totals = {}
    for project in protocol["projects"]:
        group = [row for row in rows if row["project"] == project]
        project_totals[project] = {arm: {name: sum(row["policies"][arm][name] for row in group)
                                        for name in ("verified", "reads", "closed_reads")} for arm in ARMS}
    return totals, project_totals


def paired_difference(rows, baseline):
    differences = defaultdict(list)
    for row in rows:
        scores = row["policies"]
        differences[row["project"]].append(scores[RULE]["verified"] - scores[baseline]["verified"])
    values = [value for group in differences.values() for value in group]
    return {
        "delta": sum(values), "wins": sum(value > 0 for value in values),
        "ties": values.count(0), "losses": sum(value < 0 for value in values),
        "mean_delta_interval": paired_interval(differences, 4000, 316),
    }


def run(root):
    protocol, registry, histories, signatures = study_inputs(root)
    checkpoints = protocol["checkpoints_hours"]
    groups = defaultdict(list)
    for scope in registry["scopes"]:
        groups[scope["split"], scope["project"], scope["block"]].append(scope)
    cohorts = defaultdict(list)
    dropped = []
    for (split, project, block), scopes in groups.items():
        assert [scope["slot"] for scope in scopes] == [0, 1, 2]
        first, end, _ = protocol["creation_windows_utc"][split]
        start, stop = utc(first+"T00:00:00Z"), utc(end+"T00:00:00Z")
        assert project in protocol["projects"] and all(start <= utc(scope["created"]) < stop for scope in scopes)
        origin = max(utc(scope["created"]) for scope in scopes)
        assert all(utc(scope["origin"]) == origin for scope in scopes)
        failures = {scope["id"]: histories[project, scope["id"]]["error"] for scope in scopes
                    if "error" in histories[project, scope["id"]]}
        if failures:
            dropped.append({"split": split, "project": project, "block": block, "errors": failures})
        else:
            cohorts[split].append(((project, block), scopes))

    conditions = {}
    for validity, max_age in VALIDITY.items():
        reconstructed = {split: [(key, [(scope, frames(scope, histories[key[0], scope["id"]], checkpoints,
                                                        max_age)) for scope in scopes])
                                 for key, scopes in cohorts[split]] for split in ("fit", "test")}
        predictor = Forecast(reconstructed["fit"])
        availability = {}
        for project in protocol["projects"]:
            members = [snapshots for key, trio in reconstructed["test"] if key[0] == project
                       for _, snapshots in trio]
            availability[project] = {
                "objects": len(members),
                "ever_eligible": sum(any(s.proof for s in row) for row in members),
                "ever_ci_hint": sum(any(s.hint for s in row) for row in members),
                "eligible_checkpoints": sum(bool(s.proof) for row in members for s in row),
                "multiple_versions": sum(len({s.patch for s in row if s.patch}) > 1 for row in members),
                "losses_while_open": sum(bool(a.proof) and b.open and not b.proof for row in members
                                         for a, b in zip(row, row[1:])),
            }
        comparisons = []
        for fixed_spend in (True, False):
            for budget in (1, 2):
                cases = []
                for (project, block), members in reconstructed["test"]:
                    policies = {arm: replay(members, checkpoints, predictor, arm, budget, fixed_spend=fixed_spend)
                                for arm in ARMS}
                    for score in policies.values():
                        score["closed_reads"] = sum(check.get("closed_fallback", False) for check in score["checks"])
                    cases.append({"project": project, "block": block, "policies": policies})
                totals, by_project = summarize(cases, protocol)
                comparisons.append({"fixed_spend": fixed_spend, "budget": budget, "totals": totals,
                                    "by_project": by_project, "forecast_vs_reserve": paired_difference(cases, "reserve_050"),
                                    "forecast_vs_ci": paired_difference(cases, "event"), "cases": cases})
        conditions[validity] = {"availability": availability, "comparisons": comparisons}

    bill = Counter(row["kind"] for row in registry["index_requests"])
    for history in histories.values():
        bill.update(request["kind"] for request in history["requests"])
    failed_archive_requests = 0
    if (root/"rest_attempts.jsonl").exists():
        with (root/"rest_attempts.jsonl").open(encoding="utf-8") as stream:
            failed_archive_requests = sum(len(json.loads(line)["requests"]) for line in stream)
    output = {
        "inputs_sha256": signatures,
        "fit_portfolios": len(cohorts["fit"]), "test_portfolios": len(cohorts["test"]),
        "excluded_portfolios": dropped,
        "test_ci_missing": sum(bool(histories[scope["project"], scope["id"]]["ci_missing"])
                               for _, trio in cohorts["test"] for scope in trio),
        "test_without_identified_head": sum(not any(version["head"] for version in histories[scope["project"], scope["id"]]["versions"])
                                            for _, trio in cohorts["test"] for scope in trio),
        "source_requests": dict(bill), "source_request_total": bill.total(),
        "failed_rest_archive_requests": failed_archive_requests,
        "sparse": sum(row["ever_eligible"] for row in conditions["current"]["availability"].values()) < 24,
        "conditions": conditions,
    }
    save(root/"results.json", output)
    return {key: value for key, value in output.items() if key != "conditions"}


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), indent=2))
