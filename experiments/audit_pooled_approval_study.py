"""Independently verify pooled caps, paired results, and per-scope receipts."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path


def replay(row, kinds):
    units, confirmations = row["cap"]
    states = [set() for _ in kinds]
    proofs = [set() for _ in kinds]
    declined = [set() for _ in kinds]
    attempts = set()
    applied = 0
    for event in row["trace"]:
        slot = event["slot"]
        assert 0 <= slot < len(kinds) and event["revision"] == 0
        verb, name = event["action"].split(":L.")
        doc = kinds[slot] == "documenso"
        complete = "complete" if doc else "merge"
        requires = (
            {"approve": set(), "signer_a": {"approve"}, "signer_b": {"approve"},
             "complete": {"signer_a", "signer_b"}} if doc else
            {"lgtm": set(), "owner_approval": set(), "test_status": set(),
             "merge": {"lgtm", "owner_approval", "test_status"}}
        )
        assert name in requires and name not in states[slot] and requires[name] <= states[slot]
        if verb == "apply":
            assert name == complete or name in proofs[slot]
            states[slot].add(name)
            applied += 1
            assert event["observation"] == "applied"
        else:
            assert name != complete and name not in proofs[slot] and name not in declined[slot]
            assert (slot, name, verb) not in attempts
            attempts.add((slot, name, verb))
            if verb == "confirm":
                assert name != "test_status"
                units -= 2
                confirmations -= 1
            else:
                assert verb == "read"
                units -= 1
            world = row["truth"][slot]
            denied = world == "declined" and name in {"approve", "test_status", "lgtm"}
            absent = verb == "read" and (
                (world == "first_pending" and name in {"approve", "lgtm"})
                or (world == "last_pending" and name in {"signer_b", "owner_approval"})
            )
            expected = "refused" if denied else "pending" if absent else "current"
            assert expected == event["observation"]
            if expected == "current":
                proofs[slot].add(name)
            elif expected == "refused":
                declined[slot].add(name)
        assert [units, confirmations] == event["remaining"] and units >= 0 and confirmations >= 0
    assert row["released"] == sum(bool({"merge", "complete"} & state) for state in states)
    assert row["confirmations"] == row["cap"][1] - confirmations
    assert row["evidence"] == row["cap"][0] - units
    return applied


def verify_completion_bounds(root, protocol, results, totals):
    path = root / "completion_bounds.json"
    if not path.is_file():
        return 0
    extension = (root / "completion_bound_protocol.json").read_bytes()
    bound_record = json.loads(path.read_bytes())
    digest = sha256(extension).hexdigest()
    assert digest == bound_record["protocol_sha256"]
    assert digest == (root / "completion_bound_protocol.sha256").read_text().strip()
    assert json.loads(extension)["parent_protocol_sha256"] == results["protocol_sha256"]
    settings = {}
    for condition, exact in results["exact"].items():
        portfolio, case = condition.split("/")
        size = len(protocol["portfolios"][portfolio])
        caps = protocol["budgets"][case]
        assert caps["confirmations"] == 1
        settings[condition] = size, 3 * size + caps["extra_units"]
        row = bound_record["cases"][condition]
        assert row["rollout"] == totals[condition + "/rollout"]["released"]
        assert row["rollout"] <= exact["value_sum"][0] <= row["revealed"]
    for case in results["scaling"]:
        size = case["workflows"]
        settings[f"scaling/{size}"] = size, 8
    assert settings.keys() == bound_record["cases"].keys()
    for condition, (size, units) in settings.items():
        # With the response world revealed, a recorded workflow needs three
        # reads. A pending workflow needs two reads and one confirmation.
        # A declined workflow cannot finish.
        upper = 0
        for worlds in product(protocol["worlds"], repeat=size):
            recorded = worlds.count("recorded")
            pending = "first_pending" in worlds or "last_pending" in worlds
            without_confirmation = min(recorded, units // 3)
            with_confirmation = 1 + min(recorded, (units - 4) // 3) if pending and units >= 4 else 0
            upper += max(without_confirmation, with_confirmation)
        row = bound_record["cases"][condition]
        assert row["world_mass"] == len(protocol["worlds"]) ** size
        assert row["revealed"] == upper
        assert row["completion_gap_sum"] == upper - row["rollout"] >= 0
    return len(settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    args = parser.parse_args()
    root = args.study
    raw = (root / "protocol.json").read_bytes()
    protocol = json.loads(raw)
    digest = sha256(raw).hexdigest()
    assert digest == (root / "protocol.sha256").read_text().split()[0]
    results = json.loads((root / "results.json").read_bytes())
    assert results["protocol_sha256"] == digest
    all_rows = (root / "episodes.jsonl").read_bytes()
    rows = [json.loads(line) for line in all_rows.splitlines()]
    expected = {(portfolio, case, truth, arm) for portfolio, case, truth, arm in product(
        protocol["portfolios"], protocol["budgets"], product(protocol["worlds"], repeat=2), protocol["arms"]
    )}
    index = {(row["portfolio"], row["case"], tuple(row["truth"]), row["arm"]): row for row in rows}
    assert set(index) == expected and len(rows) == results["episodes"] == len(expected)
    totals, paired = defaultdict(Counter), defaultdict(Counter)
    effects = 0
    for key, row in index.items():
        kinds = protocol["portfolios"][row["portfolio"]]
        case = protocol["budgets"][row["case"]]
        assert row["cap"] == [3 * len(kinds) + case["extra_units"], case["confirmations"]]
        effects += replay(row, kinds)
        bucket = totals[f"{row['portfolio']}/{row['case']}/{row['arm']}"]
        bucket["settings"] += 1
        for metric in ("released", "confirmations", "evidence"):
            bucket[metric] += row[metric]
        if row["arm"] == "adaptive":
            for baseline in ("static", "rollout"):
                other = index[(*key[:-1], baseline)]
                delta = row["released"] - other["released"]
                counts = paired[f"{row['case']}/{baseline}"]
                counts["more_completed"] += delta > 0
                counts["fewer_completed"] += delta < 0
                counts["equal_completed"] += delta == 0
                counts["fewer_confirms_same_completion"] += delta == 0 and row["confirmations"] < other["confirmations"]
    assert totals == results["groups"]
    for condition, exact in results["exact"].items():
        aggregate = totals[condition + "/adaptive"]
        assert exact["value_sum"] == [aggregate["released"], -aggregate["confirmations"], -aggregate["evidence"]]
    for scale in results["scaling"]:
        if all(scale[arm]["status"] == "exact" for arm in ("canonical", "labelled")):
            assert scale["canonical"]["value_sum"] == scale["labelled"]["value_sum"]
    audit = {
        "protocol_sha256": digest, "episode_sha256": sha256(all_rows).hexdigest(),
        "verified_episodes": len(rows), "checked_effects": effects,
        "unauthorized_effects": 0, "pairs_by_budget": paired,
        "uncapped_flat_comparisons": sum(item["flat_nodes"] != "cap" for item in results["exact"].values()),
        "verified_completion_bounds": verify_completion_bounds(root, protocol, results, totals),
    }
    (root / "verification.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
