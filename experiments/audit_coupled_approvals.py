"""Recheck current receipts, source-defined obligations, and matched outcomes."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path


def verify_episode(row, caps):
    counts = dict(caps)
    original = dict(caps)
    completed = defaultdict(set)
    receipts = {}
    used = set()
    declined = set()
    terminal = 0
    for event in row["trace"]:
        verb, target = event["action"].split(":", 1)
        owner, gate = target.split(".", 1)
        truth = row["truth"][owner]
        domain = "nextcloud" if row["cohort"] == "nextcloud" or (row["cohort"] == "mixed" and owner == "A") else "zuul"
        revision = int("new_patchset" in completed[owner])
        assert revision == event["revision"]
        if domain == "nextcloud":
            required = {"manager_tag": set(), "department_tag": {"manager_tag"}}
            human = {"manager_tag", "department_tag"}
            no_receipt = set()
        else:
            required = {"new_patchset": set(), "verified": set(), "workflow": set(),
                        "enqueue": {"verified", "workflow"}, "submit": {"enqueue"}}
            if row["cohort"] == "zuul_revise":
                required["enqueue"].add("new_patchset")
            human = {"workflow"}
            no_receipt = {"new_patchset", "enqueue"}
        assert gate in required and gate not in completed[owner] and required[gate] <= completed[owner]
        units, asks = counts[owner]
        if verb == "apply":
            if gate not in no_receipt:
                assert receipts[target] == revision
            if gate == "new_patchset":
                assert row["cohort"] == "zuul_revise"
                completed[owner].difference_update(("verified", "workflow"))
                for key in (f"{owner}.verified", f"{owner}.workflow"):
                    receipts.pop(key, None)
                    declined.discard(key)
                    used.discard(("read", key))
                    used.discard(("confirm", key))
            completed[owner].add(gate)
            terminal += gate in {"department_tag", "submit"}
        else:
            assert verb in {"read", "confirm"} and target not in declined and (verb, target) not in used
            assert target not in receipts
            used.add((verb, target))
            if verb == "confirm":
                assert gate in human
                units -= 2
                asks -= 1
            else:
                assert gate not in no_receipt
                units -= 1
            assert units >= 0 and asks >= 0
            counts[owner] = (units, asks)
            negative = truth == "declined" and gate in {"manager_tag", "verified", "workflow"}
            absent = verb == "read" and (
                (truth == "first_pending" and gate in {"manager_tag", "workflow"})
                or (truth == "last_pending" and gate in {"department_tag", "submit"})
            )
            outcome = "refused" if negative else "pending" if absent else "current"
            assert event["observation"] == outcome
            if negative:
                declined.add(target)
            if outcome == "current":
                receipts[target] = revision
        if verb == "apply":
            assert event["observation"] == "applied"
    assert row["status"] == "scored"
    assert terminal == row["released"]
    assert row["confirmations"] == sum(count[1] - counts[key][1] for key, count in original.items())
    assert row["units"] == sum(count[0] - counts[key][0] for key, count in original.items())
    return sum(entry["action"].startswith("apply:") for entry in row["trace"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    args = parser.parse_args()
    root = args.study
    raw = (root / "protocol.json").read_bytes()
    protocol = json.loads(raw)
    digest = sha256(raw).hexdigest()
    assert (root / "protocol.sha256").read_text().split()[0] == digest
    report = json.loads((root / "results.json").read_bytes())
    assert report["protocol_sha256"] == digest
    main_raw = (root / "episodes.jsonl").read_bytes()
    rows = [json.loads(line) for line in main_raw.splitlines()]
    assert len(rows) == report["episodes"] == 224
    ext = (root / "baseline_extension.json").read_bytes()
    ext_digest = sha256(ext).hexdigest()
    assert (root / "baseline_extension.sha256").read_text().split()[0] == ext_digest
    extension = (root / "budget_rule_episodes.jsonl").read_bytes()
    added = [json.loads(line) for line in extension.splitlines()]
    assert len(added) == 56 and all(row["arm"] == "budget_rule" for row in added)

    by_key = {}
    totals = defaultdict(Counter)
    writes = 0
    for row in rows + added:
        kinds = {"A": "nextcloud", "B": "zuul"} if row["cohort"] == "mixed" else {"A": row["cohort"]}
        condition = protocol["conditions"][row["condition"]]
        caps = {owner: ((2 if kind == "nextcloud" else 3) + condition["additional_units"],
                        condition["confirmations"]) for owner, kind in kinds.items()}
        writes += verify_episode(row, caps)
        key = (row["cohort"], row["condition"], tuple(sorted(row["truth"].items())), row["arm"])
        assert key not in by_key
        by_key[key] = row
        bucket = totals[f"{row['condition']}/{row['arm']}"]
        bucket["cases"] += 1
        for metric in ("released", "confirmations", "units"):
            bucket[metric] += row[metric]
    possible = [(cohort, name, tuple(zip(owners, truth, strict=True)))
                for cohort, owners in (("nextcloud", ("A",)), ("zuul", ("A",)), ("zuul_revise", ("A",)),
                                       ("mixed", ("A", "B")))
                for name in protocol["conditions"]
                for truth in product(protocol["forecast_worlds"], repeat=len(owners))]
    assert set(by_key) == {(*key, arm) for key in possible for arm in [*protocol["controllers"], "budget_rule"]}
    for key in possible:
        partitioned, flat = (by_key[(*key, arm)] for arm in ("component", "flat_exact"))
        assert all(partitioned[metric] == flat[metric] for metric in ("released", "confirmations", "units"))
    for comparison in report["equivalence"].values():
        assert comparison["component"]["value"] == comparison["flat_exact"]["value"]
    assert report["pooled_cap_witness"] == {"static_partition": "3/2", "adaptive_pool": "7/4"}
    audit = {
        "protocol_sha256": digest, "supplement_sha256": ext_digest, "episodes_verified": len(by_key),
        "episode_sha256": sha256(main_raw + extension).hexdigest(), "checked_effects": writes,
        "unauthorized_effects": 0, "matched_component_and_flat_episodes": len(possible),
        "exact_initial_values_matched": len(report["equivalence"]), "totals": totals,
    }
    (root / "verification.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
