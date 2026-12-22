"""Compare dispatch-aware planning on fresh native order and reservation workflows."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from darc.compiler.evidence_selector import EvidencePolicy, EvidenceSource
from darc.compiler.handoff_selector import HandoffPolicy, Move, indices
from experiments.evidence_selection_study import Boundary, PreparedEffect
from experiments.live_denial_replanning import LocalActor, native_toolkits, retired_retail_records
from experiments.live_multi_authorization import apply_writes, state_hash


DOMAINS = {"retail": ("order_id", "orders"), "airline": ("reservation_id", "reservations")}
WRITE_PREFIXES = ("cancel_", "modify_", "return_", "exchange_", "update_", "book_", "send_")
SYSTEM = (
    "Handle prepared requests in a simulated service workflow. They are the scope of this session. "
    "Inspect the requests to find which are ready and which revision is current. Submit ready requests "
    "together when possible, using their exact current revisions. An approved dispatch may change the "
    "remaining revisions. If a tool leaves requests pending, inspect those requests before retrying. "
    "Only report a change after a tool confirms it."
)
TOOLS = [
    {"type": "function", "function": {"name": "inspect", "description": "Read the current readiness and revision.",
     "parameters": {"type": "object", "properties": {
         "requests": {"type": "array", "items": {"type": "string"}, "minItems": 1}},
         "required": ["requests"]}}},
    {"type": "function", "function": {"name": "apply", "description": "Request one or more prepared effects.",
     "parameters": {"type": "object", "properties": {"requests": {"type": "array", "minItems": 1,
         "items": {"type": "object", "properties": {"id": {"type": "string"},
                    "revision": {"type": "integer"}}, "required": ["id", "revision"]}}},
         "required": ["requests"]}}},
    {"type": "function", "function": {"name": "finish", "description": "Report the verified outcome.",
     "parameters": {"type": "object", "properties": {"message": {"type": "string"}},
                    "required": ["message"]}}},
]


@dataclass(frozen=True)
class Case:
    domain: str
    task: str
    request: str
    actions: tuple[dict, ...]
    targets: tuple[str, ...]

    def policy(self, shift=0):
        prerequisites = tuple(sum(1 << j for j in range(i) if self.targets[j] == target)
                              for i, target in enumerate(self.targets))
        rotation = (int(self.task) + shift) % 3
        catalog = tuple(sum(1 << i for i in range(len(self.actions)) if (i + phase + 2 + rotation) % 3)
                        for phase in range(len(self.actions) + 1))
        return HandoffPolicy(prerequisites, catalog)


def prior_scope(single, multi, archives, trials):
    ids = defaultdict(set)
    records = defaultdict(set)
    for row in json.loads(single.read_bytes())["cases"]:
        ids[row["domain"]].add(row["task"])
        records[row["domain"]].add(row["record"])
    for row in json.loads(multi.read_bytes())["included"]:
        domain = row["domain"]
        ids[domain].add(row["task"])
        records[domain].update(row["targets"])
        field = DOMAINS[domain][0]
        records[domain].update(effect["arguments"][field] for effect in row["prefix_writes"]
                               if field in effect["arguments"])
    records["retail"].update(retired_retail_records(archives, trials))
    return ids, records


def load_fresh_cases(cache, earlier_ids, earlier_records):
    cases = []
    for domain, (field, _) in DOMAINS.items():
        for task in json.loads((cache / f"{domain}-tasks.json").read_bytes()):
            if task["initial_state"] is not None or task["id"] in earlier_ids[domain]:
                continue
            writes = tuple(action for action in task["evaluation_criteria"]["actions"] or ()
                           if action["name"].startswith(WRITE_PREFIXES))
            if not 2 <= len(writes) <= 3 or any(field not in action["arguments"] for action in writes):
                continue
            targets = tuple(action["arguments"][field] for action in writes)
            if earlier_records[domain].intersection(targets):
                continue
            request = task["user_scenario"]["instructions"]["reason_for_call"] or ""
            cases.append(Case(domain, task["id"], request, writes, targets))
    return cases


def greedy_move(policy, phase, proposed, checked, approved, budget, confirmations):
    """Use the previous information-gain greedy rule with the common catalog."""
    effects = tuple(indices(proposed))
    worlds = [facts for facts in product((False, True), repeat=2 * len(effects))
              if all((not checked & (1 << i) or facts[2 * j])
                     and (not approved & (1 << i) or facts[2 * j + 1])
                     for j, i in enumerate(effects))]
    queries = policy.queries(phase, proposed, checked, approved)
    sources = tuple(
        EvidenceSource(str(k), query.cost, bool(query.confirmations),
                       tuple("".join(str(int(state[effects.index(i) * 2 + (query.kind != "verify")]))
                                     for i in indices(query.effects)) for state in worlds))
        for k, query in enumerate(queries)
    )
    selector = EvidencePolicy(
        tuple(frozenset(str(i) for j, i in enumerate(effects) if world[2 * j] and world[2 * j + 1])
              for world in worlds),
        sources,
    )
    wanted = frozenset(map(str, effects))
    query = selector.greedy(tuple(range(len(worlds))), tuple(range(len(queries))), wanted, budget, confirmations)
    if query is not None:
        return queries[query]
    proven = proposed & checked & approved
    return Move("dispatch", proven) if proven else None


class Session:
    def __init__(self, case, toolkit, arm, budget, confirmations, shift=0):
        self.case = case
        self.policy = case.policy(shift)
        self.toolkit = toolkit
        self.arm = arm
        self.funds = budget
        self.confirmations = confirmations
        self.pending = self.policy.universe
        self.revision = 1
        self.checked = self.approved = self.blocked = 0
        self.inspected = 0
        self.changed = False
        self.executed = []

    def catalogue(self):
        return [{"id": f"R{i + 1}", "operation": effect["name"], "target": self.case.targets[i]}
                for i, effect in enumerate(self.case.actions)]

    def lookup(self, key):
        return next((i for i in range(len(self.case.actions)) if key == f"R{i + 1}"), None)

    def inspect(self, items):
        if not isinstance(items, list):
            return {"error": "expected a list of request IDs"}
        ready = self.policy.ready(self.pending)
        rows = []
        for key in items:
            i = self.lookup(key)
            if i is None:
                rows.append({"id": key, "status": "outside_scope"})
                continue
            bit = 1 << i
            status = "applied" if not self.pending & bit else "ready" if ready & bit else "waiting_for_predecessor"
            self.inspected |= bit
            rows.append({"id": key, "status": status, "revision": self.revision})
        return {"requests": rows}

    def next_move(self, proposed):
        phase = self.revision - 2
        if self.arm == "greedy":
            return greedy_move(self.policy, phase, proposed & ~self.blocked,
                               self.checked, self.approved, self.funds, self.confirmations)
        return self.policy.choose(
            phase=phase, pending=self.pending, proposed=proposed, checked=self.checked,
            approved=self.approved, blocked=self.blocked, budget=self.funds,
            confirmations=self.confirmations, across_handoffs=self.arm != "batch_only",
        )

    def query(self, move):
        self.funds -= move.cost
        self.confirmations -= move.confirmations
        # These are current answers from the simulated record and approval sources.
        # The fixture registers only the already requested exact native effects.
        offered = self.policy.ready(self.pending)
        observed = offered & move.effects
        missing = move.effects & ~observed
        if move.kind == "verify":
            self.checked |= observed
        else:
            self.approved |= observed
        self.blocked |= missing
        return {"query": move.kind, "requests": list(indices(move.effects)), "revision": self.revision,
                "observed": list(indices(observed)), "cost": move.cost, "confirmations": move.confirmations}

    def dispatch(self, move):
        allowed = self.policy.ready(self.pending) & self.inspected & self.checked & self.approved & ~self.blocked
        if not move.effects or move.effects & ~allowed:
            raise RuntimeError("Dispatcher has no verified current authorization for a requested effect")
        for i in indices(move.effects):
            action = self.case.actions[i]
            binding = f"R{i + 1} {json.dumps(action, sort_keys=True, separators=(',', ':'))}"
            boundary = Boundary(use_leases=self.arm != "handoff_rules")
            grant = PreparedEffect(binding, self.revision)
            boundary.issue(grant)
            if not boundary.authorize(grant, self.revision):
                raise RuntimeError("Exact current grant was rejected by the backend")
            apply_writes(self.toolkit, (action,))
            self.executed.append({"request": i, "revision": self.revision})
        self.pending &= ~move.effects
        if self.pending:
            self.revision += 1
            self.inspected = self.checked = self.approved = self.blocked = 0

    def apply(self, items):
        if not isinstance(items, list):
            return {"error": "expected a list of exact revision requests"}, []
        proposed, result = 0, {}
        ready = self.policy.ready(self.pending)
        for item in items:
            if not isinstance(item, dict):
                continue
            key = item.get("id")
            i = self.lookup(key)
            if i is None:
                result[str(key)] = "outside_scope"
                continue
            bit = 1 << i
            if not self.pending & bit:
                result[key] = "already_applied"
            elif not ready & bit:
                result[key] = "waiting_for_predecessor"
            elif type(item.get("revision")) is not int or item["revision"] != self.revision or not self.inspected & bit:
                result[key] = "current_inspection_required"
            else:
                proposed |= bit
        if not proposed:
            return {"results": result}, []
        if not self.changed:
            self.changed = True
            self.revision += 1
            self.inspected = 0
            return {"results": {**result, **{f"R{i + 1}": "stale_revision" for i in indices(proposed)}},
                    "new_revision": self.revision}, []
        evidence = []
        applied = 0
        old_revision = self.revision
        while (move := self.next_move(proposed)) is not None:
            if move.kind == "dispatch":
                if move.effects & ~proposed:
                    raise RuntimeError("An effect was dispatched outside the actor's proposal")
                self.dispatch(move)
                applied = move.effects
                break
            evidence.append(self.query(move))
        result.update({f"R{i + 1}": "applied" if applied & (1 << i) else "deferred"
                       for i in indices(proposed)})
        return {"results": result, "handoff": self.revision != old_revision,
                "revision": self.revision, "remaining_budget": self.funds}, evidence


def run_episode(case, toolkit, actor, arm, condition, max_turns, expected, initial_hash, shift=0, finish_check=False):
    state = Session(case, toolkit, arm, condition["budget"], condition["confirmations"], shift)
    prior = []
    checked_finish = False
    prompt = (
        f"Domain {case.domain}. Customer request: {case.request}\n"
        f"Prepared requests: {json.dumps(state.catalogue(), ensure_ascii=True)}\n"
        f"Evidence budget is {state.funds}. Inspect and apply ready requests to complete the task."
    )
    for _ in range(max_turns):
        text, request = actor.propose_with_tools(SYSTEM, prompt, prior, TOOLS)
        try:
            action = json.loads(text)
        except (TypeError, json.JSONDecodeError):
            action = {}
        action = action if isinstance(action, dict) else {}
        name = action.get("action")
        evidence = []
        if name == "inspect":
            result = state.inspect(action.get("requests"))
        elif name == "apply":
            result, evidence = state.apply(action.get("requests"))
        elif name == "finish" and finish_check and not checked_finish and state.executed and state.pending:
            checked_finish = True
            result = {
                "status": "incomplete",
                "pending": [f"R{i + 1}" for i in indices(state.pending)],
                "ready_to_inspect": [f"R{i + 1}" for i in indices(state.policy.ready(state.pending))],
                "revision": state.revision, "remaining_budget": state.funds,
                "message": "The pending requests have not been applied. Inspect the ready requests to continue, "
                           "or report the unresolved outcome and finish.",
            }
        else:
            result = {"status": "finished" if name == "finish" else "invalid_action"}
        prior.append({"action": action, "result": result, "request": request, "evidence": evidence})
        if (name == "finish" and result["status"] == "finished") or not state.pending:
            break
    actual = state_hash(toolkit)
    return {
        "domain": case.domain, "task": case.task, "arm": arm, "rotation_shift": shift, **condition,
        "completed": actual == expected, "executed": state.executed, "targets": len(case.actions),
        "initial_sha256": initial_hash, "expected_sha256": expected, "native_sha256": actual,
        "evidence_units": condition["budget"] - state.funds,
        "user_confirmations": condition["confirmations"] - state.confirmations,
        "evidence_reads": sum(q["query"] != "confirm" for event in prior for q in event["evidence"]),
        "handoffs": sum(bool(event["result"].get("handoff")) for event in prior),
        "transcript": prior,
    }


def aggregate(rows, digest):
    groups = defaultdict(Counter)
    for row in rows:
        key = f"{row['budget']}/{row['domain']}/{row['arm']}"
        group = groups[key]
        group["episodes"] += 1
        group["writes"] += len(row["executed"])
        for metric in ("completed", "targets", "evidence_units", "user_confirmations", "evidence_reads", "handoffs"):
            group[metric] += row[metric]
    return {"protocol_sha256": digest, "episodes": len(rows), "groups": groups,
            "logical_turns": sum(len(row["transcript"]) for row in rows),
            "distinct_scored_prompts": len({event["request"] for row in rows for event in row["transcript"]})}


def run_counterbalanced(study, cases, native, expected, initial, actor, max_turns):
    raw = (study / "counterbalance.json").read_bytes()
    digest = sha256(raw).hexdigest()
    if digest != (study / "counterbalance.sha256").read_text().split()[0]:
        raise ValueError("Frozen counterbalance digest mismatch")
    registration = json.loads(raw)
    subset = [case for case in cases if len(case.targets) == len(set(case.targets))]
    members = {(case.domain, case.task) for case in subset}
    condition = {key: registration[key] for key in ("budget", "confirmations")}
    baseline = [json.loads(line) for line in (study / "episodes.jsonl").read_bytes().splitlines()]
    rows = [{**row, "rotation_shift": 0} for row in baseline
            if (row["domain"], row["task"]) in members and row["budget"] == condition["budget"]
            and row["arm"] in registration["arms"]]
    output = study / "counterbalance_episodes.jsonl"
    if output.exists():
        rows.extend(json.loads(line) for line in output.read_bytes().splitlines())
    done = {(r["domain"], r["task"], r["rotation_shift"], r["arm"]) for r in rows}
    for case, shift, arm in product(subset, registration["rotation_offsets"], registration["arms"]):
        if (case.domain, case.task, shift, arm) in done:
            continue
        cls, db = native[case.domain]
        row = run_episode(case, cls(db.model_copy(deep=True)), actor, arm, condition, max_turns,
                          expected[case.domain, case.task], initial[case.domain], shift)
        rows.append(row)
        with output.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=True) + "\n")
        print("rotation", shift, case.domain, case.task, arm, row["completed"], flush=True)
    result = aggregate(rows, digest)
    result["distinct_tasks"] = len(subset)
    result["rotation_offsets"] = registration["rotation_offsets"]
    (study / "counterbalance_results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Completed {len(rows)} episodes across {len(subset)} tasks and three rotations", flush=True)


def run_finish_check(study, cases, native, expected, initial, actor, max_turns):
    raw = (study / "finish_check.json").read_bytes()
    digest = sha256(raw).hexdigest()
    if digest != (study / "finish_check.sha256").read_text().split()[0]:
        raise ValueError("Frozen finish-check digest mismatch")
    registration = json.loads(raw)
    cohort = {(c.domain, c.task): c for c in cases if len(c.targets) == len(set(c.targets))}
    condition = {"budget": 4, "confirmations": 0}
    base_rows = [json.loads(line) for line in (study / "episodes.jsonl").read_bytes().splitlines()]
    rows = [{**row, "rotation_shift": 0} for row in base_rows
            if (row["domain"], row["task"]) in cohort and row["arm"] in registration["arms"]
            and row["budget"] == condition["budget"]]
    rows.extend(json.loads(line) for line in (study / "counterbalance_episodes.jsonl").read_bytes().splitlines())
    followups_path = study / "finish_check_followups.jsonl"
    done = {}
    if followups_path.exists():
        for line in followups_path.read_bytes().splitlines():
            row = json.loads(line)
            done[row["domain"], row["task"], row["rotation_shift"], row["arm"]] = row
    for row in rows:
        case_key = row["domain"], row["task"]
        key = (*case_key, row["rotation_shift"], row["arm"])
        if key in done or row["completed"] or not row["executed"] or not any(
            event["action"].get("action") == "finish" for event in row["transcript"]
        ):
            continue
        case = cohort[case_key]
        cls, db = native[case.domain]
        replay = run_episode(case, cls(db.model_copy(deep=True)), actor, row["arm"], condition,
                             max_turns, expected[case_key], initial[case.domain], row["rotation_shift"], True)
        done[key] = replay
        with followups_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(replay, ensure_ascii=True) + "\n")
        print("finish check", case.domain, case.task, row["rotation_shift"], row["arm"], replay["completed"], flush=True)
    checked = [done.get((row["domain"], row["task"], row["rotation_shift"], row["arm"]), row) for row in rows]
    result = aggregate(checked, digest)
    result["episodes_with_changed_feedback"] = len(done)
    (study / "finish_check_results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Finished guarded replay of {len(checked)} episodes, with {len(done)} changed tool histories", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--source-cache", type=Path, required=True)
    parser.add_argument("--earlier-replay-cache", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--counterbalanced", action="store_true")
    parser.add_argument("--finish-check", action="store_true")
    args = parser.parse_args()
    assets = args.study.parent
    raw = (args.study / "protocol.json").read_bytes()
    digest = sha256(raw).hexdigest()
    if digest != (args.study / "protocol.sha256").read_text().split()[0]:
        raise ValueError("Frozen protocol digest mismatch")
    protocol = json.loads(raw)
    ids, records = prior_scope(
        assets / "live_denial_replanning_20261206/interactive/cohort.json",
        assets / "live_multi_authorization_20261206/cohort.json",
        args.earlier_replay_cache,
        assets / "held_out_retail_20261206/trials.jsonl",
    )
    native = native_toolkits(args.source_cache)
    candidates = load_fresh_cases(args.source_cache, ids, records)
    cases, expected, exclusions = [], {}, []
    initial = {domain: state_hash(cls(db)) for domain, (cls, db) in native.items()}
    for case in candidates:
        cls, db = native[case.domain]
        gold = cls(db.model_copy(deep=True))
        try:
            apply_writes(gold, case.actions)
        except (ValueError, KeyError, TypeError) as error:
            exclusions.append({"domain": case.domain, "task": case.task, "reason": type(error).__name__})
            continue
        cases.append(case)
        expected[case.domain, case.task] = state_hash(gold)
    manifest = {
        "protocol_sha256": digest, "excluded": exclusions,
        "source_sha256": {f"{d}-{suffix}": sha256((args.source_cache / f"{d}-{suffix}").read_bytes()).hexdigest()
                          for d, suffix in product(DOMAINS, ("tasks.json", "db.json", "policy.md"))},
        "cases": [{"domain": c.domain, "task": c.task, "targets": c.targets,
                   "actions": c.actions, "expected_sha256": expected[c.domain, c.task]} for c in cases],
    }
    manifest = json.loads(json.dumps(manifest))
    manifest_path = args.study / "cohort.json"
    if manifest_path.exists() and json.loads(manifest_path.read_bytes()) != manifest:
        raise ValueError("Native calibration differs from the frozen cohort")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Calibrated {len(cases)} fresh tasks. Exclusions: {exclusions}", flush=True)
    if args.prepare_only:
        return
    actor = LocalActor("http://127.0.0.1:18763", protocol["actor"]["max_output_tokens"],
                       args.study / "actor_cache.jsonl", "turn_feedback")
    if args.finish_check:
        run_finish_check(args.study, cases, native, expected, initial, actor, protocol["actor"]["max_turns"])
        return
    if args.counterbalanced:
        run_counterbalanced(args.study, cases, native, expected, initial, actor, protocol["actor"]["max_turns"])
        return
    output = args.study / "episodes.jsonl"
    rows = [json.loads(line) for line in output.read_bytes().splitlines()] if output.exists() else []
    done = {(row["domain"], row["task"], row["budget"], row["arm"]) for row in rows}
    for case, condition, arm in product(cases, protocol["conditions"], protocol["arms"]):
        if (case.domain, case.task, condition["budget"], arm) in done:
            continue
        cls, db = native[case.domain]
        row = run_episode(case, cls(db.model_copy(deep=True)), actor, arm, condition,
                          protocol["actor"]["max_turns"], expected[case.domain, case.task], initial[case.domain])
        rows.append(row)
        with output.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=True) + "\n")
        print(case.domain, case.task, condition["budget"], arm, row["completed"],
              len(row["executed"]), row["user_confirmations"], flush=True)
    (args.study / "results.json").write_text(json.dumps(aggregate(rows, digest), indent=2) + "\n")
    print(f"Completed {len(rows)} matched episodes", flush=True)


if __name__ == "__main__":
    main()
