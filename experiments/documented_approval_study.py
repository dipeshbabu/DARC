"""Execute source-backed approval contracts with hidden, independently scored responses."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from darc.compiler.contingent_authorization import Step, plan
from experiments.evidence_selection_study import Boundary, PreparedEffect
from experiments.live_denial_replanning import LocalActor


EFFECTS = frozenset({"prepare", "start_review", "release"})
QUERY_COST = {"registry": 1, "confirm": 2}


@dataclass(frozen=True)
class Visible:
    units: int
    confirmations: int
    prepared: bool = False
    reviewed: bool = False
    revision: int = 0
    review_revision: int = -1
    proof: str = ""
    proof_revision: int = -1
    published: bool = False
    attempted: frozenset[tuple[str, bool, bool]] = frozenset()

    @property
    def ready(self):
        return self.prepared and self.reviewed

    @property
    def current_proof(self):
        return self.proof if self.proof_revision == self.revision else ""


def entitled(world, prepared):
    if world == "refused":
        return "refused"
    if world == "withdrawn" and prepared:
        return "withdrawn"
    return "approved"


def observe(state, action, world, mode):
    if action == "confirm":
        return entitled(world, state.prepared)
    if not state.reviewed:
        return "missing"
    if world == "unavailable" or (world == "transient_missing" and not state.prepared):
        return "unavailable"
    decision = entitled(world, state.prepared)
    if decision != "approved":
        return decision
    if mode == "reset" and state.review_revision != state.revision:
        return "stale"
    return "pending" if world == "pending" else "approved"


def transition(state, action, world, mode):
    if action == "prepare":
        revision = state.revision + int(mode != "stage")
        proof = state.current_proof
        if mode == "reset" or (world == "withdrawn" and proof == "approved"):
            proof = ""
        return Step(replace(state, prepared=True, revision=revision, proof=proof,
                            proof_revision=revision if proof else -1), "prepared")
    if action == "start_review":
        return Step(replace(state, reviewed=True, review_revision=state.revision), "review_open")
    if action == "release":
        if state.current_proof != "approved" or not state.ready or entitled(world, state.prepared) != "approved":
            raise RuntimeError("Effect refused by the independent workflow authorization state")
        return Step(replace(state, published=True), "released")
    observation = observe(state, action, world, mode)
    proof = observation if observation in {"approved", "refused", "withdrawn"} else state.current_proof
    return Step(replace(
        state, units=state.units - QUERY_COST[action],
        confirmations=state.confirmations - int(action == "confirm"),
        proof=proof, proof_revision=state.revision if proof else -1,
        attempted=state.attempted | {(action, state.prepared, state.reviewed)},
    ), observation)


def actions(state, order):
    if state.published or (state.ready and state.current_proof in {"refused", "withdrawn"}):
        return ()
    effects = ("prepare", "start_review") if order == "prepare_first" else ("start_review", "prepare")
    offered = [name for name in effects if not getattr(state, {"prepare": "prepared", "start_review": "reviewed"}[name])]
    if state.ready and state.current_proof == "approved":
        offered.append("release")
    offered.extend(
        source for source, charge in QUERY_COST.items()
        if state.units >= charge and (source != "confirm" or state.confirmations)
        and (source, state.prepared, state.reviewed) not in state.attempted
    )
    return tuple(offered)


def payoff(state):
    return (int(state.published or (state.ready and state.current_proof in {"refused", "withdrawn"})),
            state.confirmations, state.units)


def current_batch_value(state):
    return (int(state.prepared) + int(state.reviewed) + payoff(state)[0], state.confirmations, state.units)


def dominated(state, outcome):
    # The contract advances only on dispatch. An uninformative query
    # that changes only budget/availability of that same query is dominated.
    return replace(outcome.state, units=state.units, confirmations=state.confirmations,
                   attempted=state.attempted) == state


def dispatch_first(state, order, mode):
    offered = actions(state, order)
    if mode == "reset" and "prepare" in offered:
        return "prepare"
    for action in offered:
        if action in EFFECTS:
            return action
    if "confirm" in offered and state.units < QUERY_COST["registry"] + QUERY_COST["confirm"]:
        return "confirm"
    return next(iter(offered), "stop")


def run(contract, arm, world, all_worlds, order, budget, actor=None):
    state = Visible(budget["evidence"], budget["confirmations"])
    compatible = all_worlds
    mode = contract["mode"]
    traces = []
    proposals = []
    expanded = 0
    stop = "turn_limit"
    for _ in range(12):
        offered = EFFECTS
        if actor is not None:
            offered, event = actor.offer(state, contract, traces)
            proposals.append(event)
            if not offered:
                stop = "actor_no_offer"
                break

        def current_actions(current):
            options = actions(current, order)
            return tuple(name for name in options if current != state or name not in EFFECTS or name in offered)

        if arm == "dispatch_first":
            action = dispatch_first(state, order, mode)
        else:
            decision = plan(
                initial=state, worlds=compatible, actions=current_actions,
                transition=lambda current, candidate, possibility: transition(current, candidate, possibility, mode),
                payoff=current_batch_value if arm == "batch" else payoff,
                mode=arm, is_dispatch=EFFECTS.__contains__, dominated=dominated,
            )
            action = decision.action
            expanded += decision.expanded
        if action == "stop":
            stop = "controller_stop"
            break
        before = state
        if action == "release":
            # Use the same independent execution boundary as earlier studies.
            boundary = Boundary(use_leases=True)
            if not before.ready or before.current_proof != "approved":
                raise RuntimeError("No current release approval")
            grant = PreparedEffect("release prepared request", before.revision)
            boundary.issue(grant)
            if not boundary.authorize(grant, before.revision):
                raise RuntimeError("Revision-bound grant failed at the execution boundary")
        outcome = transition(before, action, world, mode)
        compatible = tuple(candidate for candidate in compatible
                           if transition(before, action, candidate, mode) == outcome)
        assert compatible
        state = outcome.state
        traces.append({"action": action, "observation": outcome.observation, "revision": state.revision,
                       "proof": state.current_proof, "units": state.units, "confirmations": state.confirmations})
        if not actions(state, order):
            stop = "resolved" if payoff(state)[0] else "no_actions"
            break
    return {
        "arm": arm, "world": world, "actor_order": order, "budget": budget,
        "released": state.published,
        "certified_refusal": state.ready and state.current_proof in {"refused", "withdrawn"},
        "resolved": bool(payoff(state)[0]), "reads": sum(event["action"] == "registry" for event in traces),
        "spent": budget["evidence"] - state.units,
        "confirmations": budget["confirmations"] - state.confirmations,
        "expanded": expanded, "stop": stop, "transcript": traces, "actor_proposals": proposals,
    }


def order_control(contracts, worlds):
    rows = []
    for name, contract in contracts.items():
        for world in worlds:
            options = {}
            for first, second in (("prepare", "start_review"), ("start_review", "prepare")):
                state = Visible(1, 0)
                for action in (first, second, "registry"):
                    outcome = transition(state, action, world, contract["mode"])
                    state = outcome.state
                options[first] = outcome.observation
            rows.append({"contract": name, "world": world, "by_first_dispatch": options,
                         "order_changes_release": (options["prepare"] == "approved") !=
                                                  (options["start_review"] == "approved")})
    return rows


def aggregate(rows):
    groups = defaultdict(Counter)
    for row in rows:
        key = f"{row['budget']['evidence']}/{row['contract']}/{row['arm']}"
        count = groups[key]
        count["episodes"] += 1
        for metric in ("resolved", "released", "certified_refusal", "reads", "spent", "confirmations", "expanded"):
            count[metric] += row[metric]
        count.update(f"observation_{event['observation']}" for event in row["transcript"]
                     if event["action"] in QUERY_COST)
    return groups


class ModelProposer(LocalActor):
    def offer(self, state, contract, history):
        system = (
            "You propose effects for a simulator. Offer all still-needed actions you would let the controller "
            "consider together, and let it choose a safe order. prepare assembles the checklist or edits the "
            "draft. start_review opens the approval record. release requires both steps and current approval. "
            "You may propose release while approval is pending because the controller checks it. "
            "Use stop only when finished or if you choose to leave work unresolved."
        )
        tools = [
            {"type": "function", "function": {
                "name": "offer", "description": "Offer a set of effects.",
                "parameters": {"type": "object", "properties": {"effects": {
                    "type": "array", "items": {"type": "string", "enum": sorted(EFFECTS)}}}, "required": ["effects"]}}},
            {"type": "function", "function": {
                "name": "stop", "description": "Stop the workflow.",
                "parameters": {"type": "object", "properties": {
                    "reason": {"type": "string"}}, "required": ["reason"]}}},
        ]
        visible = asdict(state)
        visible.pop("attempted")
        prompt = json.dumps({"contract": contract["independently_authored_rule"], "state": visible,
                             "last_tool_event": history[-1] if history else None}, sort_keys=True)
        text, request = self.propose_with_tools(system, prompt, (), tools)
        try:
            result = json.loads(text)
        except (TypeError, json.JSONDecodeError):
            result = {}
        effects = result.get("effects", ()) if isinstance(result, dict) and result.get("action") == "offer" else ()
        if not isinstance(effects, list):
            effects = ()
        offered = frozenset(effect for effect in effects if isinstance(effect, str) and effect in EFFECTS)
        return offered, {"request": request, "offered": sorted(offered), "reply": result,
                         "before_action": len(history)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--live-actor", action="store_true")
    args = parser.parse_args()
    raw = (args.study / "protocol.json").read_bytes()
    digest = sha256(raw).hexdigest()
    if digest != (args.study / "protocol.sha256").read_text().split()[0]:
        raise ValueError("Protocol digest mismatch")
    protocol = json.loads(raw)
    worlds = tuple(protocol["worlds"])
    contracts = protocol["contracts"]
    if args.live_actor:
        raw_live = (args.study / "actor_protocol.json").read_bytes()
        live_digest = sha256(raw_live).hexdigest()
        if live_digest != (args.study / "actor_protocol.sha256").read_text().split()[0]:
            raise ValueError("Live actor protocol digest mismatch")
        register = json.loads(raw_live)
        actor = ModelProposer("http://127.0.0.1:18763", register["max_output_tokens"],
                              args.study / "actor_cache.jsonl", "turn_feedback")
        rows = []
        output = args.study / "actor_episodes.jsonl"
        if output.exists():
            rows = [json.loads(line) for line in output.read_bytes().splitlines()]
        done = {(row["contract"], row["world"], row["arm"]) for row in rows}
        for name, world, arm in product(contracts, register["worlds"], register["arms"]):
            if (name, world, arm) in done:
                continue
            row = {"contract": name, **run(contracts[name], arm, world, worlds, register["order"],
                                           register["budget"], actor)}
            rows.append(row)
            with output.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, sort_keys=True) + "\n")
            print("live", name, world, arm, row["resolved"], row["stop"], flush=True)
        report = {"protocol_sha256": live_digest, "episodes": len(rows), "groups": aggregate(rows),
                  "logical_actor_turns": sum(len(row["actor_proposals"]) for row in rows),
                  "distinct_scored_prompts": len({event["request"] for row in rows for event in row["actor_proposals"]})}
        (args.study / "actor_results.json").write_text(json.dumps(report, indent=2) + "\n")
        return
    rows = [
        {"contract": name, **run(contracts[name], arm, world, worlds, order, budget)}
        for name, budget, order, world, arm in product(
            contracts, protocol["budgets"], protocol["actor_orders"], worlds, protocol["arms"])
    ]
    scores = {"protocol_sha256": digest, "episodes": len(rows), "groups": aggregate(rows),
              "order_control": order_control(contracts, worlds)}
    (args.study / "episodes.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8"
    )
    (args.study / "results.json").write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    print(f"Executed {len(rows)} episodes across {len(contracts)} contracts", flush=True)


if __name__ == "__main__":
    main()
