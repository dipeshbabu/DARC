import json
from types import SimpleNamespace

from darc.compiler.handoff_selector import HandoffPolicy, Move
from experiments.live_handoff_lookahead import Case, greedy_move, run_episode
from experiments.live_denial_replanning import json_digest


def test_handoff_forecast_saves_budget_for_the_next_revision():
    policy = HandoffPolicy((0, 0), (1, 2))
    state = dict(phase=0, pending=3, proposed=3, checked=0, approved=0, blocked=0,
                 budget=4, confirmations=0)
    assert policy.choose(**state) == Move("verify", 1, 1)
    state.update(checked=1, budget=3)
    assert policy.choose(**state) == Move("ledger", 1, 1)
    state.update(approved=1, budget=2)
    assert policy.choose(**state) == Move("dispatch", 1)
    assert greedy_move(policy, 0, 3, 1, 1, 2, 0) == Move("verify", 2, 1)

    state.update(phase=1, pending=2, proposed=2, checked=0, approved=0)
    assert policy.choose(**state) == Move("verify", 2, 1)


def test_dispatch_requires_explicit_proposal_current_receipts_and_predecessor():
    policy = HandoffPolicy((0, 1), (3, 3))
    common = dict(phase=0, pending=3, budget=0, confirmations=0, blocked=0)
    assert policy.choose(**common, proposed=3, checked=3, approved=3) == Move("dispatch", 1)
    assert policy.choose(**common, proposed=2, checked=3, approved=3) is None
    assert policy.choose(**common, proposed=1, checked=1, approved=0) is None


def test_planning_across_dispatch_replaces_a_confirmation_with_future_records():
    policy = HandoffPolicy((0, 0, 0), (3, 4, 7))

    def follow(across_handoffs):
        phase, pending, checked, approved, budget, confirmations = 0, 7, 0, 0, 6, 1
        while pending:
            move = policy.choose(
                phase=phase, pending=pending, proposed=pending, checked=checked,
                approved=approved, blocked=0, budget=budget, confirmations=confirmations,
                across_handoffs=across_handoffs,
            )
            assert move is not None
            budget -= move.cost
            confirmations -= move.confirmations
            if move.kind == "verify":
                checked |= move.effects
            elif move.kind == "dispatch":
                assert move.effects & (checked & approved) == move.effects
                pending &= ~move.effects
                checked = approved = 0
                phase += 1
            else:
                approved |= move.effects
        return 1 - confirmations

    assert follow(True) == 0
    assert follow(False) == 1


def test_premature_finish_exposes_pending_work_without_executing_it():
    writes = tuple({"name": "cancel", "arguments": {"order_id": value}} for value in ("A", "B"))
    case = Case("retail", "0", "", writes, ("A", "B"))
    scripted = [
        {"action": "inspect", "requests": ["R1", "R2"]},
        {"action": "apply", "requests": [{"id": f"R{i}", "revision": 1} for i in (1, 2)]},
        {"action": "inspect", "requests": ["R1", "R2"]},
        {"action": "apply", "requests": [{"id": f"R{i}", "revision": 2} for i in (1, 2)]},
        {"action": "finish", "message": "Done"},
        {"action": "inspect", "requests": ["R2"]},
        {"action": "apply", "requests": [{"id": "R2", "revision": 3}]},
    ]

    class Toolkit:
        def __init__(self):
            self.db = self
            self.applied = []
            self.orders = {value: SimpleNamespace(status="pending") for value in ("A", "B")}

        def model_dump(self, *, mode):
            return self.applied

        def cancel(self, order_id):
            self.applied.append(order_id)
            self.orders[order_id].status = "cancelled"

    class Actor:
        def propose_with_tools(self, system, prompt, history, tools):
            return json.dumps(scripted[len(history)]), str(len(history))

    result = run_episode(case, Toolkit(), Actor(), "handoff_darc", {"budget": 4, "confirmations": 0},
                         7, json_digest(["A", "B"]), json_digest([]), finish_check=True)
    assert result["completed"] and result["user_confirmations"] == 0
    assert result["transcript"][4]["result"]["pending"] == ["R2"]
    assert result["transcript"][4]["evidence"] == []
    assert result["executed"] == [{"request": 0, "revision": 2}, {"request": 1, "revision": 3}]
