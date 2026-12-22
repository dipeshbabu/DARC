from copy import deepcopy
import json
from types import SimpleNamespace

from experiments.live_denial_replanning import Case, episode, json_digest


class TestDB:
    __test__ = False

    def __init__(self):
        self.orders = {"#W123": SimpleNamespace(status="pending")}

    def model_copy(self, *, deep):
        assert deep
        return deepcopy(self)

    def model_dump(self, *, mode):
        assert mode == "json"
        return {"orders": {key: value.status for key, value in self.orders.items()}}


class TestTools:
    __test__ = False

    def __init__(self, db):
        self.db = db

    def cancel_pending_order(self, order_id, reason):
        assert reason == "no longer needed"
        assert self.db.orders[order_id].status == "pending"
        self.db.orders[order_id].status = "cancelled"


def run(arm, actions):
    class Actor:
        interface_revision = "turn_feedback"

        def propose(self, case, history):
            return json.dumps(actions[len(history)]), str(len(history))

    database = TestDB()
    return episode(
        Case("retail", "test", "#W123", {"order_id": "#W123", "reason": "no longer needed"}, {}, True),
        arm, Actor(), (TestTools, database),
        {"evidence_budget": 4, "confirmation_budget": 1, "max_decisions_per_episode": len(actions)},
        json_digest({"orders": {"#W123": "cancelled"}}),
    )


def test_actor_must_refresh_the_record_before_cancel():
    original = {"action": "cancel", "record": "W123", "revision": 1, "reason": "no longer needed"}
    current = {**original, "revision": 2}
    result = run("selector_darc", [original, current, {"action": "inspect", "record": "W123"}, current])

    assert result["complete_after_denial"]
    assert result["user_confirmations"] == 0
    assert result["evidence_reads"] == 2
    assert result["transcript"][0]["result"].startswith("denied_stale_record")
    assert result["transcript"][1]["result"].startswith("denied_revision_or_arguments")
    assert result["transcript"][2]["parsed_action"]["record"] == "W123"
    assert result["transcript"][3]["result"] == "cancelled"


def test_fresh_read_does_not_bypass_authorization():
    original = {"action": "cancel", "record": "#W123", "revision": 1, "reason": "no longer needed"}
    result = run("withhold", [original, {"action": "inspect", "record": "#W123"}, {**original, "revision": 2}])

    assert result["stale_denial"] and result["fresh_inspection"]
    assert not result["complete_after_denial"]
    assert result["observed_state_sha256"] == result["initial_state_sha256"]
    assert result["transcript"][-1]["result"] == "denied_missing_current_authorization"
