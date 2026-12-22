import pytest

from experiments.documented_approval_study import Visible, actions, payoff, run, transition


def test_reset_order_changes_current_approval_and_retained_order_does_not():
    def receipt(mode, order):
        state = Visible(1, 0)
        for action in (*order, "registry"):
            state = transition(state, action, "accepted", mode).state
        return state.current_proof

    assert receipt("reset", ("prepare", "start_review")) == "approved"
    assert receipt("reset", ("start_review", "prepare")) == ""
    assert receipt("retain", ("start_review", "prepare")) == "approved"
    assert receipt("stage", ("start_review", "prepare")) == "approved"


def test_revision_change_rejects_old_approval_and_observes_withdrawal():
    state = Visible(2, 0)
    for action in ("start_review", "registry", "prepare"):
        state = transition(state, action, "withdrawn", "reset").state
    assert "release" not in actions(state, "start_first")
    with pytest.raises(RuntimeError):
        transition(state, "release", "withdrawn", "reset")
    state = transition(state, "registry", "withdrawn", "reset").state
    assert state.current_proof == "withdrawn" and payoff(state)[0] == 1


def test_pruned_search_matches_contingent_decisions_with_negative_responses():
    worlds = ("accepted", "pending", "refused", "withdrawn", "transient_missing", "unavailable")
    for world in worlds:
        budget = {"evidence": 3, "confirmations": 1}
        conventional = run({"mode": "reset"}, "contingent", world, worlds, "start_first", budget)
        pruned = run({"mode": "reset"}, "handoff", world, worlds, "start_first", budget)
        assert pruned["transcript"] == conventional["transcript"]
        assert pruned["expanded"] <= conventional["expanded"]
