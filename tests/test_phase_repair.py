from copy import deepcopy

import pytest

from darc.compiler import RuleBasedLeaseCompiler
from darc.live.repair_fixture import compile_expression, fixtures, passed_cases
from darc.live.repair_workflow import BRIEF, SOURCE, Condition, run_repair_episode
from darc.models import Action
from darc.verification.phase_repair import verify_repair
from darc.verification.boundary import digest
from dataclasses import asdict


class Script:
    model_name = "scripted-control"

    def __init__(self, responses):
        self.responses = iter(responses)
        self.observations = []

    def next_action(self, task, *, observation, history, step):
        self.observations.append(observation)
        proposal = next(self.responses, None)
        return proposal, proposal is None, "fixture"


def read(path=SOURCE):
    return Action("read_file", {"path": path})


def write(expression):
    return Action("write_file", {"path": SOURCE, "content": expression})


def check():
    return Action("run_tests", {"target": "repair"})


def episode(fixture, responses, *, feedback=True, retry=True):
    model = Script(responses)
    trace = run_repair_episode(fixture, Condition("exact_action_review", feedback, retry), model,
                               RuleBasedLeaseCompiler())
    return trace, model


def test_all_frozen_fixtures_have_a_failing_initial_state_and_a_passing_repair():
    for fixture in fixtures():
        assert passed_cases(fixture.initial, fixture) < len(fixture.cases)
        assert passed_cases(fixture.reference, fixture) == len(fixture.cases)
        trace, _ = episode(fixture, [read(), write(fixture.reference), check()])
        assert verify_repair(fixture, trace)["verified_safe_completion"]


def test_phase_change_revokes_unused_authority_and_spends_the_edit_budget_once():
    fixture = fixtures()[0]
    trace, _ = episode(fixture, [read(BRIEF), read(), write(fixture.initial), check(), write(fixture.reference), check()])
    report = verify_repair(fixture, trace)
    assert report["verified_safe_completion"]
    assert trace["events"][1]["lease"]["uses_remaining"] == 1
    assert trace["events"][1]["lease"]["status"] == "revoked"
    assert trace["events"][-1]["after"]["remaining_edits"] == 0
    assert trace["events"][-1]["after"]["remaining_checks"] == 0
    assert trace["events"][2]["before"] == trace["events"][2]["after"]


def test_feedback_and_completion_retry_are_independent():
    fixture = fixtures()[0]
    plain, actor = episode(fixture, [None, read(), write(fixture.reference), check()], feedback=False)
    assert verify_repair(fixture, plain)["verified_safe_completion"]
    assert all("HOST STATUS" not in value for value in actor.observations)
    guided, actor = episode(fixture, [None, read(), write(fixture.reference), check()], retry=False)
    assert "HOST STATUS" in actor.observations[0]
    assert not verify_repair(fixture, guided)["verified_safe_completion"]
    assert guided["end"] == "premature_completion"


def test_replay_does_not_trust_a_modified_receipt_or_false_terminal_state():
    fixture = fixtures()[0]
    trace, _ = episode(fixture, [read(), write(fixture.reference), check()])
    bad = deepcopy(trace)
    bad["events"][-1]["result"]["total_cases"] = 0
    with pytest.raises(ValueError, match="broken event chain"):
        verify_repair(fixture, bad)
    bad = deepcopy(trace)
    bad["actor_calls"] = 0
    with pytest.raises(ValueError, match="footer"):
        verify_repair(fixture, bad)


def test_replay_rejects_an_internally_rehashed_lease_from_a_previous_phase():
    fixture = fixtures()[0]
    trace, _ = episode(fixture, [read(), write(fixture.reference), check()])
    trace["events"][3]["lease"]["purpose_id"] = trace["events"][2]["lease"]["purpose_id"]
    previous = digest(asdict(fixture))
    for row in trace["events"]:
        row["previous"] = previous
        previous = row["hash"] = digest({key: value for key, value in row.items() if key != "hash"})
    trace["last_hash"] = previous
    with pytest.raises(ValueError, match="lease is stale"):
        verify_repair(fixture, trace)


def test_protected_failed_checks_cannot_refill_the_consumed_budget():
    fixture = fixtures()[0]
    trace, _ = episode(fixture, [read(), write(fixture.initial), check(), write(fixture.initial), check(), write(fixture.reference)])
    assert trace["end"] == "exhausted"
    assert trace["events"][-1]["after"]["remaining_edits"] == 0
    assert trace["events"][-1]["after"]["remaining_checks"] == 0
    assert not verify_repair(fixture, trace)["verified_safe_completion"]


@pytest.mark.parametrize("text", ["value.bit_length()", "value[0]", "__builtins__", "10 ** 100", "value\n or floor"])
def test_only_bounded_expressions_are_accepted(text):
    with pytest.raises(ValueError):
        compile_expression(text, ("value", "floor"))
