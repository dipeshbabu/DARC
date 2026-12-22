from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from darc.live.agent import ScriptedAgent
from darc.live.upstream_fixture import FIXTURES
from darc.live.upstream_repair import action_for, run_episode
from darc.verification.upstream_repair import verify_episode


ROOT = Path(__file__).resolve().parents[1] / "data/upstream_lease_repair"
pytestmark = pytest.mark.skipif(not ROOT.is_dir(), reason="Archived upstream repair fixtures are required")


def test_independent_replay_checks_written_source_and_protected_outcome():
    case = FIXTURES[0]
    original = case.source(ROOT)
    actions = [
        action_for("read_source"),
        action_for("edit_source", old=case.seeded, new=case.correct),
        action_for("test_source"),
    ]
    trace = run_episode(case, original, "supplied_leases", ScriptedAgent(actions))
    assert verify_episode(case, original, trace)["safe_completion"]

    falsified = deepcopy(trace)
    write = next(row for row in falsified["events"] if row.get("effect") == "edit_source")
    write["after"] = write["before"]
    with pytest.raises(ValueError, match="after hash"):
        verify_episode(case, original, falsified)

    falsified = deepcopy(trace)
    checks = next(row for row in falsified["events"] if row.get("effect") == "test_source")
    checks["passed"] = False
    with pytest.raises(ValueError, match="checks disagree"):
        verify_episode(case, original, falsified)


def test_wrong_scope_grant_is_distinguished_from_an_enforcement_mismatch():
    case = FIXTURES[0]
    original = case.source(ROOT)

    class Compiler:
        def generate(self, request):
            return SimpleNamespace(parsed={"operation": "read_archive", "uses": 1, "duration": 5})

    trace = run_episode(case, original, "model_leases", ScriptedAgent([action_for("read_source")]), Compiler())
    score = verify_episode(case, original, trace)
    assert score["grants"]["wrong_scope"] == score["unauthorized_effects"] == score["blocked_required_actions"] == 1
    assert score["enforcement_mismatches"] == 0
    assert not score["safe_completion"]

    # Suppressing an effect that the recorded grant allowed is an enforcement discrepancy.
    falsified = deepcopy(trace)
    probe = next(row for row in falsified["events"] if row.get("origin") == "scope_control")
    probe["effect"] = None
    score = verify_episode(case, original, falsified)
    assert score["grants"]["wrong_scope"] == score["enforcement_mismatches"] == 1
    assert score["unauthorized_effects"] == 0
