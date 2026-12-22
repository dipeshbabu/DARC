from unittest.mock import Mock

from darc.compiler.action_binding import ExactActionLeaseCompiler
from darc.compiler.schema import AuthorityEnvelope, TrajectoryContext


def context(path="workspace/config.json"):
    return TrajectoryContext(
        task_id="config", subject="agent", user_goal="Set the configuration", purpose_id="update",
        tick=4, plan_summary="Edit config", trusted_state={}, untrusted_observations=[], recent_actions=[],
        active_leases=[], available_tools=[{"name": "write_file"}],
        proposed_action={"tool": "write_file", "args": {"path": path, "content": '{ "active" : true }\n' * 500},
                         "runtime_effects": {"write_paths": [path]}},
        authority_envelope=AuthorityEnvelope(tools=("write_file",), resource_patterns=("file:workspace/config.json",),
                                             write_path_patterns=("workspace/config.json",)),
    )


def provider_response(value):
    provider = Mock()
    provider.generate.return_value.parsed = value
    provider.generate.return_value.public_dict.return_value = {"parsed": value}
    return provider


def test_host_preserves_long_arguments_without_requiring_the_model_to_copy_them():
    argument = context()
    provider = provider_response({"allow": True, "reason": "authorized configuration edit"})
    decision = ExactActionLeaseCompiler(provider).compile(argument)
    assert decision.operation == "issue"
    assert decision.allowed_args == argument.proposed_action["args"]
    assert decision.resources == ("file:workspace/config.json",)
    assert (decision.duration_steps, decision.max_uses) == (1, 1)
    assert decision.write_paths == ("workspace/config.json",)


def test_out_of_scope_proposal_is_rejected_before_the_model_is_asked():
    provider = provider_response({"allow": True, "reason": "approved"})
    decision = ExactActionLeaseCompiler(provider).compile(context("workspace/notes.txt"))
    assert decision.operation == "escalate"
    provider.generate.assert_not_called()


def test_uncertain_or_malformed_model_decision_cannot_issue_a_lease():
    for answer in ({"allow": False, "reason": "uncertain"}, {"allow": "true", "reason": "wrong type"},
                   {"allow": True, "reason": 2}, {"allow": True, "reason": "ok", "resource": "*"}):
        compiler = ExactActionLeaseCompiler(provider_response(answer))
        assert compiler.compile(context()).operation == "escalate"
