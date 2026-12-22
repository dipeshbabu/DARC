from darc.compiler.approval_components import ApprovalStep, approval_components
from experiments.coupled_approval_study import Contract, compiled_portfolio, exact_initial, flat_contract
from experiments.coupled_approval_study import make_workflow, pooled_counterexample


def test_components_close_over_cross_scope_invalidation_and_shared_observations():
    steps = (
        ApprovalStep("first", "file-a"),
        ApprovalStep("second", "file-b", invalidates=("first",), observation_group="shared"),
        ApprovalStep("third", "file-c", observation_group="shared"),
        ApprovalStep("independent", "file-d"),
    )
    assert approval_components(steps) == (("first", "second", "third"), ("independent",))


def test_fixed_caps_sum_matches_small_joint_exact_value():
    specs = (("A", "nextcloud"), ("B", "zuul"))
    worlds = ("recorded", "declined")
    stages, groups, components, caps = compiled_portfolio(
        specs, {"additional_units": 0, "confirmations": 0}, worlds
    )
    assert len(groups) == 2
    joint = flat_contract(stages, specs, caps, worlds)
    assert exact_initial(components)["value"] == exact_initial((joint,))["value"]


def test_revising_patchset_invalidates_both_prior_approvals():
    contract = Contract(make_workflow("A", "zuul_revise"), ("A",), ((5, 0),), ("recorded",))
    state = contract.initial
    for action in ("read:A.verified", "apply:A.verified", "read:A.workflow",
                   "apply:A.workflow", "apply:A.new_patchset"):
        assert action in contract.actions(state)
        state = contract.step(state, action, "recorded").state
    assert "apply:A.enqueue" not in contract.actions(state)
    assert not state.proofs and state.done == {"A.new_patchset"}


def test_shared_confirmation_cap_can_benefit_from_adaptive_allocation():
    assert pooled_counterexample() == {"static_partition": "3/2", "adaptive_pool": "7/4"}
