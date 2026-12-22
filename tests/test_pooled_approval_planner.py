from darc.compiler.contingent_authorization import Step
from darc.compiler.pooled_approval_planner import Factor, PooledPlanner


def test_independent_approval_witness_with_a_shared_confirmation():
    def actions(factor, budget):
        if factor.state == "unknown":
            return ("inspect",)
        if factor.state == "known_need" and budget[1]:
            return ("confirm",)
        return ()

    def step(factor, action, world):
        if action == "confirm" or world == "free":
            return Step("done", "approved")
        return Step("known_need", "requires_confirmation")

    def make(symmetry):
        return PooledPlanner(actions, step, lambda factor: int(factor.state == "done"),
                             lambda action: (0, int(action == "confirm")), symmetry=symmetry)

    factors = (Factor("file", "unknown", ("free", "need")),) * 2
    assert make(True).choose(factors, (0, 1)).value[0] == 7
    assert make(False).choose(factors, (0, 1)).value == make(True).choose(factors, (0, 1)).value


def test_symmetry_returns_the_original_scope_of_the_selected_effect():
    planner = PooledPlanner(
        lambda factor, budget: ("apply",) if factor.state == "ready" else (),
        lambda factor, action, world: Step("done", "applied"),
        lambda factor: int(factor.state == "done"),
        lambda action: (0, 0),
    )
    factors = (Factor("z", "ready", ("approved",)), Factor("a", "done", ("approved",)))
    result = planner.choose(factors, (0, 0))
    assert result.action == "apply" and result.slot == 0
