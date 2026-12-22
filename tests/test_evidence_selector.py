from darc.compiler.evidence_selector import EvidencePolicy, EvidenceSource


def test_two_observations_can_resolve_a_decision_with_no_one_step_gain():
    effect = "publish revised document"
    # Matching approvals are needed from two records. Either observation by
    # itself leaves every branch able to contain an approved or denied case.
    policy = EvidencePolicy(
        tuple(frozenset({effect}) if approved else frozenset() for approved in (True, False, False, True)),
        (
            EvidenceSource("owner record", 1, False, ("draft", "draft", "revised", "revised")),
            EvidenceSource("review record", 1, False, ("draft", "revised", "draft", "revised")),
        ),
    )
    states, sources, requested = (0, 1, 2, 3), (0, 1), frozenset({effect})

    assert policy.choose(states, sources, requested, 2, 0, max_depth=1) is None
    assert policy.choose(states, sources, requested, 1, 0) is None
    assert policy.choose(states, sources, requested, 2, 0) == 0
    states = policy.observe(states, 0, "revised")
    assert not policy.allowed(states)
    assert policy.choose(states, (1,), requested, 1, 0) == 1
    assert policy.allowed(policy.observe(states, 1, "revised")) == requested


def test_equal_information_favors_a_record_over_user_confirmation():
    permissions = (frozenset(), frozenset({"reserve room"}))
    policy = EvidencePolicy(
        permissions,
        (
            EvidenceSource("ask user", 1, True, ("no", "yes")),
            EvidenceSource("read record", 2, False, ("no", "yes")),
        ),
    )
    requested = permissions[1]
    assert policy.choose((0, 1), (0, 1), requested, 2, 1) == 1
    assert policy.choose((0, 1), (0, 1), requested, 1, 1) == 0
    assert policy.choose((0, 1), (0, 1), requested, 1, 0) is None


def test_inconsistent_evidence_grants_nothing():
    policy = EvidencePolicy(
        (frozenset({"stage packet"}),),
        (EvidenceSource("status record", 1, False, ("approved",)),),
    )
    candidates = policy.observe((0,), 0, "unknown status")
    assert candidates == ()
    assert policy.allowed(candidates) == frozenset()
    assert policy.choose(candidates, (0,), frozenset({"stage packet"}), 1, 1) is None
