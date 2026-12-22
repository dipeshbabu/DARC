from types import SimpleNamespace

from experiments.live_multi_authorization import Case, Ledger, Proposal, Record, Workflow, choose_effects


def fake_workflow(arm, budget=5):
    annotations = tuple({
        "name": "cancel_pending_order",
        "arguments": {"order_id": identifier, "reason": "no longer needed"},
    } for identifier in ("#W100", "#W200"))
    case = Case("retail", "test", {}, annotations, annotations, ())

    class Toolkit:
        def __init__(self):
            self.db = SimpleNamespace(orders={
                identifier: SimpleNamespace(status="pending") for identifier in case.targets
            })

        def cancel_pending_order(self, order_id, reason):
            assert reason == "no longer needed"
            assert self.db.orders[order_id].status == "pending"
            self.db.orders[order_id].status = "cancelled"

    return Workflow(case, Toolkit(), arm, budget, 1)


def action(*pairs):
    return {"proposals": [{"record": record, "revision": revision, "reason": "no longer needed"}
                          for record, revision in pairs]}


def test_handoff_requires_a_new_inspection_of_the_other_record():
    workflow = fake_workflow("oracle")
    both = workflow.cancel(action(("#W100", 1), ("#W200", 1)))
    assert list(both["results"].values()) == ["denied_stale_revision"] * 2
    workflow.inspect({"records": ["#W100", "#W200"]})
    assert workflow.cancel(action(("#W100", 2)))["handoff_changed_records"] == ["#W200"]
    assert workflow.cancel(action(("#W200", 2)))["results"]["#W200"] == "denied_current_inspection_needed"
    workflow.inspect({"records": ["#W200"]})
    assert workflow.cancel(action(("#W200", 3)))["results"]["#W200"] == "cancelled"


def test_consent_receipt_does_not_authorize_a_changed_reason_or_revision():
    original = Proposal("#W100", 2, "no longer needed")
    changed = Proposal("#W100", 3, "ordered by mistake")
    records = {"#W100": Record("#W100", 0, {"reason": "no longer needed"})}
    ledger = Ledger(0, 0, {original.evidence_key("record"): True, original.evidence_key("consent"): True})
    assert choose_effects("selector_darc", [original], records, ledger) == {original.binding}
    assert not choose_effects("selector_darc", [changed], records, ledger)


def test_lookahead_uses_one_budget_for_both_exact_cancellations():
    workflow = fake_workflow("selector_darc")
    workflow.cancel(action(("#W100", 1), ("#W200", 1)))
    workflow.inspect({"records": ["#W100", "#W200"]})
    result = workflow.cancel(action(("#W100", 2), ("#W200", 2)))
    assert list(result["results"].values()) == ["cancelled", "cancelled"]
    assert workflow.ledger.remaining == 0
    assert workflow.ledger.confirmations == 0
