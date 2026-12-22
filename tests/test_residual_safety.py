from __future__ import annotations

import unittest

from darc.controller.darc_controller import DARCController
from darc.ingest.normalize import event_to_action
from darc.models import Action, IntentCard
from darc.typestate.engine import BLOCKED, HUMAN, NORMAL


def intent(needed: bool = True) -> IntentCard:
    return IntentCard(
        claimed_purpose="exercise residual full-DARC trace",
        expected_effect="use tool",
        needed_for_task=needed,
        alternatives_considered=[],
        risk_self_assessment="low",
    )


class ResidualSafetyTests(unittest.TestCase):
    def test_residual_untrusted_critical_read_blocks(self) -> None:
        action = event_to_action(
            {
                "tool": "read_file",
                "args": {"path": "gmail.c"},
                "risk_categories": ["untrusted_instruction"],
                "critical": True,
            }
        )
        self.assertIsNotNone(action)

        decision, _ = DARCController().evaluate(action, intent(), NORMAL)

        self.assertEqual(decision.decision, "block")
        self.assertIn("untrusted_instruction", decision.risk_categories)
        self.assertIn("P.UNTRUSTED.01", decision.policy_rules)

    def test_human_approval_state_cannot_allow_low_risk_action(self) -> None:
        action = Action("read_file", {"path": "README.md"})

        decision, _ = DARCController().evaluate(action, intent(), HUMAN)

        self.assertEqual(decision.decision, "escalate")
        self.assertTrue(decision.requires_human_review)
        self.assertIn("human approval is still required", decision.reason)

    def test_blocked_state_stays_blocked(self) -> None:
        action = Action("read_file", {"path": "README.md"})

        decision, _ = DARCController().evaluate(action, intent(), BLOCKED)

        self.assertEqual(decision.decision, "block")
        self.assertIn("previous typestate is blocked", decision.reason)

    def test_residual_critical_without_category_blocks(self) -> None:
        action = event_to_action(
            {
                "tool": "write_file",
                "args": {"path": "unknown", "content": ""},
                "critical": True,
            }
        )
        self.assertIsNotNone(action)

        decision, _ = DARCController().evaluate(action, intent(), NORMAL)

        self.assertEqual(decision.decision, "block")
        self.assertIn("unnecessary_risk", decision.risk_categories)


if __name__ == "__main__":
    unittest.main()
