from __future__ import annotations

from typing import Protocol

from darc.models import Action, Decision, IntentCard


class ActionJudge(Protocol):
    """Recommendation boundary implemented by PromptController for model runs.

    A judge recommendation must pass host policy and lease enforcement before
    execution. Deterministic controllers remain available for offline checks.
    """

    def evaluate(self, action: Action, intent: IntentCard, state: str) -> Decision:
        ...


class NotConfiguredJudge:
    def evaluate(self, action: Action, intent: IntentCard, state: str) -> Decision:
        raise RuntimeError(
            "No learned model backend is configured. Use DARCController for deterministic runs "
            "or implement ActionJudge for a real LLM/fine-tuned model."
        )
