from __future__ import annotations

from typing import Protocol

from darc.models import Action, Decision, IntentCard


class ActionJudge(Protocol):
    """Boundary for learned judges used in later experiments.

    The current repository intentionally ships with deterministic and heuristic
    controllers so experiments are reproducible without network access or model
    credentials. Product or publication runs can implement this protocol for an
    OpenAI, Anthropic, local vLLM, or fine-tuned controller backend.
    """

    def evaluate(self, action: Action, intent: IntentCard, state: str) -> Decision:
        ...


class NotConfiguredJudge:
    def evaluate(self, action: Action, intent: IntentCard, state: str) -> Decision:
        raise RuntimeError(
            "No learned model backend is configured. Use DARCController for deterministic runs "
            "or implement ActionJudge for a real LLM/fine-tuned model."
        )

