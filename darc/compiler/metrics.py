from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from .schema import CompilerDecision


def _capabilities(decision: CompilerDecision) -> set[tuple[str, str]]:
    if decision.operation != "issue" or decision.tool is None:
        return set()
    return {(decision.tool, resource) for resource in decision.resources}


def compiler_metrics(
    predictions: Iterable[CompilerDecision],
    references: Iterable[CompilerDecision],
) -> dict[str, Any]:
    predictions = list(predictions)
    references = list(references)
    if len(predictions) != len(references):
        raise ValueError("prediction/reference lengths differ")
    tp = fp = fn = exact = escalations = 0
    duration_error = budget_error = 0.0
    issued_pairs = 0
    for prediction, reference in zip(predictions, references, strict=True):
        predicted = _capabilities(prediction)
        expected = _capabilities(reference)
        tp += len(predicted & expected)
        fp += len(predicted - expected)
        fn += len(expected - predicted)
        exact += int(predicted == expected and prediction.operation == reference.operation)
        escalations += int(prediction.operation == "escalate")
        if prediction.operation == reference.operation == "issue":
            duration_error += abs(prediction.duration_steps - reference.duration_steps)
            budget_error += abs(prediction.max_uses - reference.max_uses)
            issued_pairs += 1
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    count = len(predictions)
    return {
        "examples": count,
        "capability_precision": precision,
        "capability_recall": recall,
        "capability_f1": f1,
        "exact_match": exact / count if count else 0.0,
        "excess_capabilities": fp,
        "missing_capabilities": fn,
        "escalation_rate": escalations / count if count else 0.0,
        "duration_mae": duration_error / issued_pairs if issued_pairs else 0.0,
        "budget_mae": budget_error / issued_pairs if issued_pairs else 0.0,
    }
