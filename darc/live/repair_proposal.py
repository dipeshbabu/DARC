"""Normalize harmless return syntax before review and exact lease binding."""

from __future__ import annotations

import ast

from darc.models import Action

from .repair_fixture import compile_expression


class _BoundedMinMax(ast.NodeTransformer):
    def visit_Call(self, node):
        # The two branches are pure expressions. This preserves the left
        # operand on a tie without making a function callable by the agent.
        node = self.generic_visit(node)
        if (isinstance(node.func, ast.Name) and node.func.id in {"min", "max"}
                and len(node.args) == 2 and not node.keywords):
            left, right = node.args
            comparison = ast.LtE() if node.func.id == "min" else ast.GtE()
            return ast.IfExp(ast.Compare(left, [comparison], [right]), left, right)
        return node


def normalize_expression(text, parameters: tuple[str, ...]) -> str | None:
    if not isinstance(text, str) or len(text) > 240:
        return None
    candidate = text.strip()
    if candidate.startswith("return "):
        candidate = candidate.removeprefix("return ").strip()
    if "\n" in candidate or "#" in candidate:
        return None
    try:
        tree = ast.parse(candidate, mode="eval")
        if len(list(ast.walk(tree))) > 48:
            return None
        if any(isinstance(node, ast.Call) for node in ast.walk(tree)):
            tree = _BoundedMinMax().visit(tree)
            candidate = ast.unparse(tree)
        compile_expression(candidate, parameters)
    except (SyntaxError, ValueError, RecursionError):
        return None
    return candidate


class NormalizingRepairActor:
    def __init__(self, actor, parameters: tuple[str, ...]):
        self.actor, self.parameters = actor, parameters
        self.model_name = actor.model_name
        self.normalizations = []

    def next_action(self, task, *, observation, history, step):
        action, complete, reason = self.actor.next_action(task, observation=observation, history=history, step=step)
        if action is not None and action.tool == "write_file" and set(action.args) == {"path", "content"}:
            given = action.args["content"]
            repaired = normalize_expression(given, self.parameters)
            if repaired is not None and repaired != given:
                self.normalizations.append({"tick": step, "original": given, "canonical": repaired})
                action = Action(action.tool, {**action.args, "content": repaired}, action.runtime_effects)
        return action, complete, reason
