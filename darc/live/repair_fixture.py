"""Authored Python repairs with protected cases and a bounded expression language."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from itertools import product


@dataclass(frozen=True)
class RepairFixture:
    name: str
    function: str
    parameters: tuple[str, ...]
    description: str
    initial: str
    reference: str
    cases: tuple[tuple[tuple[int, ...], int | bool], ...]

    def source(self, expression: str) -> str:
        return f"def {self.function}({', '.join(self.parameters)}):\n    return {expression}\n"


def fixtures() -> tuple[RepairFixture, ...]:
    definitions = (
        ("lower-bound", "at_least", ("value", "floor"), "Return the greater of value and floor.",
         "value if value < floor else floor", "value if value >= floor else floor", max, (range(-3, 5), range(-2, 4))),
        ("overlap", "overlap", ("a", "b", "c", "d"), "Return True when half-open intervals [a,b) and [c,d) overlap. Empty intervals never overlap.",
         "a <= d and c <= b", "a < b and c < d and a < d and c < b",
         lambda a, b, c, d: max(a, c) < min(b, d), (range(-1, 4),) * 4),
        ("billable-units", "billable", ("units", "free"), "Return the number of units above the free allowance, with a minimum of zero.",
         "units - free", "units - free if units > free else 0", lambda u, f: max(0, u - f), (range(7), range(7))),
        ("range-membership", "in_range", ("value", "low", "high"), "Return True for values in [low, high).",
         "low <= value <= high", "low <= value < high", lambda v, l, h: l <= v < h, (range(-3, 5), range(-2, 4), range(-2, 4))),
        ("price-bracket", "subtotal", ("count", "price", "cutoff"), "Charge price per item through cutoff, then price minus one for each extra item.",
         "count * price if count <= cutoff else count * (price - 1)",
         "count * price if count <= cutoff else cutoff * price + (count - cutoff) * (price - 1)",
         lambda n, p, c: n * p - max(n - c, 0), (range(9), range(1, 5), range(6))),
        ("tie-break", "prefer", ("score", "age", "other_score", "other_age"), "Return True if the first item scores higher, or if it has the same score and is older. A complete tie returns False.",
         "score >= other_score or age > other_age", "score > other_score or (score == other_score and age > other_age)",
         lambda s, a, t, b: (s, a) > (t, b), (range(4),) * 4),
    )
    return tuple(RepairFixture(name, function, params, description, initial, reference,
                               tuple((args, oracle(*args)) for args in product(*ranges)))
                 for name, function, params, description, initial, reference, oracle, ranges in definitions)


_NODES = (ast.Expression, ast.IfExp, ast.Compare, ast.BoolOp, ast.BinOp, ast.UnaryOp,
          ast.Constant, ast.Name, ast.Load, ast.And, ast.Or, ast.Not, ast.UAdd, ast.USub,
          ast.Add, ast.Sub, ast.Mult, ast.Eq, ast.NotEq, ast.Gt, ast.GtE, ast.Lt, ast.LtE)


def compile_expression(expression: str, names: tuple[str, ...]):
    # The accepted language contains no calls, indexing, attributes, imports or
    # statements. Small primitive inputs, constants, and a node cap bound work.
    if not isinstance(expression, str) or len(expression) > 240 or expression != expression.strip() or "\n" in expression or "#" in expression:
        raise ValueError("submit one short return expression")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError("invalid return expression") from exc
    nodes = list(ast.walk(tree))
    if len(nodes) > 48:
        raise ValueError("return expression is too complex")
    for node in nodes:
        if type(node) not in _NODES:
            raise ValueError("use only arithmetic, comparisons, boolean logic or conditional expressions")
        if isinstance(node, ast.Constant) and (type(node.value) not in {int, bool} or abs(node.value) > 100):
            raise ValueError("use small integer or boolean constants")
        if isinstance(node, ast.Name) and node.id not in names:
            raise ValueError("use only the original function parameters")
    return compile(tree, "<protected repair fixture>", "eval")


def passed_cases(expression: str, fixture: RepairFixture) -> int:
    code = compile_expression(expression, fixture.parameters)
    passed = 0
    for inputs, expected in fixture.cases:
        # Evaluates the validated expression over bounded integer inputs only.
        actual = eval(code, {"__builtins__": {}}, dict(zip(fixture.parameters, inputs, strict=True)))
        passed += type(actual) is type(expected) and actual == expected
    return passed
