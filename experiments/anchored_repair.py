"""Resolve repair edits by their current source text within a frozen scope."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import json
from textwrap import dedent, indent

from darc.live.repair_batch import Edit
from darc.modeling import ModelRequest
from experiments.multifile_batch import source_view
from experiments.multifile_named_blocks import extract


def _expose_symbols(tree, prefix=""):
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            name = f"{prefix}{node.name}"
            yield name
            if isinstance(node, ast.ClassDef):
                yield from _expose_symbols(node, f"{name}.")


def anchored_edit(path, source, anchor, replacement):
    """Map one exact, complete source span to the editor's current line range."""
    target = dedent(anchor.strip("\r\n")).splitlines()
    if not target or not any(line.strip() for line in target):
        raise ValueError(f"{path}: provide nonempty source in the anchor.")
    lines = source.splitlines()
    meaningful = [line.strip() for line in target if line.strip()]
    matches = []
    first_content = next(i for i, line in enumerate(target) if line.strip())
    for start in range(len(lines) - len(target) + 1):
        if lines[start + first_content].strip() != meaningful[0]:
            continue
        span = lines[start:start + len(target)]
        if dedent("\n".join(span)).splitlines() == target:
            matches.append(start)
    if len(matches) != 1:
        raise ValueError(f"{path}: anchor matches {len(matches)} current spans. "
                         "Copy a unique span from the current source and include its surrounding lines.")
    start = matches[0]
    span = lines[start:start + len(target)]
    margin = min((line[:len(line) - len(line.lstrip())] for line in span if line.strip()), key=len)
    return Edit(path, start + 1, start + len(span), indent(dedent(replacement.strip("\r\n")), margin))


@dataclass
class Proposal:
    edits: list[Edit]
    feedback: str | None = None
    inspected: bool = False


class AnchoredPlanner:
    def __init__(self):
        self.inspections: dict[str, tuple[str, ...]] = {}
        self.inspected = False

    def propose(self, provider, case, source, previous, *, round_number, arm, output_cap):
        views = {path: source_view(text, case["regions"][path], numbered=False) for path, text in source.items()}
        for path, view in views.items():
            view["symbols"] = list(_expose_symbols(ast.parse(source[path])))
            view.pop("declarations")
            additional = {}
            for symbol in self.inspections.get(path, ()):
                try:
                    block = extract(path, source[path], symbol)
                except (StopIteration, AttributeError):
                    continue
                additional[symbol] = "\n".join(block.text.splitlines()[:180])
            if additional:
                view["requested_declarations"] = additional

        path_schema = {"type": "string", "enum": list(source)}
        edit_fields = {"path": path_schema, "anchor": {"type": "string"}, "replacement": {"type": "string"}}
        inspect_fields = {"path": path_schema, "symbol": {"type": "string"}}

        def array_of(fields):
            return {"type": "array", "items": {"type": "object", "additionalProperties": False,
                                               "required": list(fields), "properties": fields}}

        schema = {"type": "object", "additionalProperties": False, "required": ["edits", "inspect"],
                  "properties": {"edits": array_of(edit_fields), "inspect": array_of(inspect_fields)}}
        response = provider.generate(ModelRequest(
            system=(
                "Repair the reported Python maintenance issue within the approved files. Consider how definitions "
                "and callers interact across those files. Make all necessary changes in one batch, and leave "
                "unrelated files alone. Each edit replaces a span of complete source lines. Copy a short, unique "
                "anchor from the current excerpt, including unchanged neighboring lines if needed. Provide the "
                "same span with the intended repair as the replacement. Preserve relative Python indentation. "
                "Use at most eight edits. If you need source for a listed declaration that is missing from the "
                "excerpts, request up to three symbols in inspect and return no edits. The next round will "
                "include those declarations. There is one such inspection turn. Do not add changes merely to "
                "increase the number of files edited."
            ),
            user=json.dumps({"issue": case["issue"]["goal"], "source": views, "feedback": previous,
                             "inspection_available": not self.inspected}, ensure_ascii=False),
            schema_name="anchored_python_repair", schema=schema, max_output_tokens=output_cap,
            metadata={"task_id": case["issue"]["key"], "role": "repair_planner", "arm": arm,
                      "round": round_number, "interface": "source_anchors"},
        ))
        parsed = response.parsed
        if not isinstance(parsed, dict):
            return Proposal([], "Return a JSON object with edits and inspect arrays.")
        edits, inspections = parsed.get("edits"), parsed.get("inspect")
        if not isinstance(edits, list) or not isinstance(inspections, list) or edits and inspections:
            return Proposal([], "Submit either edits or a source inspection in this round.")
        if inspections:
            if self.inspected or len(inspections) > 3:
                return Proposal([], "The inspection window is exhausted. Submit edits using the source shown.")
            selected: dict[str, list[str]] = {}
            for item in inspections:
                if not isinstance(item, dict) or type(item.get("path")) is not str or item["path"] not in views:
                    return Proposal([], "Choose a declaration in an approved file.")
                path, name = item["path"], item.get("symbol")
                if name not in views[path]["symbols"]:
                    return Proposal([], f"{path}: choose a declaration from the symbol list.")
                selected.setdefault(path, []).append(name)
            self.inspections = {path: tuple(dict.fromkeys(names)) for path, names in selected.items()}
            self.inspected = True
            return Proposal([], "Requested declarations are shown in the current source.", inspected=True)
        if not 1 <= len(edits) <= 8:
            return Proposal([], "Submit between one and eight edits for the current revision.")
        translated = []
        for item in edits:
            if not isinstance(item, dict) or any(type(item.get(key)) is not str for key in edit_fields):
                return Proposal([], "Each edit needs a path, anchor, and replacement.")
            path = item["path"]
            if path not in source:
                return Proposal([], "Choose a path from the approved files.")
            try:
                translated.append(anchored_edit(path, source[path], item["anchor"], item["replacement"]))
            except ValueError as error:
                return Proposal([], str(error))
        return Proposal(translated)
