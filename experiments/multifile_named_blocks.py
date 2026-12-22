"""Translate whole-block repair proposals into current, authorized line ranges."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import json
from textwrap import dedent, indent

from darc.live.repair_batch import Edit
from darc.modeling import ModelRequest


TARGETS = {
    "multiple-composite-default": {
        "src/click/types.py": "convert_type",
        "src/click/core.py": "Parameter.full_process_value",
    },
    "local-version-diagnostic": {
        "src/packaging/_parser.py": "_parse_version_many",
        "src/packaging/_tokenizer.py": "DEFAULT_RULES",
    },
}

CONTEXT = {
    "multiple-composite-default": (
        "The option's arity describes the number of fields in one occurrence. Its default may hold many "
        "occurrences. In full_process_value, repeated composite defaults need an arity check inside each "
        "occurrence. Keep constructor and unrelated methods unchanged."
    ),
    "local-version-diagnostic": (
        "Reading SPECIFIER advances tokenizer.position to the next unread character. In the ordered "
        "examples the consumed token ends before '+', so searching its text for '+' raises ValueError. "
        "The unread local-label suffix begins at the current tokenizer position. A valid exact specifier "
        "with a local label is consumed as one token. Use the diagnostic for an unread local suffix "
        "after SPECIFIER. Retain the existing wildcard-prefix handling."
    ),
}


def node_name(node):
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        return node.target.id
    return getattr(node, "name", None)


def locate(tree, dotted):
    container = tree
    for name in dotted.split("."):
        container = next(node for node in container.body if node_name(node) == name)
    return container


@dataclass(frozen=True)
class Block:
    path: str
    name: str
    first: int
    last: int
    margin: str
    text: str
    kind: type

    def edit(self, replacement: str) -> Edit:
        replacement = dedent(replacement).rstrip("\r\n")
        try:
            nodes = ast.parse(replacement).body
        except SyntaxError as error:
            raise ValueError(f"{self.name}: {error.msg}") from error
        if len(nodes) != 1 or type(nodes[0]) is not self.kind or node_name(nodes[0]) != self.name:
            raise ValueError(f"Keep the replacement as one declaration named {self.name}.")
        return Edit(self.path, self.first, self.last, indent(replacement, self.margin))


def extract(path, text, dotted) -> Block:
    node = locate(ast.parse(text), dotted)
    lines = text.splitlines(keepends=True)
    first = min([node.lineno, *(item.lineno for item in getattr(node, "decorator_list", []))])
    margin = lines[first - 1][:node.col_offset]
    return Block(path, node_name(node), first, node.end_lineno, margin,
                 dedent("".join(lines[first - 1:node.end_lineno])), type(node))


def propose(provider, case, source, public, previous, *, round_number, arm):
    key = case["issue"]["key"]
    blocks = {f"{file}:{name}": extract(file, source[file], name) for file, name in TARGETS[key].items()}
    auxiliary = {}
    if key == "local-version-diagnostic":
        file = "src/packaging/_tokenizer.py"
        for name in ("Tokenizer.read", "Tokenizer.check", "Tokenizer.raise_syntax_error"):
            auxiliary[name] = extract(file, source[file], name).text
    properties = {"block": {"type": "string", "enum": list(blocks)}, "python": {"type": "string"}}
    schema = {"type": "object", "additionalProperties": False, "required": ["changes"],
              "properties": {"changes": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                              "required": list(properties), "properties": properties}}}}
    response = provider.generate(ModelRequest(
        system=("Repair the reported ordinary Python maintenance issue. Return one complete Python declaration per "
                "changed named block, with the same declaration name. Include unchanged lines inside that block. "
                "Do not include code fences, surrounding declarations, or duplicate blocks. The host will place "
                "each declaration into the current source revision as one batch. The source views come from approved files."),
        user=json.dumps({"issue": case["issue"]["goal"], "public_source_observation": CONTEXT[key],
                         "editable_blocks": {label: block.text for label, block in blocks.items()},
                         "other_source": auxiliary, "public_examples": public, "feedback": previous}),
        schema_name="verified_named_repair_blocks", schema=schema, max_output_tokens=4096,
        metadata={"task_id": key, "role": "repair_planner", "arm": arm, "round": round_number,
                  "interface": "named_blocks"},
    ))
    changes = (response.parsed or {}).get("changes")
    if (not isinstance(changes, list) or not 1 <= len(changes) <= len(blocks)
            or any(type(change) is not dict or type(change.get("block")) is not str or
                   type(change.get("python")) is not str or change["block"] not in blocks for change in changes)):
        raise ValueError("Choose only the named blocks and provide complete Python declarations.")
    ids = [change["block"] for change in changes]
    if len(ids) != len(set(ids)):
        raise ValueError("Provide only one replacement per named block.")
    return [blocks[change["block"]].edit(change["python"]) for change in changes]
