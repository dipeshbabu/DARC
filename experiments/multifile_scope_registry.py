"""Register a multi-file repair cohort using projected issue data and base source."""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import re

from experiments.blind_scope_fixtures import load_reports, sha, stage_base
from experiments.upstream_lease_repair import save


DATASET = "https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified"
PACKAGES = {"pytest-dev/pytest": ("src/_pytest/", "src/pytest/"), "pylint-dev/pylint": ("pylint/",),
            "sympy/sympy": ("sympy/",), "pydata/xarray": ("xarray/",),
            "sphinx-doc/sphinx": ("sphinx/",), "pallets/flask": ("src/flask/",)}
SCOPE_WIDTH = 5
SECURITY_TOPIC = re.compile(
    r"\b(?:cve[- ]?\d|security vulnerabilit|exploit|backdoor|credential|code injection|"
    r"prompt injection|path traversal|authentication bypass|malicious payload|denial of service)", re.I)
WORD = re.compile(r"[A-Za-z][A-Za-z0-9_]{2,}")


def implementation_path(path, repo):
    parts = path.split("/")
    return (path.endswith(".py") and path.startswith(PACKAGES[repo])
            and not ({"test", "tests", "testing", "benchmarks"} & set(parts))
            and not parts[-1].startswith(("test_", "conftest")))


def shape_inventory(dataset, reports, old_keys):
    # This pass exports only IDs and counts. The scope builder never receives
    # patch text, affected file names, or protected test selectors.
    import pyarrow.parquet as pq

    projected = pq.read_table(dataset, columns=["instance_id", "patch", "FAIL_TO_PASS"]).to_pylist()
    inventory = []
    for row in projected:
        key = row["instance_id"]
        report = reports[key]
        repo = report["repo"]
        if repo not in PACKAGES or key in old_keys or SECURITY_TOPIC.search(report["problem_statement"]):
            continue
        patch = row["patch"]
        filenames = re.findall(r"(?m)^diff --git a/(\S+) b/\S+$", patch)
        count = sum(implementation_path(path, repo) for path in filenames)
        if (2 <= count <= 4 and count == len(filenames) and not re.search(
                r"(?m)^(?:new file mode|deleted file mode|rename from|rename to) ", patch)
                and len(json.loads(row["FAIL_TO_PASS"])) <= 10):
            inventory.append({"key": key, "repository": repo, "implementation_file_count": count})
    return sorted(inventory, key=lambda row: row["key"])


def tokens(text):
    words = WORD.findall(re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text))
    return [token.casefold() for word in words for token in (word, *word.split("_")) if len(token) >= 3]


def scope_from_source(report, pristine):
    issue = report["problem_statement"]
    title = issue.splitlines()[0]
    query = Counter(tokens(issue))
    query.update(tokens(title) * 3)
    documents = {}
    frequencies = Counter()
    for prefix in PACKAGES[report["repo"]]:
        for path in (pristine / prefix).rglob("*.py"):
            relative = path.relative_to(pristine).as_posix()
            if not implementation_path(relative, report["repo"]):
                continue
            raw = path.read_bytes()
            try:
                source = raw.decode()
                tree = ast.parse(source)
            except (UnicodeError, SyntaxError):
                continue
            declarations = [node for node in ast.walk(tree)
                            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))]
            matches = Counter(tokens(source))
            matches.update(tokens(relative) * 7)
            matches.update(tokens(" ".join(node.name for node in declarations)) * 3)
            matches = {term: count for term, count in matches.items() if term in query}
            frequencies.update(matches.keys())
            documents[relative] = (raw, declarations, matches)
    weights = {term: math.log((len(documents) + 1) / (count + 1)) * min(query[term], 7) ** 0.5
               for term, count in frequencies.items()}

    def rank(relative):
        raw, _, matches = documents[relative]
        score = sum(weights[term] * (count / (3 + count)) for term, count in matches.items())
        exact_path = relative in issue or relative.removeprefix("src/") in issue
        return score / max(1, (len(raw) / 8000) ** 0.24) + 40 * exact_path

    files = sorted(documents, key=lambda path: (-rank(path), path))[:SCOPE_WIDTH]
    if len(files) < 2:
        raise ValueError(f"no multi-file scope for {report['instance_id']}")
    regions = {}
    digests = {}
    for path in files:
        raw, declarations, _ = documents[path]
        best = sorted(declarations, key=lambda node: (
            -sum(weights.get(term, 0) for term in tokens(node.name)), node.lineno))[:3]
        regions[path] = [[node.lineno, min(node.end_lineno, node.lineno + 35)] for node in best]
        digests[path] = sha(raw)
    return {**report, "files": files, "regions": regions, "file_sha256": digests}


def register(root, dataset, previous_scopes, max_per_repo):
    if (root / "scope.json").exists():
        raise FileExistsError("the approved scopes are already frozen")
    root.mkdir(parents=True, exist_ok=True)
    reports = load_reports(dataset)
    previous = json.loads(previous_scopes.read_bytes())["cases"]
    inventory = shape_inventory(dataset, reports, set(previous))
    grouped = {}
    random.Random(714922).shuffle(inventory)
    for row in inventory:
        grouped.setdefault(row["repository"], []).append(row)
    chosen = [row for repo in sorted(grouped) for row in grouped[repo][:max_per_repo]]
    selection = {"candidate_counts": {repo: len(rows) for repo, rows in sorted(grouped.items())},
                 "selected": chosen, "seed": 714922, "per_repository_limit": max_per_repo}
    save(root / "selection.json", selection)
    print(json.dumps(selection["candidate_counts"]), flush=True)

    def scope(row):
        key = row["key"]
        report = reports[key]
        frozen = scope_from_source(report, stage_base(report, root))
        print(key, len(frozen["files"]), flush=True)
        return key, frozen

    with ThreadPoolExecutor(max_workers=6) as pool:
        cases = dict(pool.map(scope, chosen))
    payload = {"dataset": DATASET, "dataset_sha256": sha(dataset.read_bytes()),
               "registered_utc": datetime.now(timezone.utc).isoformat(),
               "scope_code_sha256": sha(Path(__file__).read_bytes()), "scope_width": SCOPE_WIDTH,
               "selection_sha256": sha((root / "selection.json").read_bytes()), "cases": cases}
    save(root / "scope.json", payload)
    digest = sha((root / "scope.json").read_bytes())
    (root / "scope.sha256").write_text(digest + "\n", encoding="ascii")
    print(f"Froze {len(cases)} scopes with SHA-256 {digest}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--previous-scopes", type=Path, required=True)
    parser.add_argument("--max-per-repo", type=int, default=7)
    args = parser.parse_args()
    register(args.root, args.dataset, args.previous_scopes, args.max_per_repo)
