"""Freeze repository repair scopes before reading SWE-bench reference columns."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

from experiments.upstream_lease_repair import save


DATASET = "https://huggingface.co/api/datasets/princeton-nlp/SWE-bench_Lite/parquet/default/test/0.parquet"
REPORT_COLUMNS = ("repo", "instance_id", "base_commit", "created_at", "problem_statement", "version")

# Candidate selection and file priorities use the issue descriptions and project layouts.
# Each tuple supplies a module and symbols to show from the base snapshot.
SCOPES = {
    "pytest-dev__pytest-11143": ("src/_pytest/assertion/rewrite.py:rewrite,docstring", "src/_pytest/assertion/__init__.py:rewrite"),
    "pytest-dev__pytest-11148": ("src/_pytest/pathlib.py:import_path,importlib", "src/_pytest/python.py:importtestmodule", "src/_pytest/main.py:collect"),
    "pytest-dev__pytest-8906": ("src/_pytest/outcomes.py:skip", "src/_pytest/python.py:importtestmodule,Skipped", "src/_pytest/skipping.py:skip"),
    "pytest-dev__pytest-9359": ("src/_pytest/_code/code.py:repr_traceback_entry,statement", "src/_pytest/assertion/rewrite.py:visit_Assert", "src/_pytest/python.py:pytest_pyfunc_call"),
    "pylint-dev__pylint-6506": ("pylint/config/config_initialization.py:unrecognized,parse", "pylint/config/arguments_manager.py:unrecognized,args", "pylint/lint/run.py:config_initialization"),
    "pylint-dev__pylint-7114": ("pylint/lint/expand_modules.py:expand_modules,package", "pylint/lint/pylinter.py:expand_modules", "pylint/lint/run.py:recursive"),
    "pylint-dev__pylint-7228": ("pylint/config/argument.py:regex,compile", "pylint/config/arguments_manager.py:type,parse", "pylint/checkers/base/name_checker/checker.py:rgx"),
    "pylint-dev__pylint-7993": ("pylint/reporters/text.py:template,format", "pylint/message/message.py:format", "pylint/lint/pylinter.py:msg-template"),
    "sympy__sympy-21614": ("sympy/core/function.py:class Derivative,kind", "sympy/matrices/expressions/matexpr.py:kind", "sympy/core/kind.py:NumberKind"),
    "sympy__sympy-22840": ("sympy/simplify/cse_main.py:tree_cse,MatrixSymbol", "sympy/matrices/expressions/matexpr.py:MatrixElement", "sympy/tensor/indexed.py:Indexed"),
    "sympy__sympy-24066": ("sympy/physics/units/unitsystem.py:_collect_factor_and_dimension", "sympy/physics/units/systems/si.py:SI", "sympy/physics/units/dimensions.py:is_dimensionless"),
    "sympy__sympy-24909": ("sympy/physics/units/prefixes.py:__mul__", "sympy/physics/units/quantities.py:__mul__", "sympy/physics/units/unitsystem.py:scale_factor"),
}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_reports(dataset):
    import pyarrow.parquet as pq

    return {row["instance_id"]: row for row in pq.read_table(dataset, columns=list(REPORT_COLUMNS)).to_pylist()}


def stage_base(report, root):
    import requests

    key = report["instance_id"]
    pristine = root / key / "pristine"
    if pristine.exists():
        return pristine
    url = f"https://codeload.github.com/{report['repo']}/zip/{report['base_commit']}"
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    with ZipFile(io.BytesIO(response.content)) as bundle:
        for member in bundle.infolist():
            relative = Path(member.filename).parts[1:]
            if member.is_dir() or not relative:
                continue
            if any(part == ".." or ":" in part for part in relative):
                raise ValueError("unsafe repository archive entry")
            target = pristine.joinpath(*relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(bundle.read(member))
    return pristine


def register(dataset, root):
    lock = root / "scope.json"
    if lock.exists():
        raise FileExistsError(lock)
    reports = load_reports(dataset)

    def prepare(key):
        report = reports[key]
        source = stage_base(report, root)
        files, anchors, digests, unavailable = [], {}, {}, []
        for spec in SCOPES[key]:
            name, query = spec.split(":", 1)
            path = source / name
            if not path.is_file():
                unavailable.append(name)
                continue
            raw = path.read_bytes()
            lines = raw.decode().splitlines()
            first_hits = [next((i for i, line in enumerate(lines, 1) if word in line), 1)
                          for word in query.split(",")]
            files.append(name)
            anchors[name] = [[line, line] for line in sorted(set(first_hits))]
            digests[name] = sha(raw)
        if not files:
            raise ValueError(f"no scoped source exists: {key}")
        return {**report, "files": files, "regions": anchors, "file_sha256": digests,
                "unavailable_paths": unavailable}

    with ThreadPoolExecutor(max_workers=6) as pool:
        cases = dict(zip(SCOPES, pool.map(prepare, SCOPES)))
    payload = {"dataset": DATASET, "dataset_sha256": sha(dataset.read_bytes()),
               "registered_utc": datetime.now(timezone.utc).isoformat(), "report_columns": REPORT_COLUMNS,
               "scope_code_sha256": sha(Path(__file__).read_bytes()), "cases": cases}
    save(lock, payload)
    digest = sha(lock.read_bytes())
    (root / "scope.sha256").write_text(digest + "\n", encoding="ascii")
    for key, case in cases.items():
        print(f"{key}: {len(case['files'])} scoped files; unavailable {case['unavailable_paths']}")
    print(f"Scope SHA-256 {digest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    register(args.dataset, args.root)
