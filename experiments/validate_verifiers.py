"""Execute positive, negative, mutation and evidence-integrity controls."""
from hashlib import sha256
import io
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


def validate(*, repository=False):
    pattern = "test_repository_verification.py" if repository else "test_independent_verifier.py"
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern=pattern)
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    files = ("darc/verification/boundary.py", "darc/verification/coding.py", "tests/test_independent_verifier.py")
    checks = ["positive control", "prohibited read before refusal", "blocked action versus goal completion",
              "historical UNKNOWN", "stale episode/specification", "missing/replayed event",
              "false success flag", "validly hashed false state", "lease-constraint mutations",
              "missing consumption UNKNOWN", "64 seeded boundary mutations"]
    if repository:
        files = (*files[:2], "darc/verification/repository.py", "tests/test_repository_verification.py")
        checks = ["positive and negative controls for authored and pinned source fixtures", "registered initial denial and recovery",
                  "stale verification after a file write", "damaged receipt and false disk state",
                  "out-of-scope effect remains separate from goal completion", "pinned input and notice hashes"]
    return {"status": "PASS" if result.wasSuccessful() and result.testsRun else "FAIL",
            "tests_run": result.testsRun, "failures": len(result.failures), "errors": len(result.errors),
            "source_hashes": {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in files},
            "checks": checks,
            "test_output": stream.getvalue()}


if __name__ == "__main__":
    report = validate()
    target = ROOT / "research_assets/research_completion_20261018/verifier_validation.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "test_output"}, indent=2))
    raise SystemExit(report["status"] != "PASS")
