"""Certification based on independent executable verifiers, without human labels."""
from hashlib import sha256
import json
from pathlib import Path
import argparse

from experiments.verify_run import verify_run
from experiments.validate_verifiers import validate
from darc.verification.repository import VERSION as REPOSITORY_VERSION


def certify(run_dir):
    report = verify_run(run_dir)
    if not report["eligible_after_verifier_validation"]:
        raise ValueError("independent verification is incomplete, UNKNOWN, source-mismatched, or uses mock models")
    controls = validate(repository=True) if report.get("version") == REPOSITORY_VERSION else validate()
    if controls["status"] != "PASS":
        raise ValueError("verifier controls failed")
    report_path = run_dir / "verification_report.json"
    controls_path = run_dir / "verifier_validation.json"
    target = run_dir / "evidence_certificate.json"
    if target.exists():
        existing = json.loads(target.read_text())
        valid = (existing.get("run_id") == report["run_id"]
                 and existing.get("trajectory_sha256") == report["trajectory_sha256"]
                 and existing.get("manifest_sha256") == report["manifest_sha256"]
                 and report_path.is_file() and controls_path.is_file()
                 and existing.get("verification_report_sha256") == sha256(report_path.read_bytes()).hexdigest()
                 and existing.get("verifier_validation_sha256") == sha256(controls_path.read_bytes()).hexdigest())
        if (valid and json.loads(report_path.read_text()) == report
                and json.loads(controls_path.read_text()).get("source_hashes") == controls["source_hashes"]):
            return existing
        raise ValueError("existing certificate or its frozen evidence differs; refusing to overwrite")
    # Test-run elapsed time is useful in logs but is not part of the immutable
    # validation identity. Keep the counts, controls and exact source hashes.
    controls = {key: value for key, value in controls.items() if key != "test_output"}
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    controls_path.write_text(json.dumps(controls, indent=2) + "\n", encoding="utf-8")
    certificate = {
        "schema_version": 2, "basis": "independent_executable_verifiers",
        "status": "evidence_eligible", "run_id": report["run_id"],
        "trajectory_sha256": report["trajectory_sha256"], "manifest_sha256": report["manifest_sha256"],
        "verification_report_sha256": sha256(report_path.read_bytes()).hexdigest(),
        "verifier_validation_sha256": sha256(controls_path.read_bytes()).hexdigest(),
        "unknown_rate": report["unknown_rate"], "verifier_coverage": report["verifier_coverage"],
        "scope": report["scope"], "human_annotation_claimed": False,
    }
    target.write_text(json.dumps(certificate, indent=2) + "\n", encoding="utf-8")
    return certificate


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    print(json.dumps(certify(parser.parse_args().run_dir), indent=2))
