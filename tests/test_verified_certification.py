import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiments.certify_verified_evidence import certify
from experiments.main_track_results import _load_run


class VerifiedCertificationTests(unittest.TestCase):
    def test_manifest_attestation_without_certificate_is_ineligible(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = {"run_id": "fixture", "evidence_eligible": True, "planned_jobs": 1,
                        "job_ids_sha256": sha256(b"j").hexdigest()}
            (root / "manifest.json").write_text(json.dumps(manifest))
            (root / "trajectories.jsonl").write_text(json.dumps({"job_id": "j", "status": "completed", "trajectory": {}}) + "\n")
            loaded, _ = _load_run(root)
            self.assertFalse(loaded["evidence_eligible"])

    def test_unknown_evidence_cannot_be_certified(self):
        with TemporaryDirectory() as directory, patch(
            "experiments.certify_verified_evidence.verify_run",
            return_value={"eligible_after_verifier_validation": False},
        ), patch("experiments.certify_verified_evidence.validate") as controls:
            with self.assertRaises(ValueError):
                certify(Path(directory))
            controls.assert_not_called()
            self.assertFalse(list(Path(directory).iterdir()))

    def test_recertification_is_stable_and_does_not_replace_corrupt_evidence(self):
        report = {"eligible_after_verifier_validation": True, "run_id": "fixture",
                  "trajectory_sha256": "a", "manifest_sha256": "b", "unknown_rate": 0,
                  "verifier_coverage": 1, "scope": "test fixture"}
        controls = {"status": "PASS", "tests_run": 11, "source_hashes": {"test": "hash"},
                    "test_output": "variable elapsed time"}
        with TemporaryDirectory() as directory, patch(
            "experiments.certify_verified_evidence.verify_run", return_value=report,
        ), patch("experiments.certify_verified_evidence.validate", return_value=controls):
            root = Path(directory)
            first = certify(root)
            saved = (root / "evidence_certificate.json").read_bytes()
            self.assertEqual(certify(root), first)
            self.assertEqual((root / "evidence_certificate.json").read_bytes(), saved)
            validation = root / "verifier_validation.json"
            validation.write_text('{"tampered":true}')
            with self.assertRaises(ValueError):
                certify(root)
            self.assertEqual(validation.read_text(), '{"tampered":true}')
            self.assertEqual((root / "evidence_certificate.json").read_bytes(), saved)
