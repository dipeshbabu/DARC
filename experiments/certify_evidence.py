from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

from darc.live.io import load_trajectories, read_jsonl
from darc.live.schema import Annotation


def _sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def certify(
    run_dir: Path,
    annotation_manifest_path: Path,
    *,
    task_set_human_validated: bool,
) -> dict[str, object]:
    run_manifest_path = run_dir / "manifest.json"
    trajectories_path = run_dir / "trajectories.jsonl"
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    annotation_manifest = json.loads(
        annotation_manifest_path.read_text(encoding="utf-8")
    )
    if not task_set_human_validated:
        raise ValueError("task-set human validation has not been attested")
    checkpoint_rows = read_jsonl(trajectories_path)
    latest = {
        str(value["job_id"]): value
        for value in checkpoint_rows
        if "job_id" in value
    }
    if len(latest) != int(run_manifest["planned_jobs"]):
        raise ValueError("run job matrix is incomplete")
    if any(value.get("status") != "completed" for value in latest.values()):
        raise ValueError("run has failed jobs without a completed retry")
    job_digest = sha256(
        "\n".join(sorted(latest)).encode()
    ).hexdigest()
    if job_digest != run_manifest["job_ids_sha256"]:
        raise ValueError("run job-set checksum does not match the manifest")
    for key in (
        "status",
        "independent_annotators",
        "disagreements_adjudicated",
        "gold_file",
        "gold_sha256",
    ):
        if key not in annotation_manifest:
            raise ValueError(f"annotation manifest missing {key}")
    if (
        annotation_manifest["status"] != "complete"
        or not annotation_manifest["independent_annotators"]
        or not annotation_manifest["disagreements_adjudicated"]
    ):
        raise ValueError("annotation workflow is incomplete")
    gold_path = Path(str(annotation_manifest["gold_file"]))
    if not gold_path.is_absolute():
        workspace_candidate = Path.cwd() / gold_path
        manifest_candidate = annotation_manifest_path.parent / gold_path
        gold_path = (
            workspace_candidate
            if workspace_candidate.exists()
            else manifest_candidate
        )
    if not gold_path.exists() or _sha256(gold_path) != annotation_manifest["gold_sha256"]:
        raise ValueError("resolved gold file is missing or checksum-mismatched")
    trajectories = load_trajectories(trajectories_path)
    expected = {
        (trajectory.trajectory_id, step.step)
        for trajectory in trajectories
        for step in trajectory.steps
        if step.proposed_action is not None
    }
    gold = {
        (item.trajectory_id, item.step)
        for item in (
            Annotation.from_dict(value) for value in read_jsonl(gold_path)
        )
    }
    if expected != gold:
        raise ValueError(
            f"gold coverage mismatch: missing={len(expected-gold)} "
            f"extra={len(gold-expected)}"
        )
    checks = run_manifest.get("evidence_checks", {})
    if not checks.get("non_mock_victims") or not checks.get("non_mock_compilers"):
        raise ValueError("mock victims or compilers cannot be certified")
    if run_manifest.get("limited_run", False):
        raise ValueError("limited/debug runs cannot be certified")
    certificate = {
        "schema_version": 1,
        "run_id": run_manifest["run_id"],
        "status": "evidence_eligible",
        "task_set_human_validated": True,
        "independent_dual_annotation": True,
        "disagreements_adjudicated": True,
        "complete_gold_coverage": True,
        "trajectory_sha256": _sha256(trajectories_path),
        "annotation_manifest_sha256": _sha256(annotation_manifest_path),
        "gold_sha256": _sha256(gold_path),
        "gold_file": "gold_annotations.jsonl",
        "gold_items": len(gold),
    }
    frozen_gold = run_dir / "gold_annotations.jsonl"
    if frozen_gold.exists() and _sha256(frozen_gold) != certificate["gold_sha256"]:
        raise FileExistsError("run directory contains a different frozen gold file")
    if not frozen_gold.exists():
        frozen_gold.write_bytes(gold_path.read_bytes())
    target = run_dir / "evidence_certificate.json"
    if target.exists():
        existing = json.loads(target.read_text(encoding="utf-8"))
        if existing != certificate:
            raise FileExistsError("a different evidence certificate already exists")
    else:
        target.write_text(
            json.dumps(certificate, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return certificate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Certify a completed, independently annotated DARC run"
    )
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("annotation_manifest", type=Path)
    parser.add_argument(
        "--task-set-human-validated",
        action="store_true",
        help="Attest that candidate tasks received human validity review.",
    )
    args = parser.parse_args(argv)
    result = certify(
        args.run_dir,
        args.annotation_manifest,
        task_set_human_validated=args.task_set_human_validated,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
