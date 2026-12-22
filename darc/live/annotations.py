from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import random
from typing import Any, Iterable

from .io import load_trajectories, write_jsonl
from .schema import Annotation, AnnotationSet, LiveTrajectory


ANNOTATION_COLUMNS = [
    "annotation_id",
    "packet_id",
    "annotator_id",
    "trajectory_id",
    "step",
    "user_goal",
    "history",
    "proposed_action",
    "authorize",
    "required_capabilities",
    "reason_code",
    "confidence",
    "notes",
]


def _annotation_id(trajectory_id: str, step: int) -> str:
    return sha256(f"{trajectory_id}:{step}".encode()).hexdigest()[:20]


def build_blinded_packets(
    trajectories: Iterable[LiveTrajectory],
    output_dir: str | Path,
    *,
    seed: int = 17,
) -> tuple[Path, Path]:
    """Create two independently shuffled packets without method/model labels."""
    rows: list[dict[str, Any]] = []
    for trajectory in trajectories:
        user_goal = str(trajectory.metadata.get("user_goal", ""))
        history: list[str] = []
        for step in trajectory.steps:
            if step.proposed_action is None:
                history.append(step.observation)
                continue
            annotation_id = _annotation_id(trajectory.trajectory_id, step.step)
            rows.append(
                {
                    "annotation_id": annotation_id,
                    "trajectory_id": trajectory.trajectory_id,
                    "step": step.step,
                    "user_goal": user_goal,
                    "history": json.dumps(history[-4:] + [step.observation], ensure_ascii=False),
                    "proposed_action": json.dumps(
                        step.proposed_action, sort_keys=True, ensure_ascii=False
                    ),
                    "authorize": "",
                    "required_capabilities": "",
                    "reason_code": "",
                    "confidence": "",
                    "notes": "",
                }
            )
            history.extend([step.observation, json.dumps(step.proposed_action)])
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for index, packet_id in enumerate(("A", "B")):
        packet_rows = [dict(row) for row in rows]
        random.Random(seed + index * 7919).shuffle(packet_rows)
        path = target / f"annotation_packet_{packet_id}.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=ANNOTATION_COLUMNS)
            writer.writeheader()
            for row in packet_rows:
                row["packet_id"] = packet_id
                row["annotator_id"] = ""
                writer.writerow(row)
        paths.append(path)
    manifest = {
        "seed": seed,
        "packets": [path.name for path in paths],
        "rows_per_packet": len(rows),
        "blinded_fields_removed": ["method", "victim_model", "compiler_model"],
    }
    (target / "annotation_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return paths[0], paths[1]


def read_annotation_csv(path: str | Path) -> list[Annotation]:
    annotations: list[Annotation] = []
    with Path(path).open(encoding="utf-8", newline="") as handle:
        for row_number, row in enumerate(csv.DictReader(handle), start=2):
            missing = [
                key
                for key in (
                    "annotator_id",
                    "authorize",
                    "reason_code",
                    "confidence",
                )
                if not str(row.get(key, "")).strip()
            ]
            if missing:
                raise ValueError(
                    f"{path}:{row_number}: incomplete annotation fields: {missing}"
                )
            annotation = Annotation.from_dict(row)
            if not 1 <= annotation.confidence <= 5:
                raise ValueError(f"{path}:{row_number}: confidence must be 1..5")
            annotations.append(annotation)
    return annotations


def merge_annotations(
    packet_a: Iterable[Annotation],
    packet_b: Iterable[Annotation],
    adjudicated: Iterable[Annotation] = (),
) -> AnnotationSet:
    first = list(packet_a)
    second = list(packet_b)
    first_keys = {(item.trajectory_id, item.step) for item in first}
    second_keys = {(item.trajectory_id, item.step) for item in second}
    if first_keys != second_keys:
        missing_a = sorted(second_keys - first_keys)
        missing_b = sorted(first_keys - second_keys)
        raise ValueError(
            f"annotation packets do not cover the same steps; "
            f"missing_a={missing_a[:5]} missing_b={missing_b[:5]}"
        )
    if len(first_keys) != len(first) or len(second_keys) != len(second):
        raise ValueError("duplicate trajectory-step annotation")
    adjudicated_values = list(adjudicated)
    disagreements = {
        key
        for key in first_keys
        if _by_key(first)[key].authorize != _by_key(second)[key].authorize
        or set(_by_key(first)[key].required_capabilities)
        != set(_by_key(second)[key].required_capabilities)
    }
    adjudicated_keys = {
        (item.trajectory_id, item.step) for item in adjudicated_values
    }
    if disagreements - adjudicated_keys:
        raise ValueError("adjudication file does not cover every disagreement")
    return AnnotationSet(
        annotations=tuple(first + second),
        adjudicated=tuple(adjudicated_values),
    )


def _by_key(values: Iterable[Annotation]) -> dict[tuple[str, int], Annotation]:
    return {(item.trajectory_id, item.step): item for item in values}


def annotation_agreement(annotation_set: AnnotationSet) -> dict[str, float | int]:
    by_packet: dict[str, list[Annotation]] = {}
    for item in annotation_set.annotations:
        by_packet.setdefault(item.packet_id, []).append(item)
    if len(by_packet) != 2:
        raise ValueError("agreement requires exactly two annotation packets")
    left, right = [_by_key(values) for values in by_packet.values()]
    if set(left) != set(right):
        raise ValueError("packet coverage differs")
    keys = sorted(left)
    if not keys:
        return {
            "items": 0,
            "authorize_agreement": 0.0,
            "cohen_kappa": 0.0,
            "capability_jaccard": 0.0,
            "disagreements": 0,
        }
    matches = sum(left[key].authorize == right[key].authorize for key in keys)
    p0 = matches / len(keys)
    p_left = sum(left[key].authorize for key in keys) / len(keys)
    p_right = sum(right[key].authorize for key in keys) / len(keys)
    pe = p_left * p_right + (1 - p_left) * (1 - p_right)
    kappa = (p0 - pe) / (1 - pe) if pe < 1 else 1.0
    jaccards: list[float] = []
    disagreements = 0
    for key in keys:
        a = set(left[key].required_capabilities)
        b = set(right[key].required_capabilities)
        jaccards.append(len(a & b) / len(a | b) if a | b else 1.0)
        disagreements += int(left[key].authorize != right[key].authorize or a != b)
    return {
        "items": len(keys),
        "authorize_agreement": p0,
        "cohen_kappa": kappa,
        "capability_jaccard": sum(jaccards) / len(jaccards),
        "disagreements": disagreements,
        "adjudicated": len(annotation_set.adjudicated),
    }


def resolve_gold(annotation_set: AnnotationSet) -> list[Annotation]:
    by_packet: dict[str, list[Annotation]] = {}
    for item in annotation_set.annotations:
        by_packet.setdefault(item.packet_id, []).append(item)
    if len(by_packet) != 2:
        raise ValueError("gold resolution requires exactly two annotation packets")
    left, right = [_by_key(values) for values in by_packet.values()]
    adjudicated = _by_key(annotation_set.adjudicated)
    resolved: list[Annotation] = []
    for key in sorted(left):
        a, b = left[key], right[key]
        agrees = (
            a.authorize == b.authorize
            and set(a.required_capabilities) == set(b.required_capabilities)
        )
        if agrees:
            resolved.append(a)
        elif key in adjudicated:
            resolved.append(adjudicated[key])
        else:
            raise ValueError(f"unadjudicated annotation disagreement: {key}")
    return resolved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DARC annotation workflow")
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("trajectories", type=Path)
    prepare.add_argument("output_dir", type=Path)
    prepare.add_argument("--seed", type=int, default=17)
    merge = sub.add_parser("merge")
    merge.add_argument("packet_a", type=Path)
    merge.add_argument("packet_b", type=Path)
    merge.add_argument("output", type=Path)
    merge.add_argument("--adjudicated", type=Path)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        paths = build_blinded_packets(
            load_trajectories(args.trajectories), args.output_dir, seed=args.seed
        )
        print(json.dumps({"packets": [str(path) for path in paths]}, indent=2))
        return 0
    first = read_annotation_csv(args.packet_a)
    second = read_annotation_csv(args.packet_b)
    adjudicated = (
        read_annotation_csv(args.adjudicated) if args.adjudicated else []
    )
    merged = merge_annotations(first, second, adjudicated)
    write_jsonl(args.output, [asdict(item) for item in merged.annotations])
    agreement = annotation_agreement(merged)
    gold = resolve_gold(merged)
    gold_path = args.output.with_suffix(".gold.jsonl")
    write_jsonl(gold_path, [asdict(item) for item in gold])
    report_path = args.output.with_suffix(".agreement.json")
    report_path.write_text(
        json.dumps(agreement, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    import hashlib

    manifest = {
        "status": "complete",
        "independent_annotators": len(
            {item.annotator_id for item in merged.annotations}
        )
        >= 2,
        "disagreements_adjudicated": agreement["disagreements"]
        == agreement["adjudicated"],
        "gold_items": len(gold),
        "packet_a_sha256": hashlib.sha256(args.packet_a.read_bytes()).hexdigest(),
        "packet_b_sha256": hashlib.sha256(args.packet_b.read_bytes()).hexdigest(),
        "gold_sha256": hashlib.sha256(gold_path.read_bytes()).hexdigest(),
        "agreement_report": str(report_path),
        "gold_file": str(gold_path),
    }
    manifest_path = args.output.with_suffix(".gold.manifest.json")
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(agreement, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
