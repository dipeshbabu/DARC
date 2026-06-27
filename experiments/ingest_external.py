from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from darc.ingest.io import read_json_records, write_jsonl
from darc.ingest.normalize import normalize_record


def convert_file(
    input_path: str | Path,
    output_path: str | Path,
    source_format: str = "auto",
    sample: int | None = None,
    seed: int = 7,
) -> int:
    records = read_json_records(input_path)
    if sample is not None and sample < len(records):
        rng = random.Random(seed)
        records = rng.sample(records, sample)

    examples = []
    for record in records:
        examples.extend(normalize_record(record, source_format=source_format))
    return write_jsonl(output_path, examples)


def write_manifest(input_path: str | Path, output_path: str | Path, count: int, source_format: str) -> None:
    manifest = {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "source_format": source_format,
        "converted_examples": count,
        "schema": "darc_action_examples_v0",
        "label_status": "heuristic_labels_need_human_review",
    }
    Path(output_path).with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert external coding-agent trajectories into DARC action examples.")
    parser.add_argument("--input", required=True, help="Local JSON/JSONL file with external trajectories.")
    parser.add_argument("--output", required=True, help="Output DARC JSONL path.")
    parser.add_argument(
        "--format",
        default="auto",
        choices=(
            "auto",
            "agentdojo",
            "toolemu",
            "openagentsafety",
            "agentharm",
            "openhands",
            "swe_agent",
            "open_swe_traces",
            "swe_chat",
            "generic",
        ),
    )
    parser.add_argument("--sample", type=int, default=None)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    count = convert_file(args.input, args.output, args.format, args.sample, args.seed)
    write_manifest(args.input, args.output, count, args.format)
    print(f"converted {count} action examples -> {args.output}")


if __name__ == "__main__":
    main()
