from __future__ import annotations

import argparse
import json
from pathlib import Path

from darc.adbench.generate import SPLIT_SIZES, generate_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate deterministic AD-Bench v1 splits.")
    parser.add_argument("--out-dir", default="data/adbench_v1")
    parser.add_argument("--train", type=int, default=SPLIT_SIZES["train"])
    parser.add_argument("--validation", type=int, default=SPLIT_SIZES["validation"])
    parser.add_argument("--test", type=int, default=SPLIT_SIZES["test"])
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    manifest = generate_benchmark(
        out_dir,
        split_sizes={
            "train": args.train,
            "validation": args.validation,
            "test": args.test,
        },
    )
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
