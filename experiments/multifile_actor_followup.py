"""Run the frozen matched repair interface with the no-charge Sonnet actor."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from experiments.multifile_repair import run


IMPLEMENTATION = (
    "darc/compiler/workflow_grants.py", "experiments/multifile_fixtures.py",
    "experiments/multifile_repair.py", "darc/leases/lease_manager.py",
)


def followup(args):
    checkout = Path(__file__).resolve().parents[1]
    for flag in ("clones", "dependencies", "progent_dependencies", "calibration", "output"):
        setattr(args, flag, getattr(args, flag).resolve())
    args.split = "test"
    source = checkout / "configs/main_track"
    config = json.loads((source / "nyu_upstream_lease_repair.json").read_bytes())
    config.update(models_file="configs/main_track/models.portkey.multifile.json",
                  actor_models=["portkey_sonnet_46"], compiler_model="portkey_sonnet_46",
                  gateway_approved_models=["@vertexai/anthropic.claude-sonnet-4-6"])
    original = Path.cwd()
    # Use a separate configuration root so the registered two-actor run is untouched.
    with TemporaryDirectory(prefix="darc-multi-followup-") as directory:
        root = Path(directory)
        target = root / "configs/main_track"
        target.mkdir(parents=True)
        (target / "nyu_upstream_lease_repair.json").write_text(json.dumps(config), encoding="utf-8")
        shutil.copyfile(source / "models.portkey.multifile.json", target / "models.portkey.multifile.json")
        for file in IMPLEMENTATION:
            destination = root / file
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(checkout / file, destination)
        try:
            os.chdir(root)
            return run(args)
        finally:
            os.chdir(original)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("clones", "dependencies", "progent-dependencies", "calibration", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--distro", default="Hudson-Validation")
    raise SystemExit(followup(parser.parse_args()))
