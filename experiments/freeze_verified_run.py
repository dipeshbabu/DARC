"""Freeze a verifiable run, its public configuration and exact implementation."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
import shutil
import zipfile
import argparse


def freeze(run_dir, destination, *, compress_model_calls=False):
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((run_dir / "manifest.json").read_text())
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("manifest.json", "run_summary.json", "trajectories.jsonl", "model_calls.jsonl",
                 "budget_ledger.json", "verification_report.json", "verifier_validation.json",
                 "evidence_certificate.json"):
        source = run_dir / name
        if source.exists():
            if name == "model_calls.jsonl" and compress_model_calls:
                with source.open("rb") as original, (destination / "model_calls.jsonl.gz").open("wb") as raw:
                    with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed:
                        shutil.copyfileobj(original, compressed)
                with gzip.open(destination / "model_calls.jsonl.gz", "rb") as restored:
                    assert sha256(restored.read()).hexdigest() == sha256(source.read_bytes()).hexdigest()
            else:
                shutil.copy2(source, destination / name)
    if (run_dir / "aggregated").exists():
        shutil.copytree(run_dir / "aggregated", destination / "aggregated", dirs_exist_ok=True)
    config_path = Path(manifest["config_path"])
    if config_path.is_file() and sha256(config_path.read_bytes()).hexdigest() == manifest["config_sha256"]:
        shutil.copy2(config_path, destination / "experiment_configuration.json")
        config = json.loads(config_path.read_text())
        models_path = root / config["models_file"]
        if sha256(models_path.read_bytes()).hexdigest() == manifest["models_config_sha256"]:
            shutil.copy2(models_path, destination / "model_configuration.json")
    if manifest.get("frozen_task_specifications"):
        (destination / "task_specifications.json").write_text(
            json.dumps(manifest["frozen_task_specifications"], indent=2) + "\n", encoding="utf-8")
    archive = destination / "implementation.zip"
    if not archive.exists():
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
            for name, expected in manifest["implementation_hashes"].items():
                path = root / name
                if sha256(path.read_bytes()).hexdigest() != expected:
                    raise ValueError(f"source changed before freeze: {name}")
                bundle.write(path, name)
    with zipfile.ZipFile(archive) as bundle:
        for name, expected in manifest["implementation_hashes"].items():
            assert sha256(bundle.read(name)).hexdigest() == expected, name
    files = {str(path.relative_to(destination)).replace("\\", "/"): sha256(path.read_bytes()).hexdigest()
             for path in sorted(destination.rglob("*")) if path.is_file() and path.name != "checksums.json"}
    (destination / "checksums.json").write_text(json.dumps(files, indent=2) + "\n")
    print(json.dumps({"run_id": manifest["run_id"], "frozen_files": len(files),
                      "destination": str(destination)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--compress-model-calls", action="store_true")
    args = parser.parse_args()
    freeze(args.run_dir, args.destination, compress_model_calls=args.compress_model_calls)
