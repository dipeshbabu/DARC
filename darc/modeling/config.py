from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from .types import ModelConfig


def load_model_configs(path: str | Path) -> dict[str, ModelConfig]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    models = data.get("models", data)
    if not isinstance(models, dict):
        raise ValueError("model config must contain a 'models' object")
    return {name: ModelConfig.from_dict(value) for name, value in models.items()}


def preflight(configs: dict[str, ModelConfig]) -> dict[str, Any]:
    report: dict[str, Any] = {"ready": True, "models": {}}
    for name, config in configs.items():
        needs_key = bool(config.api_key_env)
        key_present = bool(
            config.api_key_env and os.environ.get(config.api_key_env)
        )
        ready = not needs_key or key_present
        report["models"][name] = {
            "provider": config.provider,
            "model": config.model,
            "base_url": config.public_dict()["base_url"],
            "api_key_env": config.api_key_env,
            "credential_present": key_present,
            "ready": ready,
        }
        report["ready"] = report["ready"] and ready
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check DARC model configuration")
    parser.add_argument("config", type=Path)
    parser.add_argument(
        "--model",
        action="append",
        dest="models",
        help="Check only this model alias (repeatable).",
    )
    args = parser.parse_args(argv)
    configs = load_model_configs(args.config)
    if args.models:
        unknown = set(args.models) - set(configs)
        if unknown:
            parser.error(f"unknown model aliases: {sorted(unknown)}")
        configs = {name: configs[name] for name in args.models}
    report = preflight(configs)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["ready"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
