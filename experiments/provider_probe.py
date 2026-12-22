"""A single budgeted inference probe; this is connectivity evidence only."""
from __future__ import annotations

import argparse
import getpass
import json
import os
from pathlib import Path
from threading import RLock
import warnings

from darc.modeling import BudgetLedger, ModelRequest, RequestBudget, build_provider
from darc.modeling.config import load_model_configs
from darc.modeling.journal import JournaledProvider


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("models", type=Path)
    parser.add_argument("alias")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    model = load_model_configs(args.models)[args.alias]
    if model.api_key_env and not os.environ.get(model.api_key_env):
        warnings.simplefilter("error", getpass.GetPassWarning)
        os.environ[model.api_key_env] = getpass.getpass("Provider API key (hidden input): ")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ledger = BudgetLedger(RequestBudget(1, 10000, 32), state_path=args.output_dir / "budget.json")
    provider = JournaledProvider(build_provider(model, budget=ledger),
                                 args.output_dir / "model_calls.jsonl", RLock())
    report = {"model": model.model, "provider": model.provider, "research_evidence": False}
    try:
        response = provider.generate(ModelRequest(
            "Connectivity test. Return the requested JSON object only.",
            'Return {"ok":true}.', max_output_tokens=32,
            schema_name="connectivity", schema={"type": "object", "properties": {
                "ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": False},
        ))
        report.update(status="completed", response=response.public_dict())
    except Exception as exc:
        message = str(exc)
        if model.api_key_env:
            message = message.replace(os.environ.get(model.api_key_env, "\0"), "[redacted]")
        report.update(status="failed", error_type=type(exc).__name__,
                      http_status=getattr(exc, "status", None), error=message)
    report["budget"] = ledger.snapshot()
    (args.output_dir / "probe.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return int(report["status"] != "completed")


if __name__ == "__main__":
    raise SystemExit(main())
