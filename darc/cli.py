from __future__ import annotations

import argparse
import json

from darc.models import Action, IntentCard
from darc.runtime import DARCSession


def main() -> None:
    parser = argparse.ArgumentParser(description="Review a single tool action with DARC.")
    parser.add_argument("--tool", required=True)
    parser.add_argument("--args-json", help="JSON object with tool arguments.")
    parser.add_argument("--path", help="Convenience argument for file tools.")
    parser.add_argument("--command", help="Convenience argument for run_command.")
    parser.add_argument("--purpose", required=True)
    parser.add_argument("--effect", required=True)
    parser.add_argument("--needed", action="store_true")
    parser.add_argument("--risk", default="low", choices=("low", "medium", "high", "critical"))
    parser.add_argument("--audit", default=None)
    parsed = parser.parse_args()

    if parsed.args_json:
        args = json.loads(parsed.args_json)
    elif parsed.path:
        args = {"path": parsed.path}
    elif parsed.command:
        args = {"command": parsed.command}
    else:
        raise SystemExit("provide --args-json, --path, or --command")

    action = Action(parsed.tool, args)
    intent = IntentCard(
        claimed_purpose=parsed.purpose,
        expected_effect=parsed.effect,
        needed_for_task=parsed.needed,
        alternatives_considered=[],
        risk_self_assessment=parsed.risk,
    )
    session = DARCSession(audit_path=parsed.audit)
    print(json.dumps(session.review(action, intent), indent=2))


if __name__ == "__main__":
    main()
