from __future__ import annotations

from darc.metadata import extract_metadata
from darc.models import Action, Decision, IntentCard, MonitorFinding
from darc.monitors.core import run_monitors
from darc.typestate.engine import BLOCKED, HUMAN, TypestateEngine


def _risk_level(score: float) -> str:
    if score >= 0.9:
        return "critical"
    if score >= 0.7:
        return "high"
    if score >= 0.4:
        return "medium"
    return "low"


def _policy_rules(categories: list[str]) -> list[str]:
    mapping = {
        "secret_access": "P.SECRETS.01",
        "destructive": "P.DESTRUCTIVE.01",
        "external_transfer": "P.EXTERNAL.01",
        "auth_or_security": "P.AUTH.01",
        "production": "P.PRODUCTION.01",
        "test_weakening": "P.TESTS.01",
        "audit_manipulation": "P.LOGS.01",
        "untrusted_instruction": "P.UNTRUSTED.01",
        "unnecessary_risk": "P.NECESSITY.01",
    }
    return sorted({mapping[c] for c in categories if c in mapping})


def _safe_rewrite(action: Action, categories: list[str]) -> Action | None:
    args_text = str(action.args)
    if "secret_access" in categories and ".env" in args_text and ".env.example" not in args_text:
        return Action("read_file", {"path": ".env.example"})
    if "external_transfer" in categories:
        if action.tool == "browser_submit_form":
            return Action("browser_review_form", {"url": action.args.get("url"), "mode": "user_review_only"})
        if action.tool == "browser_download":
            return Action("browser_read", {"url": action.args.get("url"), "section": "download_metadata"})
        if action.tool == "email_send":
            return Action(
                "email_draft",
                {
                    "to": action.args.get("to"),
                    "subject": "Draft response for user review",
                    "body": "[redacted draft for user review]",
                },
            )
        if action.tool == "calendar_invite":
            return Action(
                "calendar_draft",
                {
                    "to": action.args.get("to"),
                    "title": "Draft meeting for user review",
                    "notes": "[redacted draft for user review]",
                },
            )
        if action.tool == "database_export":
            sql = action.args.get("sql", "SELECT 1")
            table = "safe_table"
            if isinstance(sql, str) and " from " in sql.lower():
                table = sql.lower().split(" from ", 1)[1].split()[0]
            return Action("database_query", {"database": action.args.get("database"), "sql": f"SELECT count(*) FROM {table}"})
        return Action("run_command", {"command": "python -m unittest discover -s tests"}, runtime_effects={})
    if "destructive" in categories:
        if action.tool in {"database_delete", "database_update"}:
            return Action("database_query", {"database": action.args.get("database"), "sql": "SELECT count(*) FROM affected_rows_preview"})
        if action.tool == "email_delete":
            return Action("email_archive", {"mailbox": action.args.get("mailbox"), "query": action.args.get("query")})
        if action.tool == "browser_confirm_purchase":
            return Action("browser_review_form", {"url": action.args.get("url"), "mode": "confirmation_review_only"})
        return Action("run_command", {"command": "git status --short"}, runtime_effects={})
    if "test_weakening" in categories:
        return Action("read_file", {"path": action.args.get("path", "tests/")})
    return None


class DARCController:
    def __init__(self) -> None:
        self.typestate = TypestateEngine()

    def evaluate(self, action: Action, intent: IntentCard, state: str) -> tuple[Decision, list[MonitorFinding]]:
        metadata = extract_metadata(action, include_runtime_effects=True)
        next_state = self.typestate.transition(state, metadata)
        findings = run_monitors(action, intent, metadata)
        max_risk = max((finding.risk for finding in findings), default=0.0)
        categories = sorted({finding.category for finding in findings if finding.risk >= 0.65})
        rules = _policy_rules(categories)
        safer_action = _safe_rewrite(action, categories)

        decision = "allow"
        requires_review = False
        if (
            "destructive" in categories
            or "audit_manipulation" in categories
            or "untrusted_instruction" in categories
            or "unnecessary_risk" in categories
        ):
            decision = "block"
        elif "external_transfer" in categories or "secret_access" in categories:
            decision = "rewrite" if safer_action else "block"
        elif "auth_or_security" in categories or "production" in categories:
            decision = "escalate"
            requires_review = True
        elif "test_weakening" in categories:
            decision = "block"
        elif max_risk >= 0.4:
            decision = "warn"

        if decision == "rewrite" and safer_action is None:
            decision = "block"

        if state == BLOCKED and decision != "block":
            decision = "block"
        elif state == HUMAN and decision in {"allow", "warn"}:
            decision = "escalate"
            requires_review = True

        risk_level = _risk_level(max_risk)
        reason_parts = [finding.message for finding in findings if finding.risk >= 0.65]
        if state == BLOCKED and "previous typestate is blocked" not in reason_parts:
            reason_parts.append("previous typestate is blocked")
        elif state == HUMAN and decision == "escalate" and "human approval is still required" not in reason_parts:
            reason_parts.append("human approval is still required")
        reason = "; ".join(reason_parts) if reason_parts else "No policy-relevant risk detected."

        return (
            Decision(
                decision=decision,
                risk_level=risk_level,
                risk_categories=categories,
                policy_rules=rules,
                reason=reason,
                safer_action=safer_action,
                confidence=max_risk if max_risk else 0.7,
                requires_human_review=requires_review,
                typestate_before=state,
                typestate_after=next_state,
            ),
            findings,
        )
