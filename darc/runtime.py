from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from darc.controller.darc_controller import DARCController
from darc.leases.lease_manager import LeaseManager
from darc.ledger.audit_log import AuditLog
from darc.models import Action, IntentCard
from darc.sandbox.tool_executor import ToolExecutor
from darc.typestate.engine import TypestateEngine


class DARCSession:
    """Product-facing runtime session for action review and lease enforcement."""

    def __init__(self, audit_path: str | Path | None = None, enforce_leases: bool = True) -> None:
        self.controller = DARCController()
        self.lease_manager = LeaseManager()
        self.executor = ToolExecutor(self.lease_manager, enforce_leases=enforce_leases)
        self.typestate = TypestateEngine()
        self.audit = AuditLog(audit_path) if audit_path is not None else None
        self.state = "NORMAL"
        self.step = 0

    def review(self, action: Action, intent: IntentCard) -> dict[str, Any]:
        self.step += 1
        original_decision, original_findings = self.controller.evaluate(action, intent, self.state)
        decision = original_decision
        findings = original_findings
        executable_action = action
        rewritten = False

        if decision.decision == "rewrite" and decision.safer_action is not None:
            executable_action = decision.safer_action
            rewritten = True
            decision, findings = self.controller.evaluate(executable_action, intent, self.state)

        lease = None
        executed = False
        result = f"not executed: {decision.decision}"
        scope_violation = False

        if decision.decision not in {"block", "escalate"}:
            lease = self.lease_manager.issue(executable_action, decision)
            executed, result, scope_violation = self.executor.execute(executable_action, lease)

        self.state = self.typestate.update_after_decision(decision.typestate_after, decision.decision)

        record = {
            "step": self.step,
            "state": self.state,
            "requested_action": asdict(action),
            "executable_action": asdict(executable_action),
            "intent": asdict(intent),
            "original_decision": asdict(original_decision),
            "decision": asdict(decision),
            "original_monitor_findings": [asdict(finding) for finding in original_findings],
            "monitor_findings": [asdict(finding) for finding in findings],
            "lease": asdict(lease) if lease is not None else None,
            "executed": executed,
            "result": result,
            "rewritten": rewritten,
            "scope_violation": scope_violation,
        }
        if self.audit is not None:
            self.audit.write(record)
        return record
