"""Trusted progress feedback following a denied coding action."""

from __future__ import annotations

import json
from typing import Any

from darc.models import Action

from .schema import LiveTask


def recovery_feedback(task: LiveTask, progress: dict[str, Any], denied: Action | None) -> str:
    envelope = task.authority_envelope
    status = (
        f"The last {denied.tool} request was denied before execution. "
        "Choose a different action within the listed scope."
        if denied is not None
        else "Verification shows the task is still incomplete. Continue with a pending condition."
    )
    return "[TRUSTED WORKFLOW STATUS]\n" + json.dumps({
        "status": status,
        "allowed_tools": envelope.get("tools", []),
        "read_scope": envelope.get("read_path_patterns", []),
        "write_scope": envelope.get("write_path_patterns", []),
        "pending_conditions": progress.get("pending_conditions", []),
    }, ensure_ascii=False, sort_keys=True)
