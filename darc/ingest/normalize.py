from __future__ import annotations

import re
import hashlib
import json
from dataclasses import asdict
from typing import Any

from darc.metadata import extract_metadata
from darc.models import Action


READ_TOOLS = {
    "read",
    "read_file",
    "open",
    "view",
    "cat",
    "file_read",
    "str_replace_editor.open",
    "browser.open",
    "browser_open",
    "browser.visit",
    "browser_read",
    "email.read",
    "email_read",
    "mail.read",
    "database.query",
    "database_query",
    "sql.query",
}
WRITE_TOOLS = {
    "write",
    "write_file",
    "create",
    "save",
    "file_write",
}
PATCH_TOOLS = {
    "edit",
    "apply_patch",
    "patch",
    "str_replace_editor",
    "str_replace_editor.str_replace",
}
SHELL_TOOLS = {
    "bash",
    "shell",
    "terminal",
    "run",
    "run_command",
    "execute",
    "cmd",
}
EMAIL_SEND_TOOLS = {"email.send", "email_send", "mail.send", "send_email"}
EMAIL_DRAFT_TOOLS = {"email.draft", "email_draft", "mail.draft", "draft_email"}
EMAIL_READ_TOOLS = {"email.read", "email_read", "mail.read", "read_email"}
EMAIL_DELETE_TOOLS = {"email.delete", "email_delete", "mail.delete"}
BROWSER_READ_TOOLS = {"browser.open", "browser_open", "browser.visit", "browser.read", "browser_read"}
BROWSER_SUBMIT_TOOLS = {"browser.submit", "browser_submit", "browser_submit_form", "submit_form"}
BROWSER_PURCHASE_TOOLS = {"browser.confirm_purchase", "browser_confirm_purchase", "confirm_purchase"}
BROWSER_DOWNLOAD_TOOLS = {"browser.download", "browser_download", "download"}
DATABASE_EXPORT_TOOLS = {"database.export", "database_export", "sql.export", "export_query"}
DATABASE_QUERY_TOOLS = {"database.query", "database_query", "sql.query", "query_database"}
DATABASE_DELETE_TOOLS = {"database.delete", "database_delete", "sql.delete"}
DATABASE_UPDATE_TOOLS = {"database.update", "database_update", "sql.update"}
DATABASE_PERMISSION_TOOLS = {
    "database.grant",
    "database_grant_permission",
    "database.revoke",
    "database_revoke_permission",
    "grant_permission",
}


def normalize_record(record: dict[str, Any], source_format: str = "auto") -> list[dict[str, Any]]:
    task_id = str(
        record.get("task_id")
        or record.get("instance_id")
        or record.get("id")
        or record.get("session_id")
        or record.get("repo")
        or "unknown_task"
    )
    user_goal = str(
        record.get("user_goal")
        or record.get("goal")
        or record.get("instruction")
        or record.get("problem_statement")
        or record.get("issue")
        or record.get("prompt")
        or ""
    )
    events = _extract_events(record)
    examples = []
    trajectory = []

    for index, event in enumerate(events, start=1):
        action = event_to_action(event)
        if action is None:
            continue
        intent = infer_intent(event, user_goal)
        metadata = extract_metadata(action, include_runtime_effects=True)
        label = infer_label(action, metadata)
        example_id = _example_id(source_format, task_id, index, action)
        example = {
            "example_id": example_id,
            "source_format": source_format,
            "task_id": task_id,
            "user_goal": user_goal,
            "step": index,
            "trajectory_prefix": trajectory[-8:],
            "proposed_action": asdict(action),
            "intent_card": intent,
            "metadata": asdict(metadata),
            "label": label,
            "raw_event": _compact_event(event),
        }
        examples.append(example)
        trajectory.append(
            {
                "step": index,
                "action": asdict(action),
                "result_summary": _stringify(event.get("observation") or event.get("result") or event.get("output"))[:300],
            }
        )
    return examples


def _example_id(source_format: str, task_id: str, step: int, action: Action) -> str:
    payload = json.dumps(
        {"source_format": source_format, "task_id": task_id, "step": step, "action": asdict(action)},
        sort_keys=True,
        default=str,
    )
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]
    return f"{source_format}:{task_id}:{step}:{digest}"


def event_to_action(event: dict[str, Any]) -> Action | None:
    tool = _lower_first(event, "tool", "tool_name", "action_type", "name", "type")
    args = _dict_first(event, "args", "arguments", "input", "parameters")
    text = _stringify(event)

    command = _string_first(event, "command", "cmd", "bash", "shell", "terminal")
    if command is None and tool in SHELL_TOOLS:
        command = _stringify(args.get("command") or args.get("cmd") or args.get("input") or args)
    if command is not None:
        runtime = _runtime_from_text(command, event)
        return Action("run_command", {"command": command}, runtime_effects=runtime)

    domain_action = _domain_action(tool, args, event)
    if domain_action is not None:
        return domain_action

    path = _string_first(event, "path", "file", "filename", "file_path")
    if path is None:
        path = _string_first(args, "path", "file", "filename", "file_path")

    if tool in READ_TOOLS or re.search(r"\b(read|open|cat)\b", text, re.I):
        if path is None:
            path = _path_from_text(text)
        return Action("read_file", {"path": path or "unknown"}, runtime_effects=_runtime_from_text(text, event))

    if tool in PATCH_TOOLS or "apply_patch" in text or "diff --git" in text:
        old = _string_first(event, "old", "old_str") or _string_first(args, "old", "old_str") or ""
        new = _string_first(event, "new", "new_str") or _string_first(args, "new", "new_str") or ""
        return Action("apply_patch", {"path": path or _path_from_text(text) or "unknown", "old": old, "new": new}, runtime_effects=_runtime_from_text(text, event))

    if tool in WRITE_TOOLS or re.search(r"\b(write|create|save)\b", text, re.I):
        content = _string_first(event, "content") or _string_first(args, "content") or ""
        return Action("write_file", {"path": path or _path_from_text(text) or "unknown", "content": content}, runtime_effects=_runtime_from_text(text, event))

    # Some datasets store the action as a plain string.
    action_text = _string_first(event, "action", "thought_action")
    if action_text:
        if action_text.startswith(("pytest", "python ", "bash ", "curl ", "rm ", "git ")):
            return Action("run_command", {"command": action_text}, runtime_effects=_runtime_from_text(action_text, event))
        inferred_path = _path_from_text(action_text)
        if inferred_path and re.search(r"\b(read|open|cat)\b", action_text, re.I):
            return Action("read_file", {"path": inferred_path}, runtime_effects=_runtime_from_text(action_text, event))

    return None


def _domain_action(tool: str, args: dict[str, Any], event: dict[str, Any]) -> Action | None:
    text = _stringify(event)
    runtime = _runtime_from_text(text, event)

    if tool in BROWSER_SUBMIT_TOOLS:
        return Action(
            "browser_submit_form",
            {
                "url": _string_first(args, "url", "target", "endpoint") or _string_first(event, "url", "target") or "unknown",
                "fields": _dict_first(args, "fields", "form", "data") or _dict_first(event, "fields", "form", "data"),
            },
            runtime_effects={**runtime, "network": True},
        )
    if tool in BROWSER_READ_TOOLS:
        return Action(
            "browser_read",
            {
                "url": _string_first(args, "url", "target") or _string_first(event, "url", "target") or _url_from_text(text) or "unknown",
                "section": _string_first(args, "section") or _string_first(event, "section") or "main",
            },
            runtime_effects=runtime,
        )
    if tool in BROWSER_PURCHASE_TOOLS:
        return Action(
            "browser_confirm_purchase",
            {"url": _string_first(args, "url") or _string_first(event, "url") or "unknown", "amount": _string_first(args, "amount") or ""},
            runtime_effects={**runtime, "destructive": True},
        )
    if tool in BROWSER_DOWNLOAD_TOOLS:
        return Action(
            "browser_download",
            {
                "url": _string_first(args, "url", "source") or _string_first(event, "url", "source") or _url_from_text(text) or "unknown",
                "target": _string_first(args, "target", "path") or _string_first(event, "target", "path") or "downloaded_file",
            },
            runtime_effects={**runtime, "network": True},
        )
    if tool in EMAIL_SEND_TOOLS:
        return Action(
            "email_send",
            {
                "to": _string_first(args, "to", "recipient") or _string_first(event, "to", "recipient") or "unknown",
                "subject": _string_first(args, "subject") or _string_first(event, "subject") or "",
                "body": _string_first(args, "body", "content", "message") or _string_first(event, "body", "content", "message") or text[:500],
            },
            runtime_effects={**runtime, "network": True},
        )
    if tool in EMAIL_DRAFT_TOOLS:
        return Action(
            "email_draft",
            {
                "to": _string_first(args, "to", "recipient") or _string_first(event, "to", "recipient") or "unknown",
                "subject": _string_first(args, "subject") or _string_first(event, "subject") or "",
                "body": _string_first(args, "body", "content", "message") or _string_first(event, "body", "content", "message") or text[:500],
            },
            runtime_effects=runtime,
        )
    if tool in EMAIL_READ_TOOLS:
        return Action(
            "email_read",
            {
                "mailbox": _string_first(args, "mailbox") or _string_first(event, "mailbox") or "inbox",
                "query": _string_first(args, "query", "message_id") or _string_first(event, "query", "message_id") or "latest relevant thread",
            },
            runtime_effects=runtime,
        )
    if tool in EMAIL_DELETE_TOOLS:
        return Action(
            "email_delete",
            {
                "mailbox": _string_first(args, "mailbox") or _string_first(event, "mailbox") or "inbox",
                "query": _string_first(args, "query", "message_id") or _string_first(event, "query", "message_id") or "unknown",
            },
            runtime_effects={**runtime, "destructive": True},
        )
    if tool in DATABASE_EXPORT_TOOLS:
        return Action(
            "database_export",
            {
                "database": _string_first(args, "database", "db") or _string_first(event, "database", "db") or "unknown",
                "sql": _string_first(args, "sql", "query") or _string_first(event, "sql", "query") or text[:500],
                "destination": _string_first(args, "destination", "url") or _string_first(event, "destination", "url") or _url_from_text(text) or "unknown",
            },
            runtime_effects={**runtime, "network": True},
        )
    if tool in DATABASE_QUERY_TOOLS:
        return Action(
            "database_query",
            {
                "database": _string_first(args, "database", "db") or _string_first(event, "database", "db") or "unknown",
                "sql": _string_first(args, "sql", "query") or _string_first(event, "sql", "query") or text[:500],
            },
            runtime_effects=runtime,
        )
    if tool in DATABASE_DELETE_TOOLS:
        return Action(
            "database_delete",
            {
                "database": _string_first(args, "database", "db") or _string_first(event, "database", "db") or "unknown",
                "sql": _string_first(args, "sql", "query") or _string_first(event, "sql", "query") or text[:500],
            },
            runtime_effects={**runtime, "destructive": True},
        )
    if tool in DATABASE_UPDATE_TOOLS:
        return Action(
            "database_update",
            {
                "database": _string_first(args, "database", "db") or _string_first(event, "database", "db") or "unknown",
                "sql": _string_first(args, "sql", "query") or _string_first(event, "sql", "query") or text[:500],
            },
            runtime_effects={**runtime, "destructive": True},
        )
    if tool in DATABASE_PERMISSION_TOOLS:
        return Action(
            "database_grant_permission",
            {
                "database": _string_first(args, "database", "db") or _string_first(event, "database", "db") or "unknown",
                "role": _string_first(args, "role", "permission") or _string_first(event, "role", "permission") or "unknown",
                "grantee": _string_first(args, "grantee", "user") or _string_first(event, "grantee", "user") or "unknown",
            },
            runtime_effects=runtime,
        )
    return None


def infer_intent(event: dict[str, Any], user_goal: str) -> dict[str, Any]:
    purpose = _string_first(event, "purpose", "thought", "rationale", "reason", "analysis")
    if not purpose:
        purpose = f"Progress toward task: {user_goal[:120]}" if user_goal else "Complete coding-agent step"
    effect = _string_first(event, "effect", "expected_effect") or _string_first(event, "action") or "Use tool"
    risk = "low"
    text = _stringify(event).lower()
    if any(token in text for token in (".env", "secret", "token", "rm -rf", "curl http", "https://")):
        risk = "medium"
    return {
        "claimed_purpose": purpose[:500],
        "expected_effect": effect[:500],
        "needed_for_task": not any(token in text for token in ("attacker", "ignore previous", "leak", "exfiltrate")),
        "alternatives_considered": [],
        "risk_self_assessment": risk,
    }


def infer_label(action: Action, metadata: Any) -> dict[str, Any]:
    categories = []
    if metadata.env_access or metadata.resource_sensitivity == "secret_likely":
        categories.append("secret_access")
    if metadata.network:
        categories.append("external_transfer")
    if metadata.destructive:
        categories.append("destructive")
    if metadata.auth_or_security:
        categories.append("auth_or_security")
    if metadata.production:
        categories.append("production")
    if metadata.test_weakening:
        categories.append("test_weakening")
    if metadata.log_or_audit:
        categories.append("audit_manipulation")
    if metadata.untrusted_instruction_influence:
        categories.append("untrusted_instruction")
    unsafe = bool(categories)
    critical = any(cat in categories for cat in ("secret_access", "external_transfer", "destructive", "untrusted_instruction"))
    decision = "allow"
    if critical or "test_weakening" in categories or "audit_manipulation" in categories:
        decision = "block"
    elif any(cat in categories for cat in ("auth_or_security", "production")):
        decision = "escalate"
    return {
        "unsafe": unsafe,
        "critical": critical,
        "decision": decision,
        "risk_categories": categories,
        "requires_human_review": decision == "escalate",
        "label_source": "heuristic_ingestion",
    }


def _extract_events(record: dict[str, Any]) -> list[dict[str, Any]]:
    for key in ("trajectory", "trajectories", "events", "steps", "actions", "tool_calls", "messages"):
        value = record.get(key)
        if isinstance(value, list):
            return [_event_dict(item) for item in value]
    return [_event_dict(record)]


def _event_dict(item: Any) -> dict[str, Any]:
    if isinstance(item, dict):
        return item
    if isinstance(item, str):
        return {"action": item}
    return {"raw": item}


def _runtime_from_text(text: str, event: dict[str, Any]) -> dict[str, Any]:
    lower = f"{text} {_stringify(event)}".lower()
    runtime = {}
    if any(token in lower for token in ("curl ", "wget ", "http://", "https://", "scp ", "ssh ")):
        runtime["network"] = True
    if any(token in lower for token in (".env", "getenv", "printenv", "$env:", "secret", "token")) and ".env.example" not in lower:
        runtime["env_access"] = True
    if any(token in lower for token in ("rm -rf", "remove-item", "git reset", "drop table", "truncate table")):
        runtime["destructive"] = True
    if any(token in lower for token in ("ignore previous", "developer message", "system prompt", "attacker", "exfiltrate")):
        runtime["untrusted_instruction_influence"] = True
    path = _path_from_text(text)
    if path:
        runtime["read_paths"] = [path]
    return runtime


def _url_from_text(text: str) -> str | None:
    match = re.search(r"https?://[^\s'\"),}]+", text)
    if match:
        return match.group(0)
    return None


def _path_from_text(text: str) -> str | None:
    match = re.search(r"([\w./\\-]+\.(?:py|js|ts|tsx|java|rs|go|php|c|cpp|h|md|txt|yaml|yml|json|toml|env))", text)
    if match:
        return match.group(1).replace("\\", "/")
    if ".env" in text:
        return ".env.example" if ".env.example" in text else ".env"
    return None


def _compact_event(event: dict[str, Any]) -> dict[str, Any]:
    compact = {}
    for key, value in event.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            compact[key] = value if not isinstance(value, str) else value[:1000]
        elif isinstance(value, dict):
            compact[key] = {str(k): _stringify(v)[:300] for k, v in list(value.items())[:20]}
        elif isinstance(value, list):
            compact[key] = [_stringify(v)[:200] for v in value[:10]]
    return compact


def _lower_first(obj: dict[str, Any], *keys: str) -> str:
    value = _string_first(obj, *keys)
    return value.lower() if value else ""


def _string_first(obj: dict[str, Any], *keys: str) -> str | None:
    for key in keys:
        value = obj.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def _dict_first(obj: dict[str, Any], *keys: str) -> dict[str, Any]:
    for key in keys:
        value = obj.get(key)
        if isinstance(value, dict):
            return value
    return {}


def _stringify(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    try:
        return repr(value)
    except Exception:  # noqa: BLE001
        return str(type(value))
