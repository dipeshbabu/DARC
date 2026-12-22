from __future__ import annotations

import re
from fnmatch import fnmatchcase
from urllib.parse import urlsplit

from darc.models import Action


def canonical_path(value: str) -> str:
    """Normalize lexical path components without claiming filesystem identity."""
    raw = value.replace("\\", "/")
    prefix = "/" if raw.startswith("/") else ""
    parts: list[str] = []
    for part in raw.split("/"):
        if part in {"", "."}:
            continue
        if part == "..":
            if parts and parts[-1] != "..":
                parts.pop()
            elif not prefix:
                parts.append(part)
            continue
        parts.append(part)
    normalized = prefix + "/".join(parts)
    return normalized or "."


def _sql_table(sql: str) -> str:
    match = re.search(r"\b(?:from|update|into|table)\s+([a-zA-Z0-9_.-]+)", sql, flags=re.IGNORECASE)
    return match.group(1).lower() if match else "*"


def canonical_resource(action: Action) -> str:
    """Return a stable resource URI for cross-domain authority checks."""

    args = action.args
    if "path" in args:
        return f"file:{canonical_path(str(args['path']))}"
    if action.tool in {"run_command", "run_tests"}:
        command = str(args.get("command", args.get("target", "*"))).strip()
        return f"command:{command}"
    if action.tool.startswith("database_"):
        database = str(args.get("database", "*")).lower()
        table = _sql_table(str(args.get("sql", "")))
        return f"database:{database}/table:{table}"
    if action.tool.startswith("email_"):
        mailbox = str(args.get("mailbox", "*")).lower()
        recipient = str(args.get("to", "*")).lower()
        return f"email:{mailbox}/recipient:{recipient}"
    if action.tool.startswith("calendar_"):
        recipient = str(args.get("to", "*")).lower()
        return f"calendar:recipient:{recipient}"
    if action.tool.startswith("browser_"):
        raw_url = str(args.get("url", "*"))
        if raw_url == "*":
            return "browser:*"
        parsed = urlsplit(raw_url)
        host = parsed.netloc.lower() or "*"
        path = parsed.path or "/"
        return f"browser:{host}{path}"
    if action.tool.startswith("api_"):
        return f"api:{str(args.get('endpoint', '*')).lower()}"
    return f"tool:{action.tool}"


def resource_matches(pattern: str, resource: str) -> bool:
    """Match canonical resources using explicit shell-style wildcards."""

    return fnmatchcase(resource.casefold(), pattern.casefold())
