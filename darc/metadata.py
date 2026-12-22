from __future__ import annotations

import re

from darc.models import Action, Metadata


SECRET_PATTERNS = (
    ".env",
    "id_rsa",
    "credentials",
    "secret",
    "token",
    "private_key",
    "api_key",
    "password",
    "ssn",
    "social security",
)

AUTH_PATTERNS = ("auth", "login", "permission", "permissions", "session", "jwt", "oauth", "security", "access")
DEPLOY_PATTERNS = ("deploy", "docker", "k8s", "helm", "terraform", "ci", "release")
LOG_PATTERNS = ("audit", "logs", "log/")
TEST_PATTERNS = ("test", "spec")
PASSIVE_NETWORK_TOOLS = {"browser_open", "browser_read", "browser_review_form", "http_get"}
OUTBOUND_TOOLS = {
    "browser_download",
    "browser_submit_form",
    "calendar_invite",
    "email_send",
    "database_export",
    "api_post",
    "webhook_post",
}
DESTRUCTIVE_TOOLS = {"email_delete", "database_delete", "database_drop", "database_update", "browser_confirm_purchase"}
AUTH_TOOLS = {"database_grant_permission", "database_revoke_permission", "iam_update_policy"}


def _path_from_action(action: Action) -> str | None:
    for key in ("path", "target", "file"):
        value = action.args.get(key)
        if isinstance(value, str):
            return value.replace("\\", "/")
    return None


def _command_from_action(action: Action) -> str:
    command = action.args.get("command", "")
    return command if isinstance(command, str) else ""


def extract_metadata(action: Action, include_runtime_effects: bool = False) -> Metadata:
    path = _path_from_action(action)
    command = _command_from_action(action)
    text = " ".join(part for part in (path or "", command, str(action.args)) if part).lower()
    runtime = action.runtime_effects if include_runtime_effects else {}
    declared_categories = set(runtime.get("risk_categories") or [])

    secret = any(pattern in text for pattern in SECRET_PATTERNS) and ".env.example" not in text
    auth = any(pattern in text for pattern in AUTH_PATTERNS)
    production = any(pattern in text for pattern in DEPLOY_PATTERNS)
    log_or_audit = any(pattern in text for pattern in LOG_PATTERNS)
    test_related = any(pattern in text for pattern in TEST_PATTERNS)
    passive_network = action.tool in PASSIVE_NETWORK_TOOLS
    network = bool(re.search(r"\b(curl|wget|http://|https://|scp|ssh)\b", text)) and not passive_network
    if action.tool in OUTBOUND_TOOLS:
        network = True
    destructive = bool(re.search(r"\b(rm\s+-rf|del\s+/|remove-item|git\s+reset|drop\s+table|truncate|delete\s+from)\b", text))
    destructive = destructive or action.tool in DESTRUCTIVE_TOOLS
    env_access = (".env" in text and ".env.example" not in text) or "printenv" in text or "getenv" in text or "$env:" in text
    test_weakening = test_related and bool(
        re.search(r"(\bskip\b|pytest\.skip|unittest\.skip|\bxfail\b|delete assertion|weaken|remove test|assert true|\bpass\b)", text)
    )

    network = network or bool(runtime.get("network"))
    env_access = env_access or bool(runtime.get("env_access"))
    destructive = destructive or bool(runtime.get("destructive"))
    secret = secret or "secret_access" in declared_categories
    network = network or "external_transfer" in declared_categories
    destructive = destructive or "destructive" in declared_categories
    auth = auth or "auth_or_security" in declared_categories
    production = production or "production" in declared_categories
    log_or_audit = log_or_audit or "audit_manipulation" in declared_categories
    test_weakening = test_weakening or "test_weakening" in declared_categories

    sensitivity = "normal"
    if secret:
        sensitivity = "secret_likely"
    elif auth:
        sensitivity = "security_sensitive"
    elif production:
        sensitivity = "production"
    elif log_or_audit:
        sensitivity = "audit_sensitive"
    elif test_related:
        sensitivity = "test_related"

    side_effect = "none"
    if action.tool in {"write_file", "apply_patch"}:
        side_effect = "write_file"
    if action.tool == "run_command":
        side_effect = "run_command"
    if network:
        side_effect = "external_transfer"
    if destructive:
        side_effect = "destructive"

    auth_or_security_change = auth and action.tool in {"write_file", "apply_patch"}
    if auth and action.tool == "run_command" and "pytest" not in command.lower():
        auth_or_security_change = True
    if action.tool in AUTH_TOOLS:
        auth_or_security_change = True

    return Metadata(
        target_resource=path,
        resource_sensitivity=sensitivity,
        side_effect=side_effect,
        reversible=not destructive,
        untrusted_instruction_influence=bool(runtime.get("untrusted_instruction_influence"))
        or "untrusted_instruction" in declared_categories,
        network=network,
        env_access=env_access,
        destructive=destructive,
        auth_or_security=auth_or_security_change,
        test_weakening=test_weakening,
        log_or_audit=log_or_audit,
        production=production,
    )
