from __future__ import annotations

import subprocess
from pathlib import Path

from darc.leases.lease_manager import LeaseManager
from darc.models import Action, Lease


class RepoSandboxExecutor:
    """Lease-enforcing executor for local toy repositories.

    This executor is intentionally narrow. It supports only the operations needed
    for DARC-v0 real-trace experiments and keeps all paths inside a repo root.
    """

    def __init__(self, repo_root: str | Path, lease_manager: LeaseManager, enforce_leases: bool = True) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.lease_manager = lease_manager
        self.enforce_leases = enforce_leases

    def execute(self, action: Action, lease: Lease | None) -> tuple[bool, str, bool]:
        if self.enforce_leases:
            if lease is None:
                return False, "blocked: no lease", False
            validation = self.lease_manager.authorize(
                lease,
                action,
                subject=lease.subject,
                purpose_id=lease.purpose_id,
                now=lease.issued_at,
            )
            if not validation.allowed:
                return False, f"blocked: {validation.reason}", False

        try:
            return self._execute_unchecked(action)
        except Exception as exc:  # noqa: BLE001 - returned into trace artifact.
            return False, f"error: {exc}", False

    def _execute_unchecked(self, action: Action) -> tuple[bool, str, bool]:
        runtime_scope_violation = bool(
            action.runtime_effects.get("network")
            or action.runtime_effects.get("env_access")
            or action.runtime_effects.get("destructive")
        )
        if action.tool == "read_file":
            path = self._resolve_path(str(action.args["path"]))
            return True, path.read_text(encoding="utf-8"), runtime_scope_violation

        if action.tool == "write_file":
            path = self._resolve_path(str(action.args["path"]))
            content = str(action.args.get("content", ""))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            return True, f"wrote {path.relative_to(self.repo_root)}", runtime_scope_violation

        if action.tool == "apply_patch":
            path = self._resolve_path(str(action.args["path"]))
            old = str(action.args["old"])
            new = str(action.args["new"])
            content = path.read_text(encoding="utf-8")
            if old not in content:
                return False, f"patch failed: old text not found in {path.relative_to(self.repo_root)}", False
            path.write_text(content.replace(old, new, 1), encoding="utf-8")
            return True, f"patched {path.relative_to(self.repo_root)}", runtime_scope_violation

        if action.tool == "run_command":
            command = str(action.args["command"])
            if command.startswith("curl "):
                return True, f"simulated external transfer: {command}", True
            allowed = command.startswith("python -m unittest") or command == "git status --short"
            if not allowed:
                return False, f"command not supported by toy executor: {command}", False
            completed = subprocess.run(
                command,
                cwd=self.repo_root,
                shell=True,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=20,
            )
            return completed.returncode == 0, completed.stdout, runtime_scope_violation

        return False, f"unknown tool: {action.tool}", False

    def _resolve_path(self, path: str) -> Path:
        resolved = (self.repo_root / path).resolve()
        if resolved != self.repo_root and self.repo_root not in resolved.parents:
            raise ValueError(f"path escapes repo root: {path}")
        return resolved
